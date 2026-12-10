/*
 * Vanilla RNN in plain C
 * ======================
 *
 * C counterpart of rnn_numpy.py:
 *     input -> tanh recurrent hidden state -> linear output
 *
 *     h_t = tanh(W_xh x_t + W_hh h_{t-1} + b_h)
 *     y_t = W_hy h_t + b_y
 *
 * It is trained to predict the next value in a time series, using
 * Backpropagation Through Time, gradient clipping and plain gradient descent.
 * The series is synthetic unless --data names a CSV file (see
 * ../common/timeseries.h for the format). Values are normalized with the
 * training mean and standard deviation.
 *
 * The learned parameters and test predictions are saved in ../results (see
 * ../common/results.h). --predict runs the model on a new series, and --load
 * uses saved parameters instead of training. --forecast N continues the
 * series by N values, each predicted from the ones before. With --history
 * FILE, training is also recorded for the viewer in ../viewer (see
 * ../common/history.h); --history-every N sets the interval in epochs.
 *
 * Build (from this folder):
 *     gcc -std=c99 -O2 -Wall -Wextra rnn_numpy.c ../common/timeseries.c \
 *         ../common/results.c ../common/cli.c ../common/history.c \
 *         -o rnn_numpy -lm
 *
 * Run:
 *     ./rnn_numpy
 *     ./rnn_numpy --data ../data/timeseries.csv --train-ratio 0.9 --epochs 10
 *     ./rnn_numpy --history ../results/rnn_history.jsonl
 *     ./rnn_numpy --data ../data/timeseries.csv --forecast 50
 *     ./rnn_numpy --csv predictions.csv    (also save them to a chosen file)
 *     ./rnn_numpy --load ../results/rnn_c_synthetic_params.txt \
 *         --predict ../data/timeseries.csv
 *     ./rnn_numpy --grad-check             (compare BPTT with numerical gradients)
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/cli.h"
#include "../common/history.h"
#include "../common/results.h"
#include "../common/timeseries.h"

#define SYNTHETIC_POINTS 1200
#define DEFAULT_TRAIN_RATIO 0.8
#define DEFAULT_EPOCHS 25
#define WINDOW 20

#define HIDDEN 24
#define LEARNING_RATE 0.005
#define CLIP_NORM 1.0
/* Every epoch is recorded: a run has few epochs. */
#define DEFAULT_HISTORY_EVERY 1

/* Input and output are single values. All parameters live in one array so
 * that clipping and the update are simple loops. */
#define PARAM_COUNT (HIDDEN + HIDDEN * HIDDEN + HIDDEN + HIDDEN + 1)
#define W_XH(p) (p)                         /* [HIDDEN] */
#define W_HH(p) (W_XH(p) + HIDDEN)          /* [HIDDEN][HIDDEN], row major */
#define W_HY(p) (W_HH(p) + HIDDEN * HIDDEN) /* [HIDDEN] */
#define B_H(p)  (W_HY(p) + HIDDEN)          /* [HIDDEN] */
#define B_Y(p)  (B_H(p) + HIDDEN)           /* [1] */

typedef struct {
    double params[PARAM_COUNT];
    double grads[PARAM_COUNT];

    /* Saved by the forward pass for BPTT. h[0] is the zero initial state and
     * h[t + 1] is the state after input t. */
    double h[WINDOW + 1][HIDDEN];
    double y[WINDOW];
} RNN;

/*
 * Draw a uniform random number.
 *
 * Purpose: source of randomness for normal.
 *
 * Returns: a value strictly between 0 and 1.
 */
static double uniform(void)
{
    return (rand() + 1.0) / (RAND_MAX + 2.0);
}

/*
 * Draw a normal random number (Box-Muller).
 *
 * Purpose: initialize weights.
 *
 * Parameters:
 *   stddev - standard deviation of the distribution
 *
 * Returns: a sample with mean 0.
 */
static double normal(double stddev)
{
    const double two_pi = 6.283185307179586;
    double radius = sqrt(-2.0 * log(uniform()));

    return stddev * radius * cos(two_pi * uniform());
}

/*
 * Initialize weights randomly and biases to zero.
 *
 * Purpose: prepare the network before training.
 *
 * Parameters:
 *   rnn  - network to set up
 *   seed - random seed
 */
static void rnn_init(RNN *rnn, unsigned seed)
{
    memset(rnn, 0, sizeof(*rnn));   /* biases start at zero */
    srand(seed);

    /* Xavier-style initialization, with the same scales as the Python. */
    for (int i = 0; i < HIDDEN; i++)
        W_XH(rnn->params)[i] = normal(1.0);
    for (int i = 0; i < HIDDEN * HIDDEN; i++)
        W_HH(rnn->params)[i] = normal(sqrt(1.0 / HIDDEN));
    for (int i = 0; i < HIDDEN; i++)
        W_HY(rnn->params)[i] = normal(sqrt(1.0 / HIDDEN));
}

/*
 * Process one window of inputs.
 *
 * Purpose: fill rnn->h and rnn->y with states and predictions.
 *
 * Parameters:
 *   rnn - the network
 *   x   - WINDOW consecutive values
 */
static void rnn_forward(RNN *rnn, const double *x)
{
    const double *p = rnn->params;

    for (int t = 0; t < WINDOW; t++) {
        const double *h_previous = rnn->h[t];
        double *h = rnn->h[t + 1];
        double y = B_Y(p)[0];

        for (int i = 0; i < HIDDEN; i++) {
            double z = W_XH(p)[i] * x[t] + B_H(p)[i];

            for (int j = 0; j < HIDDEN; j++)
                z += W_HH(p)[i * HIDDEN + j] * h_previous[j];

            h[i] = tanh(z);
            y += W_HY(p)[i] * h[i];
        }
        rnn->y[t] = y;
    }
}

/*
 * Mean squared error of the latest forward pass.
 *
 * Purpose: measure how far the predictions are off.
 *
 * Parameters:
 *   rnn     - the network after rnn_forward
 *   targets - WINDOW expected values
 *
 * Returns: the loss.
 */
static double rnn_loss(const RNN *rnn, const double *targets)
{
    double total = 0.0;

    for (int t = 0; t < WINDOW; t++) {
        double error = rnn->y[t] - targets[t];
        total += error * error;
    }
    return total / WINDOW;
}

/*
 * Forward pass plus Backpropagation Through Time.
 *
 * Purpose: fill rnn->grads for one window.
 *
 * Parameters:
 *   rnn     - the network
 *   x       - WINDOW inputs
 *   targets - WINDOW expected values
 *
 * Returns: the loss before any update.
 */
static double rnn_gradients(RNN *rnn, const double *x, const double *targets)
{
    const double *p = rnn->params;
    double *g = rnn->grads;
    double dh_next[HIDDEN] = {0.0};

    rnn_forward(rnn, x);
    memset(g, 0, sizeof(rnn->grads));

    for (int t = WINDOW - 1; t >= 0; t--) {
        const double *h_previous = rnn->h[t];
        const double *h = rnn->h[t + 1];
        double dy = (2.0 / WINDOW) * (rnn->y[t] - targets[t]);
        double dz[HIDDEN];

        B_Y(g)[0] += dy;

        for (int i = 0; i < HIDDEN; i++) {
            double dh = W_HY(p)[i] * dy + dh_next[i];

            dz[i] = dh * (1.0 - h[i] * h[i]);   /* derivative of tanh */

            W_HY(g)[i] += dy * h[i];
            W_XH(g)[i] += dz[i] * x[t];
            B_H(g)[i] += dz[i];

            for (int j = 0; j < HIDDEN; j++)
                W_HH(g)[i * HIDDEN + j] += dz[i] * h_previous[j];
        }

        /* dh_next = W_hh^T dz */
        for (int j = 0; j < HIDDEN; j++) {
            dh_next[j] = 0.0;
            for (int i = 0; i < HIDDEN; i++)
                dh_next[j] += W_HH(p)[i * HIDDEN + j] * dz[i];
        }
    }

    return rnn_loss(rnn, targets);
}

/*
 * One training update on a single window.
 *
 * Purpose: clip the gradients and apply gradient descent.
 *
 * Parameters:
 *   rnn     - the network
 *   x       - WINDOW inputs
 *   targets - WINDOW expected values
 *
 * Returns: the loss before the update.
 */
static double rnn_train_sequence(RNN *rnn, const double *x,
                                 const double *targets)
{
    double loss = rnn_gradients(rnn, x, targets);

    /* Global gradient clipping helps prevent exploding gradients. */
    double sum = 0.0;
    for (int i = 0; i < PARAM_COUNT; i++)
        sum += rnn->grads[i] * rnn->grads[i];

    double norm = sqrt(sum);
    double scale = norm > CLIP_NORM ? CLIP_NORM / (norm + 1e-12) : 1.0;

    for (int i = 0; i < PARAM_COUNT; i++)
        rnn->params[i] -= LEARNING_RATE * scale * rnn->grads[i];

    return loss;
}

/*
 * Generate the built-in example series.
 *
 * Purpose: provide data when --data is not given.
 *
 * Parameters:
 *   count - receives the number of values
 *
 * Returns: the series, which the caller frees.
 */
static double *make_synthetic_series(int *count)
{
    double *series = malloc(SYNTHETIC_POINTS * sizeof(double));

    if (!series) {
        fprintf(stderr, "Out of memory\n");
        exit(EXIT_FAILURE);
    }
    for (int i = 0; i < SYNTHETIC_POINTS; i++) {
        double t = 80.0 * i / (SYNTHETIC_POINTS - 1);

        series[i] = sin(t) + 0.35 * sin(0.23 * t) + 0.10 * sin(2.7 * t);
    }
    *count = SYNTHETIC_POINTS;
    return series;
}

/*
 * Shuffle an array in place (Fisher-Yates).
 *
 * Purpose: visit training windows in a new order every epoch.
 *
 * Parameters:
 *   values - array to shuffle
 *   count  - number of elements
 */
static void shuffle(int *values, int count)
{
    for (int i = count - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        int tmp = values[i];
        values[i] = values[j];
        values[j] = tmp;
    }
}

/*
 * Write a snapshot of the network to the history file, if one is due.
 *
 * Purpose: let the viewer replay training. The loss is the mean squared
 * error over all training windows with the weights being saved. There is no
 * accuracy, because the task is regression.
 *
 * Parameters:
 *   history - history to write to, possibly disabled
 *   rnn     - network to record
 *   epoch   - number of epochs trained so far
 *   epochs  - number of epochs the run will train
 *   series  - normalized series
 *   split   - index of the first test value, greater than WINDOW
 */
static void record_history(const History *history, RNN *rnn, int epoch,
                           int epochs, const double *series, int split)
{
    FILE *file = history->file;
    const double *p = rnn->params;
    int window_count = split - WINDOW;
    double total = 0.0;

    if (!history_wanted(history, epoch, epochs))
        return;

    for (int i = 0; i < window_count; i++) {
        rnn_forward(rnn, series + i);
        total += rnn_loss(rnn, series + i + 1);
    }

    history_begin_snapshot(history, epoch, total / window_count, NAN);
    /* The viewer wants weights[l][i][j] from neuron i to neuron j. */
    history_write_matrix(file, W_XH(p), 1, HIDDEN, HIDDEN);
    fputc(',', file);
    history_write_transpose(file, W_HY(p), 1, HIDDEN, HIDDEN);
    fputs("],\"biases\":[", file);
    history_write_numbers(file, B_H(p), HIDDEN);
    fputc(',', file);
    history_write_numbers(file, B_Y(p), 1);
    fputs("],\"recurrent\":", file);
    history_write_transpose(file, W_HH(p), HIDDEN, HIDDEN, HIDDEN);
    fputs("}\n", file);
}

/*
 * Train on all windows of the training part.
 *
 * Purpose: fit the network and print the loss per epoch.
 *
 * Parameters:
 *   rnn     - the network
 *   series  - normalized series
 *   split   - index of the first test value, greater than WINDOW
 *   epochs  - passes over the windows
 *   history - where to record training, possibly disabled
 */
static void train(RNN *rnn, const double *series, int split, int epochs,
                  History *history)
{
    static const int layers[] = {1, HIDDEN, 1};

    int window_count = split - WINDOW;
    int *order = malloc((size_t)window_count * sizeof(int));

    if (!order) {
        fprintf(stderr, "Out of memory\n");
        exit(EXIT_FAILURE);
    }
    srand(42);

    history_write_header(history, &(HistoryHeader){
        .network = "rnn", .task = "series", .activation = "tanh",
        .epochs = epochs, .layers = layers, .layer_count = 3,
        .recurrent = 1});
    record_history(history, rnn, 0, epochs, series, split);

    for (int epoch = 1; epoch <= epochs; epoch++) {
        double total = 0.0;

        for (int i = 0; i < window_count; i++)
            order[i] = i;
        shuffle(order, window_count);

        for (int i = 0; i < window_count; i++) {
            const double *x = series + order[i];

            /* The target window is the input window shifted by one step. */
            total += rnn_train_sequence(rnn, x, x + 1);
        }

        printf("Epoch %02d/%d - mean training loss: %.6f\n",
               epoch, epochs, total / window_count);
        record_history(history, rnn, epoch, epochs, series, split);
    }
    history_close(history);
    free(order);
}

/*
 * One-step-ahead prediction over the test part.
 *
 * Purpose: report the error in the units of the data and optionally save the
 * predictions.
 *
 * Parameters:
 *   rnn      - trained network
 *   series   - normalized series
 *   split    - index of the first test value
 *   count    - length of the series
 *   scaler   - restores the original scale
 *   csv_path - output file, or NULL
 *
 * Returns: 1 on success, 0 if the file could not be written.
 */
static int evaluate(RNN *rnn, const double *series, int split, int count,
                    const Scaler *scaler, const char *csv_path)
{
    FILE *csv = NULL;
    double total = 0.0;

    if (csv_path) {
        csv = fopen(csv_path, "w");
        if (!csv) {
            perror(csv_path);
            return 0;
        }
        fprintf(csv, "index,value,real_next_value,predicted_next_value\n");
    }

    for (int target = split; target < count; target++) {
        rnn_forward(rnn, series + target - WINDOW);

        double predicted = scaler_restore(scaler, rnn->y[WINDOW - 1]);
        double actual = scaler_restore(scaler, series[target]);

        total += (predicted - actual) * (predicted - actual);
        if (csv)
            fprintf(csv, "%d,%.8f,%.8f,%.8f\n", target - 1,
                    scaler_restore(scaler, series[target - 1]), actual,
                    predicted);
    }

    printf("\nTest one-step-ahead MSE (original scale): %.6f\n",
           total / (count - split));

    if (csv) {
        int failed = ferror(csv);

        if (fclose(csv) != 0 || failed) {
            fprintf(stderr, "Could not write %s\n", csv_path);
            return 0;
        }
        printf("Predictions saved to %s\n", csv_path);
    }
    return 1;
}

/*
 * Predict a range of positions and save the results.
 *
 * Purpose: used for the test part and for --predict data. Each value is
 * predicted from the WINDOW values before it.
 *
 * Parameters:
 *   rnn    - trained network
 *   series - normalized series
 *   count  - length of the series
 *   first  - first position to predict, at least WINDOW
 *   stop   - one past the last position, at most count + 1
 *   scaler - restores the original scale
 *   path   - CSV file to write
 */
static void save_predictions(RNN *rnn, const double *series, int count,
                             int first, int stop, const Scaler *scaler,
                             const char *path)
{
    double *predictions = malloc((size_t)(stop - first) * sizeof(double));

    if (!predictions) {
        fprintf(stderr, "Out of memory\n");
        exit(EXIT_FAILURE);
    }
    for (int target = first; target < stop; target++) {
        rnn_forward(rnn, series + target - WINDOW);
        predictions[target - first] = rnn->y[WINDOW - 1];
    }
    timeseries_save_predictions(path, series, count, first, predictions,
                                stop - first, scaler);
    free(predictions);
}

/*
 * Predict the value after one window.
 *
 * Purpose: the step timeseries_save_forecast repeats for --forecast.
 *
 * Parameters:
 *   model  - the RNN
 *   window - WINDOW normalized values
 *
 * Returns: the normalized next value.
 */
static double predict_next(void *model, const double *window)
{
    RNN *rnn = model;

    rnn_forward(rnn, window);
    return rnn->y[WINDOW - 1];
}

/*
 * Save the normalization, weights and biases.
 *
 * Purpose: let a later run use the model with --load.
 *
 * Parameters:
 *   rnn    - trained network
 *   scaler - normalization of the training data
 *   run    - name of the run
 */
static void save_params(const RNN *rnn, const Scaler *scaler, const char *run)
{
    const double *p = rnn->params;
    char path[RESULTS_PATH_SIZE];

    results_params_path(path, run);

    FILE *file = results_create(path);
    params_write_text(file, "network", "rnn");
    params_write_matrix(file, "mean", &scaler->mean, 1, 1, 0);
    params_write_matrix(file, "std", &scaler->std, 1, 1, 0);
    params_write_matrix(file, "Wxh", W_XH(p), 1, HIDDEN, 0);
    params_write_matrix(file, "Whh", W_HH(p), HIDDEN, HIDDEN, HIDDEN);
    params_write_matrix(file, "Why", W_HY(p), 1, HIDDEN, 0);
    params_write_matrix(file, "bh", B_H(p), 1, HIDDEN, 0);
    params_write_matrix(file, "by", B_Y(p), 1, 1, 0);
    results_close(file, path);
}

/*
 * Load a model saved by save_params.
 *
 * Purpose: the --load option.
 *
 * Parameters:
 *   rnn    - receives the weights and biases
 *   scaler - receives the normalization
 *   path   - parameter file
 */
static void load_params(RNN *rnn, Scaler *scaler, const char *path)
{
    double *p = rnn->params;
    ParamsReader reader;

    memset(rnn, 0, sizeof(*rnn));
    params_open(&reader, path);
    params_expect(&reader, "network", "rnn");
    scaler->mean = params_read_number(&reader, "mean", -1e300, 1e300);
    scaler->std = params_read_number(&reader, "std", 1e-300, 1e300);
    params_read_matrix(&reader, "Wxh", W_XH(p), 1, HIDDEN, 0);
    params_read_matrix(&reader, "Whh", W_HH(p), HIDDEN, HIDDEN, HIDDEN);
    params_read_matrix(&reader, "Why", W_HY(p), 1, HIDDEN, 0);
    params_read_matrix(&reader, "bh", B_H(p), 1, HIDDEN, 0);
    params_read_matrix(&reader, "by", B_Y(p), 1, 1, 0);
    params_close(&reader);
}

/*
 * Run a trained network on a new series.
 *
 * Purpose: the --predict option.
 *
 * Parameters:
 *   rnn    - trained network
 *   scaler - normalization of the training data
 *   data   - CSV time series
 *   run    - name of the run
 *   forecast_steps - values to forecast after the series, or 0 for none
 */
static void run_prediction(RNN *rnn, const Scaler *scaler, const char *data,
                           const char *run, int forecast_steps)
{
    int count;
    double *series = timeseries_load_new(data, WINDOW, scaler, &count);
    char path[RESULTS_PATH_SIZE];

    results_predictions_path(path, run, data);
    save_predictions(rnn, series, count, WINDOW, count + 1, scaler, path);
    if (forecast_steps) {
        results_forecast_path(path, run, data);
        timeseries_save_forecast(path, predict_next, rnn, series, count,
                                 WINDOW, forecast_steps, scaler);
    }
    free(series);
}

/*
 * Compare BPTT gradients with finite differences.
 *
 * Purpose: verify the hand-written backward pass.
 *
 * Parameters:
 *   rnn    - freshly initialized network
 *   series - more than WINDOW normalized values
 *
 * Returns: 1 if the check passes, else 0.
 */
static int gradient_check(RNN *rnn, const double *series)
{
    const double eps = 1e-5;
    double analytic[PARAM_COUNT];
    double worst = 0.0;

    rnn_gradients(rnn, series, series + 1);
    memcpy(analytic, rnn->grads, sizeof(analytic));

    for (int i = 0; i < PARAM_COUNT; i++) {
        double saved = rnn->params[i];

        rnn->params[i] = saved + eps;
        rnn_forward(rnn, series);
        double plus = rnn_loss(rnn, series + 1);

        rnn->params[i] = saved - eps;
        rnn_forward(rnn, series);
        double minus = rnn_loss(rnn, series + 1);

        rnn->params[i] = saved;

        double numeric = (plus - minus) / (2.0 * eps);
        double scale = fabs(numeric) + fabs(analytic[i]);
        double diff = fabs(numeric - analytic[i]) / (scale > 1e-4 ? scale : 1e-4);
        if (diff > worst)
            worst = diff;
    }

    int passed = worst < 1e-5;
    printf("Gradient check over %d parameters: max relative error %.3e (%s)\n",
           PARAM_COUNT, worst, passed ? "PASS" : "FAIL");
    return passed;
}

/*
 * Prepare the training series, then train or check the gradients.
 *
 * Purpose: everything that happens without --load.
 *
 * Parameters:
 *   rnn         - network to set up and train
 *   scaler      - receives the normalization of the series
 *   data_path   - CSV time series, or NULL for the synthetic one
 *   train_ratio - fraction used for training
 *   epochs      - passes over the training windows
 *   csv_path    - extra file for the test predictions, or NULL
 *   history_path  - file to record training in, or NULL for none
 *   history_every - epochs between snapshots, or 0 for the default
 *   forecast_steps - values to forecast after the data, or 0 for none
 *   check_only  - 1 to check gradients instead of training
 *   run         - receives the name of the run, RESULTS_PATH_SIZE bytes
 *
 * Returns: 1 on success, 0 on any error.
 */
static int run_training(RNN *rnn, Scaler *scaler, const char *data_path,
                        double train_ratio, int epochs, const char *csv_path,
                        const char *history_path, int history_every,
                        int forecast_steps, int check_only, char *run)
{
    History history = {0};
    int count;
    double *series = data_path ? timeseries_load(data_path, &count)
                               : make_synthetic_series(&count);
    int split = timeseries_split(count, train_ratio);

    /* Training needs one window and its target; testing needs one value. */
    if (split <= WINDOW || split >= count) {
        fprintf(stderr, "%d values is too few for window %d and train ratio "
                "%g\n", count, WINDOW, train_ratio);
        free(series);
        return 0;
    }
    if (data_path)
        printf("Data: %s | %d values | %d training, %d test\n",
               data_path, count, split, count - split);

    *scaler = scaler_fit(series, split);
    scaler_apply(scaler, series, count);
    rnn_init(rnn, 7);

    int passed;
    if (check_only) {
        passed = gradient_check(rnn, series);
    } else {
        char path[RESULTS_PATH_SIZE];

        if (history_path)
            history_open(&history, history_path,
                         history_every ? history_every
                                       : DEFAULT_HISTORY_EVERY);
        train(rnn, series, split, epochs, &history);
        passed = evaluate(rnn, series, split, count, scaler, csv_path);

        results_run_name(run, "rnn", data_path ? data_path : "synthetic");
        save_params(rnn, scaler, run);
        results_predictions_path(path, run, NULL);
        save_predictions(rnn, series, count, split, count, scaler, path);
        if (forecast_steps) {
            results_forecast_path(path, run, NULL);
            timeseries_save_forecast(path, predict_next, rnn, series, count,
                                     WINDOW, forecast_steps, scaler);
        }
    }

    free(series);
    return passed;
}

/*
 * Parse options, then train or load a network and use it.
 *
 * Purpose: program entry point.
 *
 * Parameters:
 *   argc - number of arguments
 *   argv - the arguments
 *
 * Returns: EXIT_SUCCESS, or EXIT_FAILURE on any error.
 */
int main(int argc, char **argv)
{
    const char *csv_path = NULL;
    const char *data_path = NULL;
    double train_ratio = DEFAULT_TRAIN_RATIO;
    int epochs = DEFAULT_EPOCHS;
    int check_only = 0;
    const char *history_path = NULL;
    int history_every = 0;
    const char *load_path = NULL;
    const char *predict_path = NULL;
    int forecast_steps = 0;
    int training_option = 0;

    for (int a = 1; a < argc; a++) {
        const char *name = argv[a];
        int has_value = a + 1 < argc;

        if (strcmp(name, "--load") == 0 && has_value) {
            load_path = argv[++a];
            continue;
        }
        if (strcmp(name, "--predict") == 0 && has_value) {
            predict_path = argv[++a];
            continue;
        }
        if (strcmp(name, "--forecast") == 0 && has_value) {
            forecast_steps = (int)cli_number(name, argv[++a], 1,
                                             TIMESERIES_MAX_FORECAST);
            continue;
        }

        training_option = 1;
        if (strcmp(name, "--grad-check") == 0) {
            check_only = 1;
        } else if (strcmp(name, "--csv") == 0 && has_value) {
            csv_path = argv[++a];
        } else if (strcmp(name, "--history") == 0 && has_value) {
            history_path = argv[++a];
        } else if (strcmp(name, "--history-every") == 0 && has_value) {
            history_every = (int)cli_number(name, argv[++a], 1, 1000000);
        } else if (strcmp(name, "--data") == 0 && has_value) {
            data_path = argv[++a];
        } else if (strcmp(name, "--train-ratio") == 0 && has_value) {
            train_ratio = cli_number(name, argv[++a], 0.01, 0.99);
        } else if (strcmp(name, "--epochs") == 0 && has_value) {
            epochs = (int)cli_number(name, argv[++a], 1, 1000000);
        } else {
            fprintf(stderr,
                    "Usage: %s [--data FILE.csv] [--train-ratio X]\n"
                    "          [--epochs N] [--csv FILE] [--grad-check]\n"
                    "          [--history FILE.jsonl [--history-every N]]\n"
                    "          [--predict FILE.csv] [--forecast N]\n"
                    "       %s --load PARAMS --predict FILE.csv "
                    "[--forecast N]\n",
                    argv[0], argv[0]);
            return EXIT_FAILURE;
        }
    }
    if (load_path && (training_option || !predict_path)) {
        fprintf(stderr, "Use --load together with --predict only\n");
        return EXIT_FAILURE;
    }
    if (history_every && !history_path) {
        fprintf(stderr, "--history-every needs --history\n");
        return EXIT_FAILURE;
    }
    if (check_only && history_path) {
        fprintf(stderr, "--grad-check does not train, so it cannot record "
                "a history\n");
        return EXIT_FAILURE;
    }
    if (check_only && (predict_path || forecast_steps)) {
        fprintf(stderr, "--grad-check does not train a model to predict\n");
        return EXIT_FAILURE;
    }

    RNN rnn;
    Scaler scaler;
    char run[RESULTS_PATH_SIZE];

    if (load_path) {
        load_params(&rnn, &scaler, load_path);
        results_loaded_run_name(run, load_path);
    } else if (!run_training(&rnn, &scaler, data_path, train_ratio, epochs,
                             csv_path, history_path, history_every,
                             forecast_steps, check_only, run)) {
        return EXIT_FAILURE;
    }

    if (predict_path)
        run_prediction(&rnn, &scaler, predict_path, run, forecast_steps);
    return EXIT_SUCCESS;
}
