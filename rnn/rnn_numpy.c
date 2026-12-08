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
 * Build (from this folder):
 *     gcc -std=c99 -O2 -Wall -Wextra rnn_numpy.c ../common/timeseries.c \
 *         ../common/cli.c -o rnn_numpy -lm
 *
 * Run:
 *     ./rnn_numpy
 *     ./rnn_numpy --data ../data/timeseries.csv --train-ratio 0.9 --epochs 10
 *     ./rnn_numpy --csv predictions.csv    (save test predictions for plotting)
 *     ./rnn_numpy --grad-check             (compare BPTT with numerical gradients)
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/cli.h"
#include "../common/timeseries.h"

#define SYNTHETIC_POINTS 1200
#define DEFAULT_TRAIN_RATIO 0.8
#define DEFAULT_EPOCHS 25
#define WINDOW 20

#define HIDDEN 24
#define LEARNING_RATE 0.005
#define CLIP_NORM 1.0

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
 * Train on all windows of the training part.
 *
 * Purpose: fit the network and print the loss per epoch.
 *
 * Parameters:
 *   rnn    - the network
 *   series - normalized series
 *   split  - index of the first test value, greater than WINDOW
 *   epochs - passes over the windows
 */
static void train(RNN *rnn, const double *series, int split, int epochs)
{
    int window_count = split - WINDOW;
    int *order = malloc((size_t)window_count * sizeof(int));

    if (!order) {
        fprintf(stderr, "Out of memory\n");
        exit(EXIT_FAILURE);
    }
    srand(42);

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
    }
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
        fprintf(csv, "step,actual,prediction\n");
    }

    for (int target = split; target < count; target++) {
        rnn_forward(rnn, series + target - WINDOW);

        double predicted = scaler_restore(scaler, rnn->y[WINDOW - 1]);
        double actual = scaler_restore(scaler, series[target]);

        total += (predicted - actual) * (predicted - actual);
        if (csv)
            fprintf(csv, "%d,%.8f,%.8f\n", target - split, actual, predicted);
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
 * Parse options, prepare the series, then train or check.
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

    for (int a = 1; a < argc; a++) {
        const char *name = argv[a];
        int has_value = a + 1 < argc;

        if (strcmp(name, "--grad-check") == 0) {
            check_only = 1;
        } else if (strcmp(name, "--csv") == 0 && has_value) {
            csv_path = argv[++a];
        } else if (strcmp(name, "--data") == 0 && has_value) {
            data_path = argv[++a];
        } else if (strcmp(name, "--train-ratio") == 0 && has_value) {
            train_ratio = cli_number(name, argv[++a], 0.01, 0.99);
        } else if (strcmp(name, "--epochs") == 0 && has_value) {
            epochs = (int)cli_number(name, argv[++a], 1, 1000000);
        } else {
            fprintf(stderr,
                    "Usage: %s [--data FILE.csv] [--train-ratio X]\n"
                    "          [--epochs N] [--csv FILE] [--grad-check]\n",
                    argv[0]);
            return EXIT_FAILURE;
        }
    }

    int count;
    double *series = data_path ? timeseries_load(data_path, &count)
                               : make_synthetic_series(&count);
    int split = timeseries_split(count, train_ratio);

    /* Training needs one window and its target; testing needs one value. */
    if (split <= WINDOW || split >= count) {
        fprintf(stderr, "%d values is too few for window %d and train ratio "
                "%g\n", count, WINDOW, train_ratio);
        free(series);
        return EXIT_FAILURE;
    }
    if (data_path)
        printf("Data: %s | %d values | %d training, %d test\n",
               data_path, count, split, count - split);

    Scaler scaler = scaler_fit(series, split);
    scaler_apply(&scaler, series, count);

    RNN rnn;
    rnn_init(&rnn, 7);

    int passed;
    if (check_only) {
        passed = gradient_check(&rnn, series);
    } else {
        train(&rnn, series, split, epochs);
        passed = evaluate(&rnn, series, split, count, &scaler, csv_path);
    }

    free(series);
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
