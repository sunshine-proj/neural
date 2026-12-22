/*
 * Multilayer perceptron optimized for time-series forecasting, in plain C
 * =======================================================================
 *
 * C counterpart of mlp_optimized.py. Predicts the next H values of a series
 * (--horizon, default 10) at once from the previous N values (--window,
 * default 50). Three choices make it a good forecaster, where a plain MLP
 * that predicts one value is not:
 *
 * 1. A linear part, fitted by least squares before training:
 *        linear = L x + c
 *    Smooth periodic series follow a linear rule (see linear_ar_optimized),
 *    so this part alone can be nearly perfect; gradient descent would find
 *    it only approximately. A small ridge penalty (--ridge, default 0.001)
 *    keeps the weights of L small: an exact fit of a nonlinear series can
 *    need weights of tens of thousands that cancel each other, and they
 *    would amplify the MLP's corrections each time a forecast is fed back,
 *    until it explodes.
 *
 * 2. An MLP that learns what the linear part misses, from the shape of the
 *    window relative to its last value, u_i = x_i - x_N (i < N):
 *        h1 = tanh(W1 u + b1),   h2 = tanh(W2 h1 + b2),   r = W3 h2 + b3
 *        prediction = linear + r
 *    W3 and b3 start at zero, so training starts from the linear forecast
 *    and can only improve on it. The linear part stays fixed in training.
 *
 * 3. All H values come out at once. A forecast feeds predictions back as
 *    input only once per H values, so errors build up much less often.
 *
 * The series is read from a CSV file (default ../data/timeseries.csv, see
 * ../common/timeseries.h), split into a training and a test part
 * (--train-ratio) and normalized with the training mean and standard
 * deviation. After training the program prints the test error of the linear
 * part alone and of the whole network, and the error of forecasts 1, 10 and
 * 50 steps ahead next to that of repeating the last value. --predict, --load
 * and --forecast work as for the other next-value predictors; the
 * predictions file holds the first value of each predicted block. With
 * --history FILE, training is recorded for the viewer (see
 * ../common/history.h): the weights of the MLP, the training loss and the
 * test loss as validation loss, every --history-every epochs. The fixed
 * linear part is not drawn. The parameter files are the same as those of
 * mlp_optimized.py, so each program can load the other's. --grad-check
 * verifies the backward pass.
 *
 * Build (from this folder):
 *     gcc -std=c99 -O2 -Wall -Wextra mlp_optimized.c ../common/timeseries.c \
 *         ../common/results.c ../common/cli.c ../common/least_squares.c \
 *         ../common/optimizer.c ../common/block_training.c \
 *         ../common/history.c -o mlp_optimized -lm
 *
 * Run:
 *     ./mlp_optimized
 *     ./mlp_optimized --horizon 20 --forecast 200
 *     ./mlp_optimized --grad-check
 *     ./mlp_optimized --history ../results/mlp_optimized_history.jsonl
 *     ./mlp_optimized --data other.csv --hidden-size 64 --epochs 100
 *     ./mlp_optimized --load ../results/mlp_optimized_c_timeseries_params.txt \
 *         --predict ../data/timeseries.csv
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/block_training.h"
#include "../common/cli.h"
#include "../common/history.h"
#include "../common/least_squares.h"
#include "../common/results.h"
#include "../common/timeseries.h"

#define NETWORK_NAME "mlp_optimized"
#define DEFAULT_WINDOW 50
/* The MLP sees the window relative to its last value, so it needs two. */
#define MIN_WINDOW 2
#define MAX_WINDOW 1000
#define DEFAULT_HORIZON 10
#define MAX_HORIZON 1000
#define DEFAULT_HIDDEN 32
#define MAX_HIDDEN 1024
#define DEFAULT_RIDGE 0.001
/* Every epoch is recorded: a run has few epochs. */
#define DEFAULT_HISTORY_EVERY 1

/* Where the weights of the MLP lie inside one flat array. */
typedef struct {
    double *W1, *b1;     /* M x (N - 1), M */
    double *W2, *b2;     /* M x M, M */
    double *W3, *b3;     /* H x M, H */
} MlpWeights;

typedef struct {
    int window;            /* N */
    int horizon;           /* H */
    int hidden;            /* M: units per hidden layer */

    /* Linear part, fitted by least squares and then fixed. */
    double *linear_weights;  /* H x N */
    double *linear_biases;   /* H */

    /* The trained MLP: parameters and gradients in two flat arrays, so the
     * shared training code can treat them as one vector. */
    int param_count;
    double *params, *grads;
    MlpWeights p, g;

    /* Values of the last forward pass, needed by the backward pass. */
    double *shape;         /* N - 1: window relative to its last value */
    double *h1, *h2;       /* M each */
    double *d_layer1, *d_layer2;   /* M each, backward scratch space */
} Network;

/*
 * Allocate zeroed memory or exit.
 *
 * Purpose: keep allocation error handling in one place.
 *
 * Parameters:
 *   count - number of elements
 *   size  - bytes per element
 *
 * Returns: the new block, which the caller frees.
 */
static void *xcalloc(size_t count, size_t size)
{
    void *p = calloc(count, size);
    if (!p) {
        fprintf(stderr, "Out of memory\n");
        exit(EXIT_FAILURE);
    }
    return p;
}

/*
 * Draw a uniform random number.
 *
 * Purpose: initialize parameters.
 *
 * Parameters:
 *   limit - the number lies between -limit and limit
 *
 * Returns: the random number.
 */
static double uniform(double limit)
{
    return limit * (2.0 * rand() / (double)RAND_MAX - 1.0);
}

/*
 * Point the weight names into a flat array.
 *
 * Purpose: give the parameters and their gradients the same layout.
 *
 * Parameters:
 *   w    - receives the pointers
 *   base - flat array of the network's param_count numbers
 *   m    - the network, with its sizes set
 */
static void point_weights(MlpWeights *w, double *base, const Network *m)
{
    int inputs = m->window - 1, M = m->hidden;

    w->W1 = base;
    w->b1 = w->W1 + M * inputs;
    w->W2 = w->b1 + M;
    w->b2 = w->W2 + M * M;
    w->W3 = w->b2 + M;
    w->b3 = w->W3 + m->horizon * M;
}

/*
 * Fill an array with random numbers.
 *
 * Purpose: initialize one weight matrix or bias vector with the usual
 * uniform(-1/sqrt(fan_in), 1/sqrt(fan_in)) range, which keeps tanh away from
 * saturation at the start.
 *
 * Parameters:
 *   values - array to fill
 *   count  - number of elements
 *   fan_in - inputs of each unit
 */
static void fill_uniform(double *values, int count, int fan_in)
{
    double limit = 1.0 / sqrt((double)fan_in);

    for (int i = 0; i < count; i++)
        values[i] = uniform(limit);
}

/*
 * Allocate a network with random hidden layers and a zero output.
 *
 * Purpose: the starting point of training, and the shape of the parameters
 * for --load.
 *
 * Parameters:
 *   m       - network to set up; release with network_free
 *   window  - N, past values per prediction, at least MIN_WINDOW
 *   horizon - H, values predicted at once
 *   hidden  - M, units in each of the two hidden layers
 */
static void network_init(Network *m, int window, int horizon, int hidden)
{
    int inputs = window - 1, M = hidden, H = horizon;

    m->window = window;
    m->horizon = horizon;
    m->hidden = hidden;
    m->linear_weights = xcalloc((size_t)H * window, sizeof(double));
    m->linear_biases = xcalloc(H, sizeof(double));

    m->param_count = M * inputs + M + M * M + M + H * M + H;
    m->params = xcalloc(m->param_count, sizeof(double));
    m->grads = xcalloc(m->param_count, sizeof(double));
    point_weights(&m->p, m->params, m);
    point_weights(&m->g, m->grads, m);

    fill_uniform(m->p.W1, M * inputs, inputs);
    fill_uniform(m->p.b1, M, inputs);
    fill_uniform(m->p.W2, M * M, M);
    fill_uniform(m->p.b2, M, M);
    /* W3 and b3 stay zero. */

    m->shape = xcalloc(inputs, sizeof(double));
    m->h1 = xcalloc(M, sizeof(double));
    m->h2 = xcalloc(M, sizeof(double));
    m->d_layer1 = xcalloc(M, sizeof(double));
    m->d_layer2 = xcalloc(M, sizeof(double));
}

/*
 * Release a network's memory.
 *
 * Purpose: pair with network_init.
 *
 * Parameters:
 *   m - the network
 */
static void network_free(Network *m)
{
    free(m->linear_weights);
    free(m->linear_biases);
    free(m->params);
    free(m->grads);
    free(m->shape);
    free(m->h1);
    free(m->h2);
    free(m->d_layer1);
    free(m->d_layer2);
}

/*
 * Compute one dense tanh layer.
 *
 * Purpose: the two hidden layers of the MLP.
 *
 * Parameters:
 *   W       - rows x columns weights
 *   b       - rows biases
 *   input   - columns values
 *   rows    - units of the layer
 *   columns - inputs of each unit
 *   output  - receives rows activations
 */
static void tanh_layer(const double *W, const double *b, const double *input,
                       int rows, int columns, double *output)
{
    for (int j = 0; j < rows; j++) {
        double sum = b[j];

        for (int i = 0; i < columns; i++)
            sum += W[j * columns + i] * input[i];
        output[j] = tanh(sum);
    }
}

/*
 * Predict a block with the linear part alone.
 *
 * Purpose: half of the forward pass, and the comparison the program prints
 * after training.
 *
 * Parameters:
 *   model        - the Network
 *   window       - N normalized values
 *   block_values - receives H predictions
 */
static void predict_linear(void *model, const double *window,
                           double *block_values)
{
    const Network *m = model;

    for (int h = 0; h < m->horizon; h++) {
        double sum = m->linear_biases[h];

        for (int i = 0; i < m->window; i++)
            sum += m->linear_weights[h * m->window + i] * window[i];
        block_values[h] = sum;
    }
}

/*
 * Predict the block after one window.
 *
 * Purpose: the forward pass of training, predictions and forecasts. The
 * values of the hidden layers stay saved for the backward pass.
 *
 * Parameters:
 *   model        - the Network
 *   window       - N normalized values
 *   block_values - receives H predictions
 */
static void predict(void *model, const double *window, double *block_values)
{
    Network *m = model;
    int inputs = m->window - 1, M = m->hidden;

    for (int i = 0; i < inputs; i++)
        m->shape[i] = window[i] - window[inputs];
    tanh_layer(m->p.W1, m->p.b1, m->shape, M, inputs, m->h1);
    tanh_layer(m->p.W2, m->p.b2, m->h1, M, M, m->h2);

    predict_linear(m, window, block_values);
    for (int h = 0; h < m->horizon; h++) {
        double correction = m->p.b3[h];

        for (int j = 0; j < M; j++)
            correction += m->p.W3[h * M + j] * m->h2[j];
        block_values[h] += correction;
    }
}

/*
 * Learn from one sample.
 *
 * Purpose: the backward pass, used by the shared training code. The linear
 * part adds a constant, so the output gradient flows only into the MLP.
 *
 * Parameters:
 *   model   - the Network
 *   window  - N normalized values
 *   targets - the H real values that follow them
 *   weight  - factor of this sample's gradient, 1 / batch size
 *
 * Returns: the mean squared error over the block.
 */
static double learn(void *model, const double *window, const double *targets,
                    double weight)
{
    Network *m = model;
    int inputs = m->window - 1, M = m->hidden, H = m->horizon;
    double predictions[MAX_HORIZON], squared_error = 0.0;

    predict(m, window, predictions);
    memset(m->d_layer2, 0, M * sizeof(double));

    for (int h = 0; h < H; h++) {
        double error = predictions[h] - targets[h];
        double d_output = weight * 2.0 * error / H;

        squared_error += error * error;
        m->g.b3[h] += d_output;
        for (int j = 0; j < M; j++) {
            m->g.W3[h * M + j] += d_output * m->h2[j];
            m->d_layer2[j] += m->p.W3[h * M + j] * d_output;
        }
    }

    memset(m->d_layer1, 0, M * sizeof(double));
    for (int j = 0; j < M; j++) {
        double d = m->d_layer2[j] * (1.0 - m->h2[j] * m->h2[j]);

        m->g.b2[j] += d;
        for (int i = 0; i < M; i++) {
            m->g.W2[j * M + i] += d * m->h1[i];
            m->d_layer1[i] += m->p.W2[j * M + i] * d;
        }
    }

    for (int j = 0; j < M; j++) {
        double d = m->d_layer1[j] * (1.0 - m->h1[j] * m->h1[j]);

        m->g.b1[j] += d;
        for (int i = 0; i < inputs; i++)
            m->g.W1[j * inputs + i] += d * m->shape[i];
    }
    return squared_error / H;
}

/* Settings of a training run, from the command line. */
typedef struct {
    const char *data_file;
    double train_ratio;
    int window, horizon, hidden;
    int epochs, batch_size;
    double learning_rate, ridge;
    unsigned seed;
    int check_only;
    const char *predict_path;
    int forecast_steps;
    const char *history_path;
    int history_every;
} Settings;

/*
 * Write the weights of the MLP for a history snapshot.
 *
 * Purpose: the viewer draws the MLP as layers of N - 1, M, M and H neurons;
 * it wants weights[l][i][j] from neuron i to neuron j, the transpose of the
 * stored (unit, input) matrices. The fixed linear part has no place in that
 * drawing.
 *
 * Parameters:
 *   model - the Network
 *   file  - open history file, inside a snapshot line
 */
static void write_history(void *model, FILE *file)
{
    const Network *m = model;
    int inputs = m->window - 1, M = m->hidden, H = m->horizon;

    fputs(",\"weights\":[", file);
    history_write_transpose(file, m->p.W1, M, inputs, inputs);
    fputc(',', file);
    history_write_transpose(file, m->p.W2, M, M, M);
    fputc(',', file);
    history_write_transpose(file, m->p.W3, H, M, M);
    fputs("],\"biases\":[", file);
    history_write_numbers(file, m->p.b1, M);
    fputc(',', file);
    history_write_numbers(file, m->p.b2, M);
    fputc(',', file);
    history_write_numbers(file, m->p.b3, H);
    fputc(']', file);
}

/*
 * Open the history file and write its header, if --history was given.
 *
 * Purpose: describe the network for the viewer before the first snapshot.
 *
 * Parameters:
 *   history - receives the history; stays disabled without --history
 *   s       - settings from the command line
 */
static void open_history(History *history, const Settings *s)
{
    int layers[] = {s->window - 1, s->hidden, s->hidden, s->horizon};

    if (!s->history_path)
        return;
    history_open(history, s->history_path,
                 s->history_every ? s->history_every : DEFAULT_HISTORY_EVERY);
    history_write_header(history, &(HistoryHeader){
        .network = NETWORK_NAME, .task = "series", .activation = "tanh",
        .epochs = s->epochs, .layers = layers, .layer_count = 4});
}

/*
 * Fit the linear part by least squares.
 *
 * Purpose: give the network the best linear forecast before the MLP starts
 * learning what it misses. Each training window gives one equation with H
 * targets: L x + c = the next H values.
 *
 * Parameters:
 *   m      - network to update
 *   series - normalized series
 *   split  - index of the first test value
 *   ridge  - penalty on the squared linear weights, at least 0
 */
static void fit_linear_part(Network *m, const double *series, int split,
                            double ridge)
{
    int N = m->window, H = m->horizon, n = N + 1;
    int samples = split - N - H + 1;
    double *equation = xcalloc((size_t)n + H, sizeof(double));
    double *solution = xcalloc((size_t)n * H, sizeof(double));
    LeastSquares problem;

    least_squares_init(&problem, n, H);
    for (int t = N; t < N + samples; t++) {
        memcpy(equation, series + t - N, N * sizeof(double));
        equation[N] = 1.0;
        memcpy(equation + n, series + t, H * sizeof(double));
        least_squares_add(&problem, equation);
    }
    least_squares_add_ridge(&problem, N, ridge, samples);
    least_squares_solve(&problem, solution);

    /* Row i of the solution belongs to input i, column h to output h. */
    for (int h = 0; h < H; h++) {
        for (int i = 0; i < N; i++)
            m->linear_weights[h * N + i] = solution[i * H + h];
        m->linear_biases[h] = solution[N * H + h];
    }
    least_squares_free(&problem);
    free(equation);
    free(solution);
}

/*
 * Describe the network to the shared training code.
 *
 * Purpose: connect the network with block_train and block_gradient_check.
 *
 * Parameters:
 *   m - the network
 *
 * Returns: the learner.
 */
static BlockLearner make_learner(Network *m)
{
    BlockLearner learner = {m, m->window, m->horizon, m->param_count,
                            m->params, m->grads, predict, learn,
                            write_history};
    return learner;
}

/*
 * Save the sizes, normalization and all parameters.
 *
 * Purpose: let a later run use the model with --load.
 *
 * Parameters:
 *   m      - trained network
 *   scaler - normalization of the training data
 *   run    - name of the run
 */
static void save_params(const Network *m, const Scaler *scaler,
                        const char *run)
{
    int inputs = m->window - 1, M = m->hidden, H = m->horizon;
    double window = m->window, horizon = H, hidden = M;
    char path[RESULTS_PATH_SIZE];

    results_params_path(path, run);

    FILE *file = results_create(path);
    params_write_text(file, "network", NETWORK_NAME);
    params_write_matrix(file, "window", &window, 1, 1, 0);
    params_write_matrix(file, "horizon", &horizon, 1, 1, 0);
    params_write_matrix(file, "hidden_size", &hidden, 1, 1, 0);
    params_write_matrix(file, "mean", &scaler->mean, 1, 1, 0);
    params_write_matrix(file, "std", &scaler->std, 1, 1, 0);
    params_write_matrix(file, "linear_weights", m->linear_weights, 1,
                        H * m->window, 0);
    params_write_matrix(file, "linear_biases", m->linear_biases, 1, H, 0);
    params_write_matrix(file, "weights1", m->p.W1, 1, M * inputs, 0);
    params_write_matrix(file, "biases1", m->p.b1, 1, M, 0);
    params_write_matrix(file, "weights2", m->p.W2, 1, M * M, 0);
    params_write_matrix(file, "biases2", m->p.b2, 1, M, 0);
    params_write_matrix(file, "weights3", m->p.W3, 1, H * M, 0);
    params_write_matrix(file, "biases3", m->p.b3, 1, H, 0);
    results_close(file, path);
}

/*
 * Load a model saved by save_params, in C or Python.
 *
 * Purpose: the --load option.
 *
 * Parameters:
 *   m      - receives the network; release with network_free
 *   scaler - receives the normalization
 *   path   - parameter file
 */
static void load_params(Network *m, Scaler *scaler, const char *path)
{
    ParamsReader reader;

    params_open(&reader, path);
    params_expect(&reader, "network", NETWORK_NAME);
    int window = (int)params_read_number(&reader, "window", MIN_WINDOW,
                                         MAX_WINDOW);
    int H = (int)params_read_number(&reader, "horizon", 1, MAX_HORIZON);
    int M = (int)params_read_number(&reader, "hidden_size", 1, MAX_HIDDEN);
    scaler->mean = params_read_number(&reader, "mean", -1e300, 1e300);
    scaler->std = params_read_number(&reader, "std", 1e-300, 1e300);

    int inputs = window - 1;
    network_init(m, window, H, M);
    params_read_matrix(&reader, "linear_weights", m->linear_weights, 1,
                       H * window, 0);
    params_read_matrix(&reader, "linear_biases", m->linear_biases, 1, H, 0);
    params_read_matrix(&reader, "weights1", m->p.W1, 1, M * inputs, 0);
    params_read_matrix(&reader, "biases1", m->p.b1, 1, M, 0);
    params_read_matrix(&reader, "weights2", m->p.W2, 1, M * M, 0);
    params_read_matrix(&reader, "biases2", m->p.b2, 1, M, 0);
    params_read_matrix(&reader, "weights3", m->p.W3, 1, H * M, 0);
    params_read_matrix(&reader, "biases3", m->p.b3, 1, H, 0);
    params_close(&reader);
}

/*
 * Predict a range of positions and save the results.
 *
 * Purpose: used for the test part and for --predict data. Each value is the
 * first of the block predicted from the window before it.
 *
 * Parameters:
 *   m      - trained network
 *   series - normalized series
 *   count  - length of the series
 *   first  - first position to predict, at least m->window
 *   stop   - one past the last position, at most count + 1
 *   scaler - restores the original scale
 *   path   - CSV file to write
 */
static void save_predictions(Network *m, const double *series, int count,
                             int first, int stop, const Scaler *scaler,
                             const char *path)
{
    double *predictions = xcalloc(stop - first, sizeof(double));
    double block_values[MAX_HORIZON];

    for (int t = first; t < stop; t++) {
        predict(m, series + t - m->window, block_values);
        predictions[t - first] = block_values[0];
    }
    timeseries_save_predictions(path, series, count, first, predictions,
                                stop - first, scaler);
    free(predictions);
}

/*
 * Forecast values after the end of a series and save them.
 *
 * Purpose: the --forecast option.
 *
 * Parameters:
 *   m      - trained network
 *   series - normalized series, at least m->window values
 *   count  - length of the series
 *   steps  - number of values to forecast
 *   scaler - restores the original scale
 *   run    - name of the run
 *   data   - the --predict file, or NULL for the training data
 */
static void run_forecast(Network *m, const double *series, int count,
                         int steps, const Scaler *scaler, const char *run,
                         const char *data)
{
    char path[RESULTS_PATH_SIZE];

    results_forecast_path(path, run, data);
    timeseries_save_block_forecast(path, predict, m, series, count,
                                   m->window, m->horizon, steps, scaler);
}

/*
 * Run a trained network on a new series.
 *
 * Purpose: the --predict option.
 *
 * Parameters:
 *   m              - trained network
 *   scaler         - normalization of the training data
 *   data           - CSV time series
 *   run            - name of the run
 *   forecast_steps - values to forecast after the series, or 0 for none
 */
static void run_prediction(Network *m, const Scaler *scaler, const char *data,
                           const char *run, int forecast_steps)
{
    int count;
    double *series = timeseries_load_new(data, m->window, scaler, &count);
    char path[RESULTS_PATH_SIZE];

    results_predictions_path(path, run, data);
    save_predictions(m, series, count, m->window, count + 1, scaler, path);
    if (forecast_steps)
        run_forecast(m, series, count, forecast_steps, scaler, run, data);
    free(series);
}


/*
 * Load the data, train the network, report and save the results.
 *
 * Purpose: the training run of the program, or the gradient check.
 *
 * Parameters:
 *   s - settings from the command line
 *
 * Returns: EXIT_SUCCESS, or EXIT_FAILURE if a gradient check failed.
 */
static int train_and_report(const Settings *s)
{
    int count, status = EXIT_SUCCESS;
    double *series = timeseries_load(s->data_file, &count);
    /* The least-squares fit needs more training samples than unknowns. */
    int split = timeseries_block_split(s->data_file, count, s->train_ratio,
                                       s->window, s->horizon, s->window + 1);

    printf("Data: %s | %d values | %d training, %d test\n",
           s->data_file, count, split, count - split);
    Scaler scaler = scaler_fit(series, split);
    scaler_apply(&scaler, series, count);

    srand(s->seed);
    Network m;
    network_init(&m, s->window, s->horizon, s->hidden);
    fit_linear_part(&m, series, split, s->ridge);
    BlockLearner learner = make_learner(&m);

    if (s->check_only) {
        /* With a zero output layer most gradients would be zero. */
        for (int i = 0; i < s->horizon * s->hidden; i++)
            m.p.W3[i] = uniform(1.0);
        if (!block_gradient_check(&learner, series))
            status = EXIT_FAILURE;
        network_free(&m);
        free(series);
        return status;
    }

    printf("Linear part fitted by least squares on %d windows; training "
           "%d-unit hidden layers\n", split - s->window - s->horizon + 1,
           s->hidden);
    History history = {0};
    open_history(&history, s);
    block_train(&learner, series, split, count, s->epochs, s->batch_size,
                s->learning_rate, &history);
    printf("Test MSE over all %d outputs: linear part alone %.3e | whole "
           "network %.3e\n", s->horizon,
           block_mean_error(predict_linear, &m, s->window, s->horizon,
                            series, split, count),
           block_mean_error(predict, &m, s->window, s->horizon, series,
                            split, count));
    timeseries_print_forecast_errors(predict, &m, series, count, split,
                                     s->window, s->horizon);

    char run[RESULTS_PATH_SIZE], path[RESULTS_PATH_SIZE];
    results_run_name(run, NETWORK_NAME, s->data_file);
    printf("\n");
    save_params(&m, &scaler, run);
    results_predictions_path(path, run, NULL);
    save_predictions(&m, series, count, split, count, &scaler, path);
    if (s->forecast_steps)
        run_forecast(&m, series, count, s->forecast_steps, &scaler, run,
                     NULL);
    if (s->predict_path)
        run_prediction(&m, &scaler, s->predict_path, run, s->forecast_steps);

    network_free(&m);
    free(series);
    return status;
}

/*
 * Print the command-line help.
 *
 * Purpose: explain the options after bad arguments.
 *
 * Parameters:
 *   program - name the program was started with
 */
static void usage(const char *program)
{
    fprintf(stderr,
            "Usage: %s [--data FILE.csv] [--train-ratio X] [--window N]\n"
            "          [--horizon H] [--hidden-size N] [--ridge X]\n"
            "          [--epochs N] [--batch-size N] [--learning-rate X]\n"
            "          [--seed N] [--grad-check]\n"
            "          [--history FILE.jsonl [--history-every N]]\n"
            "          [--predict FILE.csv] [--forecast N]\n"
            "       %s --load PARAMS --predict FILE.csv [--forecast N]\n",
            program, program);
}

/*
 * Parse options, then train, check or load the network.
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
    Settings s = {TIMESERIES_DEFAULT_FILE, 0.9, DEFAULT_WINDOW,
                  DEFAULT_HORIZON, DEFAULT_HIDDEN, 30, 32, 0.001,
                  DEFAULT_RIDGE, 42, 0, NULL, 0, NULL, 0};
    const char *load_path = NULL;
    int training_option = 0;

    for (int a = 1; a < argc; a++) {
        const char *name = argv[a];

        if (strcmp(name, "--grad-check") == 0) {
            s.check_only = 1;
            training_option = 1;
            continue;
        }
        if (a + 1 >= argc) {
            usage(argv[0]);
            return EXIT_FAILURE;
        }
        const char *value = argv[++a];

        if (strcmp(name, "--load") == 0)
            load_path = value;
        else if (strcmp(name, "--predict") == 0)
            s.predict_path = value;
        else if (strcmp(name, "--forecast") == 0)
            s.forecast_steps = (int)cli_number(name, value, 1,
                                               TIMESERIES_MAX_FORECAST);
        else {
            training_option = 1;
            if (strcmp(name, "--data") == 0)
                s.data_file = value;
            else if (strcmp(name, "--train-ratio") == 0)
                s.train_ratio = cli_number(name, value, 0.01, 0.99);
            else if (strcmp(name, "--window") == 0)
                s.window = (int)cli_number(name, value, MIN_WINDOW,
                                           MAX_WINDOW);
            else if (strcmp(name, "--horizon") == 0)
                s.horizon = (int)cli_number(name, value, 1, MAX_HORIZON);
            else if (strcmp(name, "--hidden-size") == 0)
                s.hidden = (int)cli_number(name, value, 1, MAX_HIDDEN);
            else if (strcmp(name, "--ridge") == 0)
                s.ridge = cli_number(name, value, 0.0, 1.0);
            else if (strcmp(name, "--epochs") == 0)
                s.epochs = (int)cli_number(name, value, 1, 1000000);
            else if (strcmp(name, "--batch-size") == 0)
                s.batch_size = (int)cli_number(name, value, 1,
                                               TIMESERIES_MAX_VALUES);
            else if (strcmp(name, "--learning-rate") == 0)
                s.learning_rate = cli_number(name, value, 1e-12, 10.0);
            else if (strcmp(name, "--seed") == 0)
                s.seed = (unsigned)cli_number(name, value, 0, 4294967295.0);
            else if (strcmp(name, "--history") == 0)
                s.history_path = value;
            else if (strcmp(name, "--history-every") == 0)
                s.history_every = (int)cli_number(name, value, 1, 1000000);
            else {
                usage(argv[0]);
                return EXIT_FAILURE;
            }
        }
    }

    if (s.check_only && (s.predict_path || s.forecast_steps ||
                         s.history_path)) {
        fprintf(stderr, "--grad-check does not train a model to predict or "
                "record\n");
        return EXIT_FAILURE;
    }
    if (s.history_every && !s.history_path) {
        fprintf(stderr, "--history-every needs --history\n");
        return EXIT_FAILURE;
    }
    if (!load_path)
        return train_and_report(&s);

    if (training_option || !s.predict_path) {
        fprintf(stderr, "Use --load together with --predict only\n");
        return EXIT_FAILURE;
    }

    Network m;
    Scaler scaler;
    char run[RESULTS_PATH_SIZE];

    load_params(&m, &scaler, load_path);
    results_loaded_run_name(run, load_path);
    run_prediction(&m, &scaler, s.predict_path, run, s.forecast_steps);
    network_free(&m);
    return EXIT_SUCCESS;
}
