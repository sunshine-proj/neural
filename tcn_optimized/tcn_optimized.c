/*
 * Temporal convolutional network (TCN) for time-series forecasting, in C
 * ======================================================================
 *
 * C counterpart of tcn_optimized.py. Predicts the next H values of a series
 * (--horizon, default 10) at once from the previous N values (--window,
 * default 64) with causal, dilated convolutions instead of a recurrent
 * state:
 *
 *     z_0[t]     = w_in u_t + b_in                     (C channels per step)
 *     a_l[t]     = E_l z_l[t - d_l] + K_l z_l[t] + c_l (kernel of two taps)
 *     z_{l+1}[t] = z_l[t] + relu(a_l[t])               (residual connection)
 *     prediction = x_N + W_out z_L[N] + b_out
 *
 * where u_t = x_t - x_N is the window relative to its last value, d_l = 2^l
 * is the dilation of level l, and z_l[t - d] counts as 0 before the window
 * starts (causal padding). Doubling the dilation at every level makes the
 * receptive field 2^L, so L = ceil(log2 N) levels see the whole window with
 * only L weight matrices per tap; an RNN would need N steps in sequence.
 * Every position of a level is computed independently, which is why TCNs
 * train fast. Choices that make it a better forecaster:
 *
 * - It sees the window relative to its last value and predicts the change
 *   from it, so the same weights serve at any level of the series.
 * - The output layer starts at zero: training starts from the forecast
 *   "repeat the last value" and learns how to improve on it.
 * - All H values come out at once, so a forecast feeds predictions back as
 *   input only once per H values.
 *
 * The series is read from a CSV file (default ../data/timeseries.csv, see
 * ../common/timeseries.h), split into a training and a test part
 * (--train-ratio) and normalized with the training mean and standard
 * deviation. After training the program prints the error of forecasts 1, 10
 * and 50 steps ahead next to that of repeating the last value. --predict,
 * --load and --forecast work as for the other next-value predictors; the
 * predictions file holds the first value of each predicted block. With
 * --history FILE, training is recorded for the viewer (see
 * ../common/history.h) as convolutions along time: the input layer (1 tap),
 * the levels (2 taps, dilation 2^l) and the output layer (1 tap, read at the
 * last position), with the training loss and the test loss as validation
 * loss, every --history-every epochs. The parameter files are the same as
 * those of tcn_optimized.py, so each program can load the other's.
 * --grad-check verifies the backward pass.
 *
 * Build (from this folder):
 *     gcc -std=c99 -O2 -Wall -Wextra tcn_optimized.c ../common/timeseries.c \
 *         ../common/results.c ../common/cli.c ../common/optimizer.c \
 *         ../common/block_training.c ../common/history.c \
 *         -o tcn_optimized -lm
 *
 * Run:
 *     ./tcn_optimized
 *     ./tcn_optimized --channels 32 --epochs 50 --forecast 200
 *     ./tcn_optimized --grad-check
 *     ./tcn_optimized --history ../results/tcn_optimized_history.jsonl
 *     ./tcn_optimized --load ../results/tcn_optimized_c_timeseries_params.txt \
 *         --predict ../data/timeseries.csv
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/block_training.h"
#include "../common/cli.h"
#include "../common/history.h"
#include "../common/results.h"
#include "../common/timeseries.h"

#define NETWORK_NAME "tcn_optimized"
#define DEFAULT_WINDOW 64
#define MAX_WINDOW 1000
/* 2^10 = 1024 values cover the longest window. */
#define MAX_LEVELS 10
#define DEFAULT_HORIZON 10
#define MAX_HORIZON 1000
#define DEFAULT_CHANNELS 16
#define MAX_CHANNELS 256
/* Every epoch is recorded: a run has few epochs. */
#define DEFAULT_HISTORY_EVERY 1

/* Where the weights lie inside one flat array. */
typedef struct {
    double *input_weights, *input_biases;   /* C, C */
    double *earlier[MAX_LEVELS];            /* C x C: tap at t - d_l */
    double *current[MAX_LEVELS];            /* C x C: tap at t */
    double *biases[MAX_LEVELS];             /* C */
    double *output_weights, *output_biases; /* H x C, H */
} TcnWeights;

typedef struct {
    int window;            /* N */
    int horizon;           /* H */
    int channels;          /* C */
    int levels;            /* L */

    /* Parameters and gradients in two flat arrays, so the shared training
     * code can treat them as one vector. */
    int param_count;
    double *params, *grads;
    TcnWeights p, g;

    /* Values of the last forward pass, needed by the backward pass. */
    double *shape;         /* N: window relative to its last value */
    double *z;             /* (L + 1) x N x C: input of each level */
    double *a;             /* L x N x C: pre-activations */
    double *d_z, *d_a;     /* N x C each, backward scratch space */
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
 * Number of convolution levels needed to see a whole window.
 *
 * Purpose: level l has dilation 2^l, so L levels see 2^L values; the
 * smallest L with 2^L >= window is used.
 *
 * Parameters:
 *   window - N, values per input, 1 to MAX_WINDOW
 *
 * Returns: L, at least 1.
 */
static int level_count(int window)
{
    int levels = 1;

    while ((1 << levels) < window)
        levels++;
    return levels;
}

/*
 * Point the weight names into a flat array.
 *
 * Purpose: give the parameters and their gradients the same layout, in the
 * order of the parameter file.
 *
 * Parameters:
 *   w    - receives the pointers
 *   base - flat array of the network's param_count numbers
 *   m    - the network, with its sizes set
 */
static void point_weights(TcnWeights *w, double *base, const Network *m)
{
    int C = m->channels;
    double *next = base;

    w->input_weights = next;
    w->input_biases = next += C;
    next += C;
    for (int l = 0; l < m->levels; l++) {
        w->earlier[l] = next;
        w->current[l] = next += C * C;
        w->biases[l] = next += C * C;
        next += C;
    }
    w->output_weights = next;
    w->output_biases = next + m->horizon * C;
}

/*
 * Allocate a network with random convolutions and a zero output.
 *
 * Purpose: the starting point of training, and the shape of the parameters
 * for --load.
 *
 * Parameters:
 *   m        - network to set up; release with network_free
 *   window   - N, past values per prediction
 *   horizon  - H, values predicted at once
 *   channels - C, values per time step inside the network
 */
static void network_init(Network *m, int window, int horizon, int channels)
{
    int N = window, C = channels, L = level_count(window);

    m->window = N;
    m->horizon = horizon;
    m->channels = C;
    m->levels = L;
    m->param_count = 2 * C + L * (2 * C * C + C) + horizon * C + horizon;
    m->params = xcalloc(m->param_count, sizeof(double));
    m->grads = xcalloc(m->param_count, sizeof(double));
    point_weights(&m->p, m->params, m);
    point_weights(&m->g, m->grads, m);

    for (int c = 0; c < C; c++) {
        m->p.input_weights[c] = uniform(1.0);
        m->p.input_biases[c] = uniform(1.0);
    }
    /* The usual uniform(-1/sqrt(fan_in), 1/sqrt(fan_in)) range; a
     * convolution unit reads two taps of C channels. */
    double limit = 1.0 / sqrt(2.0 * C);
    for (int l = 0; l < L; l++) {
        for (int i = 0; i < C * C; i++)
            m->p.earlier[l][i] = uniform(limit);
        for (int i = 0; i < C * C; i++)
            m->p.current[l][i] = uniform(limit);
        for (int c = 0; c < C; c++)
            m->p.biases[l][c] = uniform(limit);
    }
    /* The output weights and biases stay zero. */

    m->shape = xcalloc(N, sizeof(double));
    m->z = xcalloc((size_t)(L + 1) * N * C, sizeof(double));
    m->a = xcalloc((size_t)L * N * C, sizeof(double));
    m->d_z = xcalloc((size_t)N * C, sizeof(double));
    m->d_a = xcalloc((size_t)N * C, sizeof(double));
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
    free(m->params);
    free(m->grads);
    free(m->shape);
    free(m->z);
    free(m->a);
    free(m->d_z);
    free(m->d_a);
}

/*
 * Locate the values of one level.
 *
 * Purpose: index z, which holds N x C values per level.
 *
 * Parameters:
 *   m     - the network
 *   level - 0 for the input of the first convolution, L for the output
 *
 * Returns: pointer to position 0, channel 0 of that level.
 */
static double *level_values(const Network *m, int level)
{
    return m->z + (size_t)level * m->window * m->channels;
}

/*
 * Compute one convolution level at every position.
 *
 * Purpose: part of the forward pass: a_l[t] = E z[t - d] + K z[t] + c, then
 * the residual output z + relu(a).
 *
 * Parameters:
 *   m     - the network, with level `level` of z filled
 *   level - level to compute
 */
static void convolution_forward(Network *m, int level)
{
    int N = m->window, C = m->channels, d = 1 << level;
    const double *z = level_values(m, level);
    double *z_next = level_values(m, level + 1);
    double *a = m->a + (size_t)level * N * C;
    const double *E = m->p.earlier[level], *K = m->p.current[level];

    for (int t = 0; t < N; t++) {
        for (int j = 0; j < C; j++) {
            double sum = m->p.biases[level][j];

            for (int k = 0; k < C; k++)
                sum += K[j * C + k] * z[t * C + k];
            if (t >= d)    /* before the window the earlier tap reads 0 */
                for (int k = 0; k < C; k++)
                    sum += E[j * C + k] * z[(t - d) * C + k];

            a[t * C + j] = sum;
            z_next[t * C + j] = z[t * C + j] + (sum > 0.0 ? sum : 0.0);
        }
    }
}

/*
 * Predict the block after one window.
 *
 * Purpose: the forward pass of training, predictions and forecasts. The
 * values of every level stay saved for the backward pass.
 *
 * Parameters:
 *   model        - the Network
 *   window       - N normalized values
 *   block_values - receives H predictions
 */
static void predict(void *model, const double *window, double *block_values)
{
    Network *m = model;
    int N = m->window, C = m->channels;
    double last = window[N - 1];
    double *z0 = level_values(m, 0);

    for (int t = 0; t < N; t++) {
        m->shape[t] = window[t] - last;
        for (int c = 0; c < C; c++)
            z0[t * C + c] = m->p.input_weights[c] * m->shape[t]
                            + m->p.input_biases[c];
    }
    for (int l = 0; l < m->levels; l++)
        convolution_forward(m, l);

    const double *features = level_values(m, m->levels) + (N - 1) * C;
    for (int h = 0; h < m->horizon; h++) {
        double sum = last + m->p.output_biases[h];

        for (int c = 0; c < C; c++)
            sum += m->p.output_weights[h * C + c] * features[c];
        block_values[h] = sum;
    }
}

/*
 * Backpropagate through one convolution level.
 *
 * Purpose: part of the backward pass. On entry m->d_z holds the gradient
 * for the level's output; on exit that for its input. The gradient passes
 * through the residual connection unchanged, through the current tap to the
 * same position, and through the earlier tap to the position d_l steps
 * before.
 *
 * Parameters:
 *   m     - the network, after predict
 *   level - level to go back through
 */
static void convolution_backward(Network *m, int level)
{
    int N = m->window, C = m->channels, d = 1 << level;
    const double *z = level_values(m, level);
    const double *a = m->a + (size_t)level * N * C;
    const double *E = m->p.earlier[level], *K = m->p.current[level];
    double *dE = m->g.earlier[level], *dK = m->g.current[level];

    /* First all pre-activation gradients, so that adding to d_z below
     * cannot change them. */
    for (int i = 0; i < N * C; i++)
        m->d_a[i] = a[i] > 0.0 ? m->d_z[i] : 0.0;

    for (int t = 0; t < N; t++) {
        for (int j = 0; j < C; j++) {
            double da = m->d_a[t * C + j];
            if (da == 0.0)
                continue;

            m->g.biases[level][j] += da;
            for (int k = 0; k < C; k++) {
                dK[j * C + k] += da * z[t * C + k];
                m->d_z[t * C + k] += K[j * C + k] * da;
            }
            if (t >= d)
                for (int k = 0; k < C; k++) {
                    dE[j * C + k] += da * z[(t - d) * C + k];
                    m->d_z[(t - d) * C + k] += E[j * C + k] * da;
                }
        }
    }
}

/*
 * Learn from one sample.
 *
 * Purpose: the backward pass, used by the shared training code. The
 * gradient enters at the last position only and spreads back through the
 * levels.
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
    int N = m->window, C = m->channels, H = m->horizon;
    double predictions[MAX_HORIZON], squared_error = 0.0;

    predict(m, window, predictions);
    const double *features = level_values(m, m->levels) + (N - 1) * C;
    double *d_features = m->d_z + (N - 1) * C;

    memset(m->d_z, 0, (size_t)N * C * sizeof(double));
    for (int h = 0; h < H; h++) {
        double error = predictions[h] - targets[h];
        double d_output = weight * 2.0 * error / H;

        squared_error += error * error;
        m->g.output_biases[h] += d_output;
        for (int c = 0; c < C; c++) {
            m->g.output_weights[h * C + c] += d_output * features[c];
            d_features[c] += m->p.output_weights[h * C + c] * d_output;
        }
    }

    for (int l = m->levels - 1; l >= 0; l--)
        convolution_backward(m, l);

    for (int t = 0; t < N; t++)
        for (int c = 0; c < C; c++) {
            m->g.input_weights[c] += m->d_z[t * C + c] * m->shape[t];
            m->g.input_biases[c] += m->d_z[t * C + c];
        }
    return squared_error / H;
}

/*
 * Write the weights of every layer for a history snapshot.
 *
 * Purpose: the viewer wants, per convolution layer, weights[i][j] from value
 * i a filter reads to filter j, the values channel by channel and, within a
 * channel, the earlier tap first; so for a level, row 2c holds E[., c] and
 * row 2c + 1 holds K[., c]. The input and output layers have one tap.
 *
 * Parameters:
 *   model - the Network
 *   file  - open history file, inside a snapshot line
 */
static void write_history(void *model, FILE *file)
{
    const Network *m = model;
    int C = m->channels;

    fputs(",\"convolutions\":[{\"weights\":", file);
    history_write_matrix(file, m->p.input_weights, 1, C, C);
    fputs(",\"biases\":", file);
    history_write_numbers(file, m->p.input_biases, C);
    for (int l = 0; l < m->levels; l++) {
        fputs("},{\"weights\":[", file);
        for (int c = 0; c < C; c++) {
            /* Column c of E and of K: what each filter takes from channel
             * c at the earlier tap and at the current one. */
            fputs(c ? ",[" : "[", file);
            for (int j = 0; j < C; j++) {
                fputs(j ? "," : "", file);
                history_write_number(file, m->p.earlier[l][j * C + c]);
            }
            fputs("],[", file);
            for (int j = 0; j < C; j++) {
                fputs(j ? "," : "", file);
                history_write_number(file, m->p.current[l][j * C + c]);
            }
            fputc(']', file);
        }
        fputs("],\"biases\":", file);
        history_write_numbers(file, m->p.biases[l], C);
    }
    fputs("},{\"weights\":", file);
    history_write_transpose(file, m->p.output_weights, m->horizon, C, C);
    fputs(",\"biases\":", file);
    history_write_numbers(file, m->p.output_biases, m->horizon);
    fputs("}]", file);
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
 * Write or read every weight entry of a parameter file.
 *
 * Purpose: keep the order and names of save_params and load_params in one
 * place, the same as in tcn_optimized.py.
 *
 * Parameters:
 *   m      - the network, with its weights allocated
 *   file   - file to write, or NULL to read
 *   reader - file to read, used when file is NULL
 */
static void weight_entries(Network *m, FILE *file, ParamsReader *reader)
{
    int C = m->channels, H = m->horizon;
    char name[32];

#define ENTRY(entry_name, values, count)                                  \
    do {                                                                  \
        if (file)                                                         \
            params_write_matrix(file, entry_name, values, 1, count, 0);   \
        else                                                              \
            params_read_matrix(reader, entry_name, values, 1, count, 0);  \
    } while (0)

    ENTRY("input_weights", m->p.input_weights, C);
    ENTRY("input_biases", m->p.input_biases, C);
    for (int l = 0; l < m->levels; l++) {
        snprintf(name, sizeof(name), "earlier%d", l);
        ENTRY(name, m->p.earlier[l], C * C);
        snprintf(name, sizeof(name), "current%d", l);
        ENTRY(name, m->p.current[l], C * C);
        snprintf(name, sizeof(name), "biases%d", l);
        ENTRY(name, m->p.biases[l], C);
    }
    ENTRY("output_weights", m->p.output_weights, H * C);
    ENTRY("output_biases", m->p.output_biases, H);
#undef ENTRY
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
static void save_params(Network *m, const Scaler *scaler, const char *run)
{
    double window = m->window, horizon = m->horizon, channels = m->channels;
    char path[RESULTS_PATH_SIZE];

    results_params_path(path, run);

    FILE *file = results_create(path);
    params_write_text(file, "network", NETWORK_NAME);
    params_write_matrix(file, "window", &window, 1, 1, 0);
    params_write_matrix(file, "horizon", &horizon, 1, 1, 0);
    params_write_matrix(file, "channels", &channels, 1, 1, 0);
    params_write_matrix(file, "mean", &scaler->mean, 1, 1, 0);
    params_write_matrix(file, "std", &scaler->std, 1, 1, 0);
    weight_entries(m, file, NULL);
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
    int window = (int)params_read_number(&reader, "window", 1, MAX_WINDOW);
    int H = (int)params_read_number(&reader, "horizon", 1, MAX_HORIZON);
    int C = (int)params_read_number(&reader, "channels", 1, MAX_CHANNELS);
    scaler->mean = params_read_number(&reader, "mean", -1e300, 1e300);
    scaler->std = params_read_number(&reader, "std", 1e-300, 1e300);

    network_init(m, window, H, C);
    weight_entries(m, NULL, &reader);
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

/* Settings of a training run, from the command line. */
typedef struct {
    const char *data_file;
    double train_ratio;
    int window, horizon, channels;
    int epochs, batch_size;
    double learning_rate;
    unsigned seed;
    int check_only;
    const char *predict_path;
    int forecast_steps;
    const char *history_path;
    int history_every;
} Settings;

/*
 * Open the history file and write its header, if --history was given.
 *
 * Purpose: describe the network for the viewer before the first snapshot:
 * convolutions along time, the input and output layers with one tap.
 *
 * Parameters:
 *   history - receives the history; stays disabled without --history
 *   s       - settings from the command line
 *   m       - the network to be trained
 */
static void open_history(History *history, const Settings *s,
                         const Network *m)
{
    HistoryConvolution layers[MAX_LEVELS + 2];
    int C = m->channels;

    if (!s->history_path)
        return;

    layers[0] = (HistoryConvolution){1, C, 1, 0};
    for (int l = 0; l < m->levels; l++)
        layers[l + 1] = (HistoryConvolution){C, C, 2, 1 << l};
    layers[m->levels + 1] = (HistoryConvolution){C, m->horizon, 1, 0};

    history_open(history, s->history_path,
                 s->history_every ? s->history_every : DEFAULT_HISTORY_EVERY);
    history_write_header(history, &(HistoryHeader){
        .network = NETWORK_NAME, .task = "series", .activation = "relu",
        .epochs = s->epochs, .convolutions = layers,
        .convolution_count = m->levels + 2});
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
    int split = timeseries_block_split(s->data_file, count, s->train_ratio,
                                       s->window, s->horizon, 1);

    printf("Data: %s | %d values | %d training, %d test\n",
           s->data_file, count, split, count - split);
    Scaler scaler = scaler_fit(series, split);
    scaler_apply(&scaler, series, count);

    srand(s->seed);
    Network m;
    network_init(&m, s->window, s->horizon, s->channels);
    BlockLearner learner = make_learner(&m);

    if (s->check_only) {
        /* With a zero output layer most gradients would be zero. */
        for (int i = 0; i < s->horizon * s->channels; i++)
            m.p.output_weights[i] = uniform(1.0);
        if (!block_gradient_check(&learner, series))
            status = EXIT_FAILURE;
        network_free(&m);
        free(series);
        return status;
    }

    printf("%d levels of %d channels, receptive field %d, %d parameters\n",
           m.levels, m.channels, 1 << m.levels, m.param_count);
    History history = {0};
    open_history(&history, s, &m);
    block_train(&learner, series, split, count, s->epochs, s->batch_size,
                s->learning_rate, &history);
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
            "          [--horizon H] [--channels N]\n"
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
                  DEFAULT_HORIZON, DEFAULT_CHANNELS, 30, 32, 0.001, 42, 0,
                  NULL, 0, NULL, 0};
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
                s.window = (int)cli_number(name, value, 1, MAX_WINDOW);
            else if (strcmp(name, "--horizon") == 0)
                s.horizon = (int)cli_number(name, value, 1, MAX_HORIZON);
            else if (strcmp(name, "--channels") == 0)
                s.channels = (int)cli_number(name, value, 1, MAX_CHANNELS);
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
