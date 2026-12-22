/*
 * Linear autoregression in plain C
 * ================================
 *
 * The simplest network that can predict a time series: one linear neuron,
 * with no hidden layer and no activation, that predicts the next value from
 * the previous N values (--window, default 50):
 *
 *     x_t = w_1 x_{t-N} + w_2 x_{t-N+1} + ... + w_N x_{t-1} + b
 *
 * For data/timeseries.csv it beats the LSTM and GRU by far: that series is a
 * sum of a few sine waves, and every sine wave obeys the exact recurrence
 *     x_t = 2 cos(omega) x_{t-1} - x_{t-2},
 * so a sum of k of them is predicted exactly from its last 2k values. A
 * linear model can learn that recurrence exactly; a nonlinear network only
 * approximates it, and in a forecast its small errors grow with every step.
 *
 * Because the output is linear in the weights, the best weights are found in
 * one step, without epochs: they minimize the squared error over all
 * training windows (least squares). The program solves that problem with a
 * QR decomposition built one window at a time by Givens rotations, which is
 * numerically stable and needs memory only for (N + 1)^2 numbers. The
 * simpler normal equations would square the condition number, which for a
 * smooth series is too much for double precision.
 *
 * The series is read from a CSV file (default ../data/timeseries.csv, see
 * ../common/timeseries.h), split into a training and a test part
 * (--train-ratio, default 0.9) and normalized with the training mean and
 * standard deviation. The program prints the errors next to those of
 * repeating the last value, and the error of forecasts 1, 10 and 50 steps
 * ahead, each step predicted from the ones before, started from every test
 * position. It saves the parameters and test predictions in ../results (see
 * ../common/results.h); --predict runs the model on a new series, --load
 * uses saved parameters instead of training, and --forecast N continues the
 * series by N values. The parameter files are the same as those of
 * linear_ar_optimized.py, so each program can load the other's.
 *
 * Build (from this folder):
 *     gcc -std=c99 -O2 -Wall -Wextra linear_ar_optimized.c \
 *         ../common/timeseries.c ../common/results.c ../common/cli.c \
 *         -o linear_ar_optimized -lm
 *
 * Run:
 *     ./linear_ar_optimized
 *     ./linear_ar_optimized --window 10 --forecast 200
 *     ./linear_ar_optimized --data other.csv --train-ratio 0.8
 *     ./linear_ar_optimized --load \
 *         ../results/linear_ar_optimized_c_timeseries_params.txt \
 *         --predict ../data/timeseries.csv
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/cli.h"
#include "../common/results.h"
#include "../common/timeseries.h"

#define NETWORK_NAME "linear_ar_optimized"
#define DEFAULT_WINDOW 50
#define MAX_WINDOW 1000
#define DEFAULT_TRAIN_RATIO 0.9

/* A diagonal element of R this much smaller than the largest one means the
 * inputs are linearly dependent; that weight is set to 0 (as NumPy's lstsq
 * drops such directions). */
#define RANK_TOLERANCE 1e-12

/* Forecast lengths whose test error is reported. */
static const int REPORTED_HORIZONS[] = {1, 10, 50};
#define HORIZON_COUNT \
    ((int)(sizeof(REPORTED_HORIZONS) / sizeof(REPORTED_HORIZONS[0])))

typedef struct {
    int window;          /* N: past values per prediction */
    double *weights;     /* N weights, the oldest value first */
    double bias;
} Model;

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
 * Predict the value after one window.
 *
 * Purpose: the whole network, used for training errors, predictions and
 * forecasts.
 *
 * Parameters:
 *   model  - the Model
 *   window - model->window consecutive normalized values, oldest first
 *
 * Returns: the predicted next normalized value.
 */
static double predict(const Model *model, const double *window)
{
    double y = model->bias;

    for (int i = 0; i < model->window; i++)
        y += model->weights[i] * window[i];
    return y;
}

/*
 * Predict the value after one window, in the form the forecast code needs.
 *
 * Purpose: the step timeseries_save_forecast repeats for --forecast.
 *
 * Parameters:
 *   model  - the Model
 *   window - model->window normalized values
 *
 * Returns: the normalized next value.
 */
static double predict_next(void *model, const double *window)
{
    return predict(model, window);
}

/*
 * Rotate one equation into the triangular factor of a least-squares problem.
 *
 * Purpose: build the QR decomposition one training window at a time. R
 * holds n rows of n + 1 numbers: the upper triangle of R, then the rotated
 * targets. Each Givens rotation mixes row i of R with the new equation so
 * that element i of the equation becomes 0. Rotations keep lengths, so the
 * squared error of any weights stays the same, and at the end only the
 * triangle is left to solve.
 *
 * Parameters:
 *   R        - n x (n + 1) array, initially all zero
 *   n        - number of unknowns
 *   equation - n coefficients followed by the target; overwritten
 */
static void add_equation(double *R, int n, double *equation)
{
    for (int i = 0; i < n; i++) {
        double *row = R + i * (n + 1);

        if (equation[i] == 0.0)
            continue;

        double length = hypot(row[i], equation[i]);
        double c = row[i] / length, s = equation[i] / length;
        for (int k = i; k <= n; k++) {
            double top = row[k], bottom = equation[k];

            row[k] = c * top + s * bottom;
            equation[k] = -s * top + c * bottom;
        }
    }
}

/*
 * Solve the triangular system left by add_equation.
 *
 * Purpose: last step of least squares. Unknowns whose diagonal element is
 * negligible are set to 0, so a constant series or a window longer than the
 * data needs still gives a usable model.
 *
 * Parameters:
 *   R        - n x (n + 1) array from add_equation
 *   n        - number of unknowns
 *   solution - receives the n unknowns
 */
static void solve_triangle(const double *R, int n, double *solution)
{
    double largest = 0.0;

    for (int i = 0; i < n; i++)
        if (fabs(R[i * (n + 1) + i]) > largest)
            largest = fabs(R[i * (n + 1) + i]);

    for (int i = n - 1; i >= 0; i--) {
        const double *row = R + i * (n + 1);
        double sum = row[n];

        for (int k = i + 1; k < n; k++)
            sum -= row[k] * solution[k];
        solution[i] = fabs(row[i]) > RANK_TOLERANCE * largest
                      ? sum / row[i] : 0.0;
    }
}

/*
 * Find the weights and bias with the least squared error.
 *
 * Purpose: train the model on every window whose next value lies in the
 * training part of the series.
 *
 * Parameters:
 *   model  - receives the weights; model->window must be set and
 *            model->weights allocated
 *   series - normalized series
 *   split  - index of the first test value, more than 2 * window
 */
static void fit(Model *model, const double *series, int split)
{
    int N = model->window, n = N + 1;    /* unknowns: N weights and bias */
    double *R = xcalloc((size_t)n * (n + 1), sizeof(double));
    double *equation = xcalloc((size_t)n + 1, sizeof(double));
    double *solution = xcalloc(n, sizeof(double));

    for (int t = N; t < split; t++) {
        /* weights . window + bias * 1 = next value */
        memcpy(equation, series + t - N, N * sizeof(double));
        equation[N] = 1.0;
        equation[n] = series[t];
        add_equation(R, n, equation);
    }
    solve_triangle(R, n, solution);

    memcpy(model->weights, solution, N * sizeof(double));
    model->bias = solution[N];

    free(R);
    free(equation);
    free(solution);
}

/*
 * Mean squared error of next-value predictions over a range of the series.
 *
 * Purpose: training and test error of the model.
 *
 * Parameters:
 *   model  - trained model
 *   series - normalized series
 *   start  - first predicted index, at least model->window
 *   stop   - one past the last predicted index
 *
 * Returns: the mean squared error, in normalized units.
 */
static double next_value_error(const Model *model, const double *series,
                               int start, int stop)
{
    double total = 0.0;

    for (int t = start; t < stop; t++) {
        double error = predict(model, series + t - model->window) - series[t];
        total += error * error;
    }
    return total / (stop - start);
}

/*
 * Mean squared error of forecasts a fixed number of steps ahead.
 *
 * Purpose: show how far a forecast stays useful. From every start position
 * the model forecasts `horizon` values, each from the ones before, as
 * --forecast does, and the last one is compared with the real value.
 *
 * Parameters:
 *   model   - trained model
 *   series  - normalized series
 *   start   - first start position, at least model->window
 *   stop    - one past the last index a forecast may reach
 *   horizon - steps ahead, at least 1 and at most stop - start
 *   buffer  - scratch space for model->window + horizon values
 *
 * Returns: the mean squared error of the value `horizon` steps ahead.
 */
static double forecast_error(const Model *model, const double *series,
                             int start, int stop, int horizon,
                             double *buffer)
{
    int N = model->window, origins = stop - start - horizon + 1;
    double total = 0.0;

    for (int origin = start; origin < start + origins; origin++) {
        memcpy(buffer, series + origin - N, N * sizeof(double));
        for (int k = 0; k < horizon; k++)
            buffer[N + k] = predict(model, buffer + k);

        double error = buffer[N + horizon - 1] - series[origin + horizon - 1];
        total += error * error;
    }
    return total / origins;
}

/*
 * Mean squared error of always repeating the value seen `horizon` steps ago.
 *
 * Purpose: the baseline every forecast must beat to be worth anything.
 *
 * Parameters:
 *   series  - normalized series
 *   start   - first start position, at least 1
 *   stop    - one past the last index a forecast may reach
 *   horizon - steps ahead, at least 1 and at most stop - start
 *
 * Returns: the mean squared error, in normalized units.
 */
static double repeat_last_error(const double *series, int start, int stop,
                                int horizon)
{
    int origins = stop - start - horizon + 1;
    double total = 0.0;

    for (int origin = start; origin < start + origins; origin++) {
        double error = series[origin - 1] - series[origin + horizon - 1];
        total += error * error;
    }
    return total / origins;
}

/*
 * Print training, test and forecast errors next to the baseline.
 *
 * Purpose: let the learner judge the model on data it has not seen.
 *
 * Parameters:
 *   model  - trained model
 *   series - normalized series
 *   split  - index of the first test value
 *   count  - length of the series
 */
static void report_errors(const Model *model, const double *series, int split,
                          int count)
{
    printf("MSE (normalized): train %.3e | test %.3e | "
           "repeat last value on test %.3e\n",
           next_value_error(model, series, model->window, split),
           next_value_error(model, series, split, count),
           repeat_last_error(series, split, count, 1));

    printf("Forecast MSE from every test position (normalized):\n");
    for (int h = 0; h < HORIZON_COUNT; h++) {
        int horizon = REPORTED_HORIZONS[h];
        if (horizon > count - split)
            break;

        double *buffer = xcalloc((size_t)model->window + horizon,
                                 sizeof(double));
        printf("  %3d-step forecast: model %.3e | repeat last value %.3e\n",
               horizon,
               forecast_error(model, series, split, count, horizon, buffer),
               repeat_last_error(series, split, count, horizon));
        free(buffer);
    }
}

/*
 * Predict a range of positions and save the results.
 *
 * Purpose: used for the test part and for --predict data. Each value is
 * predicted from the window before it.
 *
 * Parameters:
 *   model  - trained model
 *   series - normalized series
 *   count  - length of the series
 *   first  - first position to predict, at least model->window
 *   stop   - one past the last position, at most count + 1
 *   scaler - restores the original scale
 *   path   - CSV file to write
 */
static void save_predictions(const Model *model, const double *series,
                             int count, int first, int stop,
                             const Scaler *scaler, const char *path)
{
    double *predictions = xcalloc(stop - first, sizeof(double));

    for (int t = first; t < stop; t++)
        predictions[t - first] = predict(model, series + t - model->window);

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
 *   model  - trained model
 *   series - normalized series, at least model->window values
 *   count  - length of the series
 *   steps  - number of values to forecast
 *   scaler - restores the original scale
 *   run    - name of the run
 *   data   - the --predict file, or NULL for the training data
 */
static void run_forecast(Model *model, const double *series, int count,
                         int steps, const Scaler *scaler, const char *run,
                         const char *data)
{
    char path[RESULTS_PATH_SIZE];

    results_forecast_path(path, run, data);
    timeseries_save_forecast(path, predict_next, model, series, count,
                             model->window, steps, scaler);
}

/*
 * Save the window, normalization, weights and bias.
 *
 * Purpose: let a later run use the model with --load.
 *
 * Parameters:
 *   model  - trained model
 *   scaler - normalization of the training data
 *   run    - name of the run
 */
static void save_params(const Model *model, const Scaler *scaler,
                        const char *run)
{
    double window = model->window;
    char path[RESULTS_PATH_SIZE];

    results_params_path(path, run);

    FILE *file = results_create(path);
    params_write_text(file, "network", NETWORK_NAME);
    params_write_matrix(file, "window", &window, 1, 1, 0);
    params_write_matrix(file, "mean", &scaler->mean, 1, 1, 0);
    params_write_matrix(file, "std", &scaler->std, 1, 1, 0);
    params_write_matrix(file, "weights", model->weights, 1, model->window,
                        0);
    params_write_matrix(file, "bias", &model->bias, 1, 1, 0);
    results_close(file, path);
}

/*
 * Load a model saved by save_params, in C or Python.
 *
 * Purpose: the --load option.
 *
 * Parameters:
 *   model  - receives the model; free model->weights when done
 *   scaler - receives the normalization
 *   path   - parameter file
 */
static void load_params(Model *model, Scaler *scaler, const char *path)
{
    ParamsReader reader;

    params_open(&reader, path);
    params_expect(&reader, "network", NETWORK_NAME);
    model->window = (int)params_read_number(&reader, "window", 1,
                                            MAX_WINDOW);
    scaler->mean = params_read_number(&reader, "mean", -1e300, 1e300);
    scaler->std = params_read_number(&reader, "std", 1e-300, 1e300);

    model->weights = xcalloc(model->window, sizeof(double));
    params_read_matrix(&reader, "weights", model->weights, 1, model->window,
                       0);
    model->bias = params_read_number(&reader, "bias", -1e300, 1e300);
    params_close(&reader);
}

/*
 * Run a trained model on a new series.
 *
 * Purpose: the --predict option.
 *
 * Parameters:
 *   model          - trained model
 *   scaler         - normalization of the training data
 *   data           - CSV time series
 *   run            - name of the run
 *   forecast_steps - values to forecast after the series, or 0 for none
 */
static void run_prediction(Model *model, const Scaler *scaler,
                           const char *data, const char *run,
                           int forecast_steps)
{
    int count;
    double *series = timeseries_load_new(data, model->window, scaler, &count);
    char path[RESULTS_PATH_SIZE];

    results_predictions_path(path, run, data);
    save_predictions(model, series, count, model->window, count + 1, scaler,
                     path);
    if (forecast_steps)
        run_forecast(model, series, count, forecast_steps, scaler, run, data);
    free(series);
}

/*
 * Load the data, fit the model, report and save the results.
 *
 * Purpose: the training run of the program.
 *
 * Parameters:
 *   data_file      - CSV time series to learn
 *   train_ratio    - fraction of the series used for training
 *   window         - past values per prediction
 *   predict_path   - --predict file, or NULL
 *   forecast_steps - values to forecast, or 0 for none
 *
 * Returns: EXIT_SUCCESS, or EXIT_FAILURE if the data is too short.
 */
static int train_and_report(const char *data_file, double train_ratio,
                            int window, const char *predict_path,
                            int forecast_steps)
{
    int count;
    double *series = timeseries_load(data_file, &count);
    int split = timeseries_split(count, train_ratio);

    /* More training equations than unknowns, and at least one test value. */
    if (split - window < window + 1 || split >= count) {
        fprintf(stderr, "%s: %d values is too few for window %d and train "
                "ratio %g\n", data_file, count, window, train_ratio);
        free(series);
        return EXIT_FAILURE;
    }
    printf("Data: %s | %d values | %d training, %d test\n",
           data_file, count, split, count - split);

    Scaler scaler = scaler_fit(series, split);
    scaler_apply(&scaler, series, count);

    Model model = {window, xcalloc(window, sizeof(double)), 0.0};
    fit(&model, series, split);
    printf("Window %d: %d parameters fitted by least squares on %d "
           "windows\n", window, window + 1, split - window);
    report_errors(&model, series, split, count);

    char run[RESULTS_PATH_SIZE], path[RESULTS_PATH_SIZE];
    results_run_name(run, NETWORK_NAME, data_file);
    printf("\n");
    save_params(&model, &scaler, run);
    results_predictions_path(path, run, NULL);
    save_predictions(&model, series, count, split, count, &scaler, path);
    if (forecast_steps)
        run_forecast(&model, series, count, forecast_steps, &scaler, run,
                     NULL);
    if (predict_path)
        run_prediction(&model, &scaler, predict_path, run, forecast_steps);

    free(model.weights);
    free(series);
    return EXIT_SUCCESS;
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
            "          [--predict FILE.csv] [--forecast N]\n"
            "       %s --load PARAMS --predict FILE.csv [--forecast N]\n",
            program, program);
}

/*
 * Parse options, then train or load the model.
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
    const char *data_file = TIMESERIES_DEFAULT_FILE;
    const char *load_path = NULL, *predict_path = NULL;
    double train_ratio = DEFAULT_TRAIN_RATIO;
    int window = DEFAULT_WINDOW, forecast_steps = 0, training_option = 0;

    for (int a = 1; a < argc; a++) {
        const char *name = argv[a];

        if (a + 1 >= argc) {
            usage(argv[0]);
            return EXIT_FAILURE;
        }
        const char *value = argv[++a];

        if (strcmp(name, "--load") == 0)
            load_path = value;
        else if (strcmp(name, "--predict") == 0)
            predict_path = value;
        else if (strcmp(name, "--forecast") == 0)
            forecast_steps = (int)cli_number(name, value, 1,
                                             TIMESERIES_MAX_FORECAST);
        else {
            training_option = 1;
            if (strcmp(name, "--data") == 0)
                data_file = value;
            else if (strcmp(name, "--train-ratio") == 0)
                train_ratio = cli_number(name, value, 0.01, 0.99);
            else if (strcmp(name, "--window") == 0)
                window = (int)cli_number(name, value, 1, MAX_WINDOW);
            else {
                usage(argv[0]);
                return EXIT_FAILURE;
            }
        }
    }

    if (!load_path)
        return train_and_report(data_file, train_ratio, window, predict_path,
                                forecast_steps);

    if (training_option || !predict_path) {
        fprintf(stderr, "Use --load together with --predict only\n");
        return EXIT_FAILURE;
    }

    Model model;
    Scaler scaler;
    char run[RESULTS_PATH_SIZE];

    load_params(&model, &scaler, load_path);
    results_loaded_run_name(run, load_path);
    run_prediction(&model, &scaler, predict_path, run, forecast_steps);
    free(model.weights);
    return EXIT_SUCCESS;
}
