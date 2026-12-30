/* Implementation of timeseries.h. */

#include "timeseries.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "results.h"

#define MAX_LINE 1024

/* Forecast lengths whose test error timeseries_print_forecast_errors
 * reports. */
static const int REPORTED_HORIZONS[] = {1, 10, 50};
#define HORIZON_COUNT \
    ((int)(sizeof(REPORTED_HORIZONS) / sizeof(REPORTED_HORIZONS[0])))

/*
 * Resize an array of doubles, exiting if memory runs out.
 *
 * Purpose: keep allocation error handling in one place.
 *
 * Parameters:
 *   old   - array to resize, or NULL to allocate a new one
 *   count - number of elements wanted
 *
 * Returns: the resized array, which the caller frees.
 */
static double *resize_doubles(double *old, int count)
{
    double *values = realloc(old, (size_t)count * sizeof(double));

    if (!values) {
        fprintf(stderr, "Out of memory\n");
        exit(EXIT_FAILURE);
    }
    return values;
}

/*
 * Parse the last comma-separated field of a line as a finite number.
 *
 * Purpose: accept both "value" and "time,value" files.
 *
 * Parameters:
 *   line  - one line of the file, with or without its line ending
 *   value - receives the number when parsing succeeds
 *
 * Returns: 1 on success, 0 if the field is not a finite number.
 */
static int parse_last_field(const char *line, double *value)
{
    const char *comma = strrchr(line, ',');
    const char *field = comma ? comma + 1 : line;
    char *end;

    *value = strtod(field, &end);
    return end != field && end[strspn(end, " \t\r\n")] == '\0'
           && isfinite(*value);
}

/*
 * Read a time series from a CSV file.
 *
 * Purpose: load the observations every network trains and tests on. The
 * program exits with a message naming the file and line on any error.
 *
 * Parameters:
 *   path  - file to read; see timeseries.h for the format
 *   count - receives the number of values read
 *
 * Returns: the values in file order, which the caller frees.
 */
double *timeseries_load(const char *path, int *count)
{
    FILE *file = fopen(path, "r");
    if (!file) {
        perror(path);
        exit(EXIT_FAILURE);
    }

    char line[MAX_LINE];
    double *values = NULL;
    int used = 0, capacity = 0, line_number = 0;

    while (fgets(line, sizeof(line), file)) {
        double value;

        line_number++;
        if (!strchr(line, '\n') && !feof(file)) {
            fprintf(stderr, "%s:%d: line too long\n", path, line_number);
            exit(EXIT_FAILURE);
        }
        if (line[strspn(line, " \t\r\n")] == '\0')
            continue;

        if (!parse_last_field(line, &value)) {
            if (line_number == 1)
                continue;                /* header */
            fprintf(stderr, "%s:%d: not a number\n", path, line_number);
            exit(EXIT_FAILURE);
        }

        if (used == TIMESERIES_MAX_VALUES) {
            fprintf(stderr, "%s: more than %d values\n",
                    path, TIMESERIES_MAX_VALUES);
            exit(EXIT_FAILURE);
        }
        if (used == capacity) {
            capacity = capacity ? 2 * capacity : 1024;
            values = resize_doubles(values, capacity);
        }
        values[used++] = value;
    }

    if (ferror(file)) {
        fprintf(stderr, "%s: read error\n", path);
        exit(EXIT_FAILURE);
    }
    fclose(file);

    *count = used;
    return values;
}

/*
 * Find where the test part of a series begins.
 *
 * Purpose: split a series chronologically into training and test parts.
 *
 * Parameters:
 *   count       - number of values in the series
 *   train_ratio - fraction used for training, between 0 and 1
 *
 * Returns: the index of the first test value.
 */
int timeseries_split(int count, double train_ratio)
{
    /* The small offset stops 0.9 * 10000 rounding down to 8999. */
    return (int)(count * train_ratio + 1e-9);
}

/*
 * Measure the mean and standard deviation of a series.
 *
 * Purpose: normalize data so that files with any unit or range can be
 * learned. Fit on the training part only, so no test information leaks in.
 *
 * Parameters:
 *   values - series to measure
 *   count  - number of values, at least 1
 *
 * Returns: the scaler. A constant series gets std = 1 to avoid dividing by 0.
 */
Scaler scaler_fit(const double *values, int count)
{
    double sum = 0.0, squares = 0.0;
    Scaler scaler;

    for (int i = 0; i < count; i++)
        sum += values[i];
    scaler.mean = sum / count;

    for (int i = 0; i < count; i++)
        squares += (values[i] - scaler.mean) * (values[i] - scaler.mean);
    scaler.std = sqrt(squares / count);

    if (scaler.std == 0.0)
        scaler.std = 1.0;
    return scaler;
}

/*
 * Normalize a series in place.
 *
 * Purpose: convert raw values to the scale the network is trained on.
 *
 * Parameters:
 *   scaler - mean and std from scaler_fit
 *   values - series to overwrite with normalized values
 *   count  - number of values
 */
void scaler_apply(const Scaler *scaler, double *values, int count)
{
    for (int i = 0; i < count; i++)
        values[i] = (values[i] - scaler->mean) / scaler->std;
}

/*
 * Convert one normalized value back to the original scale.
 *
 * Purpose: report targets and predictions in the units of the data file.
 *
 * Parameters:
 *   scaler - mean and std that were used to normalize
 *   value  - normalized value
 *
 * Returns: the value in original units.
 */
double scaler_restore(const Scaler *scaler, double value)
{
    return value * scaler->std + scaler->mean;
}

/*
 * Load new data for a trained next-value predictor.
 *
 * Purpose: prepare the file of the --predict option with the normalization
 * learned in training. Exits if the file is shorter than one input window.
 *
 * Parameters:
 *   path   - CSV file to read
 *   window - values in one input of the model
 *   scaler - mean and std taken from the trained model
 *   count  - receives the number of values
 *
 * Returns: the normalized series, which the caller frees.
 */
double *timeseries_load_new(const char *path, int window,
                            const Scaler *scaler, int *count)
{
    double *series = timeseries_load(path, count);

    if (*count < window) {
        fprintf(stderr, "%s: %d values is too few for window %d\n",
                path, *count, window);
        exit(EXIT_FAILURE);
    }
    scaler_apply(scaler, series, *count);
    return series;
}

/*
 * Save next-value predictions as CSV, in the units of the data.
 *
 * Purpose: used for the test part and for --predict data. Each row holds a
 * value, the real value that followed it and the predicted one; its index is
 * the position of the first of them. Predictions that reach past the end of
 * the series are forecasts, with no real value; when there is one, the error
 * and the forecast are also printed.
 *
 * Parameters:
 *   path             - CSV file to write
 *   series           - normalized series
 *   count            - length of the series
 *   first            - position of the first predicted value, at least 1
 *   predictions      - normalized predictions of positions first, first + 1...
 *   prediction_count - number of predictions
 *   scaler           - restores the original scale
 */
void timeseries_save_predictions(const char *path, const double *series,
                                 int count, int first,
                                 const double *predictions,
                                 int prediction_count, const Scaler *scaler)
{
    FILE *file = results_create(path);
    double squared_error = 0.0;
    int known = 0;

    fprintf(file, "index,value,real_next_value,predicted_next_value\n");
    for (int i = 0; i < prediction_count; i++) {
        int index = first + i;
        double predicted = scaler_restore(scaler, predictions[i]);

        /* The row describes the value just before the predicted one. */
        fprintf(file, "%d,%.8f,", index - 1,
                scaler_restore(scaler, series[index - 1]));
        if (index < count) {
            double actual = scaler_restore(scaler, series[index]);

            fprintf(file, "%.8f", actual);
            squared_error += (predicted - actual) * (predicted - actual);
            known++;
        }
        fprintf(file, ",%.8f\n", predicted);
    }
    results_close(file, path);

    if (known < prediction_count) {
        if (known > 0)
            printf("MSE on %d values (original scale): %.6f\n",
                   known, squared_error / known);
        printf("Next value after the data: %.6f\n",
               scaler_restore(scaler, predictions[prediction_count - 1]));
    }
}

/*
 * Forecast values after the end of a series and save them as CSV.
 *
 * Purpose: the --forecast option. Each forecast value joins the input window
 * of the next step, so later values rest on earlier forecasts and errors can
 * grow with every step. The file has the columns index,forecast, where index
 * continues the positions of the series, and the values are in the units of
 * the data. The last forecast is also printed.
 *
 * Parameters:
 *   path         - CSV file to write
 *   predict_next - predicts the value after a window, see NextValueFunction
 *   model        - trained model, passed on to predict_next
 *   series       - normalized series, at least `window` values
 *   count        - length of the series
 *   window       - values in one input of the model
 *   steps        - number of values to forecast, at least 1
 *   scaler       - restores the original scale
 */
/*
 * Write forecast values as CSV and print the last one.
 *
 * Purpose: the file format of every --forecast option: the columns
 * index,forecast, where index continues the positions of the series, and the
 * values in the units of the data.
 *
 * Parameters:
 *   path      - CSV file to write
 *   forecasts - normalized forecast values
 *   count     - length of the series they continue
 *   steps     - number of forecast values, at least 1
 *   scaler    - restores the original scale
 */
static void write_forecast(const char *path, const double *forecasts,
                           int count, int steps, const Scaler *scaler)
{
    FILE *file = results_create(path);

    fprintf(file, "index,forecast\n");
    for (int i = 0; i < steps; i++)
        fprintf(file, "%d,%.8f\n", count + i,
                scaler_restore(scaler, forecasts[i]));
    results_close(file, path);

    printf("Forecast of %d values after the data, the last: %.6f\n", steps,
           scaler_restore(scaler, forecasts[steps - 1]));
}

void timeseries_save_forecast(const char *path, NextValueFunction predict_next,
                              void *model, const double *series, int count,
                              int window, int steps, const Scaler *scaler)
{
    /* The last window of the series, followed by the forecasts. */
    double *values = resize_doubles(NULL, window + steps);

    memcpy(values, series + count - window, (size_t)window * sizeof(double));
    for (int i = 0; i < steps; i++)
        values[window + i] = predict_next(model, values + i);

    write_forecast(path, values + window, count, steps, scaler);
    free(values);
}

/*
 * Split a series for a model that predicts several values at once.
 *
 * Purpose: shared check of the networks that predict `block` values from
 * `window` values. The program exits with a message if the training or the
 * test part is too short.
 *
 * Parameters:
 *   path                  - data file, named in the error message
 *   count                 - number of values in the series
 *   train_ratio           - fraction used for training, between 0 and 1
 *   window                - values per input window
 *   block                 - values predicted at once
 *   minimum_train_samples - training samples the model needs at least
 *
 * Returns: the index of the first test value.
 */
int timeseries_block_split(const char *path, int count, double train_ratio,
                           int window, int block, int minimum_train_samples)
{
    int split = timeseries_split(count, train_ratio);
    int train_samples = split - window - block + 1;
    int test_samples = count - split - block + 1;

    if (train_samples < minimum_train_samples || test_samples < 1) {
        fprintf(stderr, "%s: %d values is too few for window %d, horizon %d "
                "and train ratio %g\n", path, count, window, block,
                train_ratio);
        exit(EXIT_FAILURE);
    }
    return split;
}

/*
 * Continue a window by forecasting whole blocks.
 *
 * Purpose: shared by --forecast and the forecast errors of models that
 * predict several values at once. Each block is predicted from the `window`
 * values before it, so later blocks rest on earlier forecasts.
 *
 * Parameters:
 *   predict_block - predicts the block after a window, see BlockFunction
 *   model         - passed on to predict_block
 *   values        - the window, then room for steps + block - 1 values
 *   window        - values in one input of the model
 *   block         - values predicted at once
 *   steps         - number of values wanted after the window
 */
static void forecast_blocks(BlockFunction predict_block, void *model,
                            double *values, int window, int block, int steps)
{
    for (int i = 0; i < steps; i += block)
        predict_block(model, values + i, values + window + i);
}

/*
 * Forecast values after the end of a series, a block at a time, and save
 * them as CSV.
 *
 * Purpose: the --forecast option of models that predict several values at
 * once. A block is fed back as input only after all its values are
 * predicted, so errors build up less often than with one value at a time.
 * The file and the printed line are as for timeseries_save_forecast.
 *
 * Parameters:
 *   path          - CSV file to write
 *   predict_block - predicts the block after a window, see BlockFunction
 *   model         - trained model, passed on to predict_block
 *   series        - normalized series, at least `window` values
 *   count         - length of the series
 *   window        - values in one input of the model
 *   block         - values the model predicts at once
 *   steps         - number of values to forecast, at least 1
 *   scaler        - restores the original scale
 */
void timeseries_save_block_forecast(const char *path,
                                    BlockFunction predict_block, void *model,
                                    const double *series, int count,
                                    int window, int block, int steps,
                                    const Scaler *scaler)
{
    /* The last block may reach past `steps`; those values are dropped. */
    double *values = resize_doubles(NULL, window + steps + block);

    memcpy(values, series + count - window, (size_t)window * sizeof(double));
    forecast_blocks(predict_block, model, values, window, block, steps);
    write_forecast(path, values + window, count, steps, scaler);
    free(values);
}

/*
 * Mean squared error of forecasts a fixed number of steps ahead.
 *
 * Purpose: show how far a forecast stays useful. From every start position
 * the model forecasts `horizon` values as --forecast does, and the last one
 * is compared with the real value.
 *
 * Parameters:
 *   predict_block - predicts the block after a window, see BlockFunction
 *   model         - passed on to predict_block
 *   series        - normalized series
 *   window        - values in one input of the model
 *   block         - values the model predicts at once
 *   start         - first start position, at least window
 *   stop          - one past the last index a forecast may reach
 *   horizon       - steps ahead, at least 1 and at most stop - start
 *
 * Returns: the mean squared error of the value `horizon` steps ahead.
 */
static double forecast_error(BlockFunction predict_block, void *model,
                             const double *series, int window, int block,
                             int start, int stop, int horizon)
{
    int origins = stop - start - horizon + 1;
    double *values = resize_doubles(NULL, window + horizon + block);
    double total = 0.0;

    for (int origin = start; origin < start + origins; origin++) {
        memcpy(values, series + origin - window,
               (size_t)window * sizeof(double));
        forecast_blocks(predict_block, model, values, window, block, horizon);

        double error = values[window + horizon - 1]
                       - series[origin + horizon - 1];
        total += error * error;
    }
    free(values);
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
 * Print the test error of forecasts 1, 10 and 50 steps ahead next to the
 * baseline.
 *
 * Purpose: let the learner see how far a model's forecast stays useful on
 * data it has not seen. Horizons longer than the test part are skipped.
 *
 * Parameters:
 *   predict_block - predicts the block after a window, see BlockFunction
 *   model         - trained model, passed on to predict_block
 *   series        - normalized series
 *   count         - length of the series
 *   split         - index of the first test value, at least window
 *   window        - values in one input of the model
 *   block         - values the model predicts at once
 */
void timeseries_print_forecast_errors(BlockFunction predict_block,
                                      void *model, const double *series,
                                      int count, int split, int window,
                                      int block)
{
    printf("Forecast MSE from every test position (normalized):\n");
    for (int h = 0; h < HORIZON_COUNT; h++) {
        int horizon = REPORTED_HORIZONS[h];
        if (horizon > count - split)
            break;

        printf("  %3d-step forecast: model %.3e | repeat last value %.3e\n",
               horizon,
               forecast_error(predict_block, model, series, window, block,
                              split, count, horizon),
               repeat_last_error(series, split, count, horizon));
    }
}

/*
 * Fill in the changes and targets of a change set.
 *
 * Purpose: shared by change_set_load and change_set_load_new.
 *
 * Parameters:
 *   set    - with window, ahead, scale and labelled set; receives the arrays
 *   values - the series
 *   count  - its length
 */
static void change_set_fill(ChangeSet *set, const double *values, int count)
{
    set->changes = resize_doubles(NULL, count - 1);
    for (int i = 0; i < count - 1; i++)
        set->changes[i] = (values[i + 1] - values[i]) / set->scale;

    set->targets = NULL;
    if (set->labelled > 0)
        set->targets = resize_doubles(NULL, set->labelled);
    for (int s = 0; s < set->labelled; s++) {
        const double *last = values + s + set->window;

        set->targets[s] = (last[set->ahead] - last[0]) / set->scale;
    }
}

/*
 * Load a series and turn it into classification samples.
 *
 * Purpose: feedforward networks have no memory, so they are shown a sliding
 * window of recent changes and asked how the series goes on: by the change
 * over the next step, or over several steps. Changes are divided
 * by their training RMS but not shifted, so their sign keeps its meaning.
 * Exits if the file cannot provide both training and test samples.
 *
 * Parameters:
 *   set         - receives the samples; release with change_set_free
 *   path        - CSV file to read
 *   window      - number of past changes in one input, at least 1
 *   ahead       - number of steps the target change spans, at least 1
 *   train_ratio - fraction of the series used for training
 */
void change_set_load(ChangeSet *set, const char *path, int window, int ahead,
                     double train_ratio)
{
    int count;
    double *values = timeseries_load(path, &count);
    int split = timeseries_split(count, train_ratio);

    /* A sample's target change ends at index s + window + ahead. */
    set->window = window;
    set->ahead = ahead;
    set->sample_count = count - window - ahead;
    set->train_count = split - window - ahead;
    set->labelled = set->sample_count;

    if (set->train_count < 1 || set->sample_count <= set->train_count) {
        fprintf(stderr,
                "%s: %d values is too few for window %d, %d steps ahead and "
                "train ratio %g\n", path, count, window, ahead, train_ratio);
        exit(EXIT_FAILURE);
    }

    double squares = 0.0;
    for (int i = 0; i < split - 1; i++) {
        double change = values[i + 1] - values[i];

        squares += change * change;
    }
    set->scale = sqrt(squares / (split - 1));
    if (set->scale == 0.0)
        set->scale = 1.0;

    change_set_fill(set, values, count);
    free(values);
}

/*
 * Load new data for a trained classifier.
 *
 * Purpose: prepare the file of the --predict option exactly like the training
 * data, using the scale learned then. Every window is a sample, including the
 * last ones, whose targets are not known yet.
 *
 * Parameters:
 *   set    - receives the samples; release with change_set_free
 *   path   - CSV file to read
 *   window - number of past changes in one input, at least 1
 *   ahead  - number of steps the target change spans, at least 1
 *   scale  - divisor of the changes, taken from the trained model
 */
void change_set_load_new(ChangeSet *set, const char *path, int window,
                         int ahead, double scale)
{
    int count;
    double *values = timeseries_load(path, &count);

    if (count <= window) {
        fprintf(stderr, "%s: %d values is too few for window %d\n",
                path, count, window);
        exit(EXIT_FAILURE);
    }
    set->window = window;
    set->ahead = ahead;
    set->scale = scale;
    set->sample_count = count - window;
    set->train_count = 0;
    set->labelled = set->sample_count > ahead ? set->sample_count - ahead : 0;

    change_set_fill(set, values, count);
    free(values);
}

/*
 * Release the memory of a change set.
 *
 * Purpose: pair with change_set_load.
 *
 * Parameters:
 *   set - set to release
 */
void change_set_free(ChangeSet *set)
{
    free(set->changes);
    set->changes = NULL;
    free(set->targets);
    set->targets = NULL;
}
