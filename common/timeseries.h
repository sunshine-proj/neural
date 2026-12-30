/*
 * Time-series loading and preparation shared by the C networks.
 *
 * File format: CSV with one observation per line in time order, the value in
 * the last column and an optional header line. Blank lines are ignored.
 */

#ifndef TIMESERIES_H
#define TIMESERIES_H

/* Data file used by default, relative to a network's own folder. */
#define TIMESERIES_DEFAULT_FILE "../data/timeseries.csv"

/* Largest number of observations accepted from one file. */
#define TIMESERIES_MAX_VALUES 10000000

/* Largest number of values the --forecast option may ask for. */
#define TIMESERIES_MAX_FORECAST 100000

/* Largest number of steps ahead a classifier may be asked about. */
#define TIMESERIES_MAX_AHEAD 1000

/* Predicts the normalized value that follows `window` normalized values,
 * where the window length is fixed by the model. */
typedef double (*NextValueFunction)(void *model, const double *window);

/* Predicts the `block` normalized values that follow `window` normalized
 * values, all at once, and writes them to `block_values`; the window length
 * and the block length are fixed by the model. */
typedef void (*BlockFunction)(void *model, const double *window,
                              double *block_values);

/* Offset and scale that map a series to zero mean and unit variance. */
typedef struct {
    double mean;
    double std;
} Scaler;

/* Step-to-step changes of a series, prepared for sliding-window classifiers. */
typedef struct {
    double *changes;   /* value[i + 1] - value[i], divided by `scale` */
    double *targets;   /* change over the `ahead` steps after the window of
                        * sample s, divided by `scale` */
    double scale;      /* root mean square of the training changes */
    int window;        /* number of changes in one input */
    int ahead;         /* steps from the window's end to the target */
    int sample_count;  /* sample s: input changes[s .. s + window - 1] */
    int train_count;   /* the first train_count samples are for training */
    int labelled;      /* samples below this number have a known target */
} ChangeSet;

double *timeseries_load(const char *path, int *count);
int timeseries_split(int count, double train_ratio);
Scaler scaler_fit(const double *values, int count);
void scaler_apply(const Scaler *scaler, double *values, int count);
double scaler_restore(const Scaler *scaler, double value);
void change_set_load(ChangeSet *set, const char *path, int window, int ahead,
                     double train_ratio);
void change_set_load_new(ChangeSet *set, const char *path, int window,
                         int ahead, double scale);
double *timeseries_load_new(const char *path, int window,
                            const Scaler *scaler, int *count);
void timeseries_save_predictions(const char *path, const double *series,
                                 int count, int first,
                                 const double *predictions,
                                 int prediction_count, const Scaler *scaler);
void timeseries_save_forecast(const char *path, NextValueFunction predict_next,
                              void *model, const double *series, int count,
                              int window, int steps, const Scaler *scaler);
int timeseries_block_split(const char *path, int count, double train_ratio,
                           int window, int block, int minimum_train_samples);
void timeseries_save_block_forecast(const char *path,
                                    BlockFunction predict_block, void *model,
                                    const double *series, int count,
                                    int window, int block, int steps,
                                    const Scaler *scaler);
void timeseries_print_forecast_errors(BlockFunction predict_block,
                                      void *model, const double *series,
                                      int count, int split, int window,
                                      int block);
void change_set_free(ChangeSet *set);

#endif
