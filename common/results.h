/*
 * Result and parameter files, shared by the C networks.
 *
 * Programs write into RESULTS_DIR, relative to a network's own folder, or
 * into the folder named by the environment variable NEURAL_RESULTS_DIR:
 *     <run>_params.txt                    learned parameters
 *     <run>_predictions.csv               results on the training run's data
 *     <run>_on_<data>_predictions.csv     results on a --predict data set
 *     <run>_forecast.csv, <run>_on_<data>_forecast.csv
 *                                         --forecast values after the data
 * where <run> is <network>_<language>_<training data>.
 *
 * A parameter file is text with one entry per line, a name followed by its
 * values, in a fixed order:
 *     network mlp
 *     weights1 0.12 -0.5 ...
 */

#ifndef RESULTS_H
#define RESULTS_H

#include <stddef.h>
#include <stdio.h>

#define RESULTS_DIR "../results"
#define RESULTS_DIR_VARIABLE "NEURAL_RESULTS_DIR"
#define RESULTS_PATH_SIZE 1024

typedef struct {
    FILE *file;
    const char *path;
} ParamsReader;

const char *results_dir(void);
void results_run_name(char *run, const char *network, const char *data);
void results_loaded_run_name(char *run, const char *params_path);
void results_params_path(char *path, const char *run);
void results_predictions_path(char *path, const char *run,
                              const char *data);
void results_forecast_path(char *path, const char *run, const char *data);
FILE *results_create(const char *path);
void results_close(FILE *file, const char *path);

void params_write_text(FILE *file, const char *name, const char *value);
void params_write_matrix(FILE *file, const char *name, const double *values,
                         int rows, int columns, int stride);

void params_open(ParamsReader *reader, const char *path);
void params_fail(const ParamsReader *reader, const char *message,
                 const char *name);
void params_read_text(ParamsReader *reader, const char *name, char *value,
                      size_t size);
void params_expect(ParamsReader *reader, const char *name,
                   const char *expected);
double params_read_number(ParamsReader *reader, const char *name,
                          double min, double max);
double params_read_last_number(ParamsReader *reader, const char *name,
                               double min, double max, double missing);
void params_read_matrix(ParamsReader *reader, const char *name,
                        double *values, int rows, int columns, int stride);
void params_close(ParamsReader *reader);

#endif
