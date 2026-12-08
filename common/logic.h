/*
 * Truth tables of two-input logic gates, shared by the C networks.
 *
 * File format: CSV with an optional header line and one row "x1,x2,target"
 * per line, every field 0 or 1. Blank lines are ignored.
 *
 * New data for a trained model (--predict) is more flexible: inputs may be
 * any number from 0 to 1, and the targets may be left out. A model with
 * several outputs takes one target column per output.
 */

#ifndef LOGIC_H
#define LOGIC_H

#define LOGIC_INPUTS 2
#define LOGIC_MAX_ROWS 64

typedef struct {
    int count;                                    /* number of rows */
    double inputs[LOGIC_MAX_ROWS][LOGIC_INPUTS];
    double targets[LOGIC_MAX_ROWS];
} LogicTable;

/* Any number of rows to run a trained model on. */
typedef struct {
    int count;        /* number of rows */
    int outputs;      /* outputs of the model */
    double *inputs;   /* count x LOGIC_INPUTS */
    double *targets;  /* count x outputs, or NULL if unknown */
} LogicSamples;

void logic_load(LogicTable *table, const char *path);
void logic_samples_load(LogicSamples *samples, const char *path, int outputs);
void logic_samples_free(LogicSamples *samples);
void logic_save_predictions(const char *path, const LogicSamples *samples,
                            const double *values, const int *classes);
void logic_print_accuracy(const LogicSamples *samples, const int *classes);

#endif
