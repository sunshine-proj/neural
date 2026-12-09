/*
 * Training history files, shared by the C networks.
 *
 * A history records how a network changed while it learned, so the viewer in
 * ../viewer can replay it. The file is JSON Lines: one JSON object per line.
 *
 * The first line is the header, written by the network:
 *     {"format":"neural-history","version":1,"network":"mlp",...}
 * Every following line is a snapshot taken after some number of epochs:
 *     {"epoch":200,"loss":0.21,"accuracy":0.75,"weights":[...],...}
 *
 * The exact fields are described in ../AGENTS.md. A History that was never
 * opened (all zeros) is disabled, and every function accepts it and does
 * nothing, so networks need no special case for runs without --history.
 */

#ifndef HISTORY_H
#define HISTORY_H

#include <stdio.h>

#define HISTORY_FORMAT "neural-history"
#define HISTORY_VERSION 1

/* The truth-table rows a logic network learns, listed in the header. */
typedef struct {
    int count;               /* number of rows */
    int outputs;             /* targets per row */
    const double *inputs;    /* count x LOGIC_INPUTS */
    const double *targets;   /* count x outputs */
} HistoryRows;

typedef struct {
    FILE *file;        /* NULL while history is disabled */
    const char *path;  /* for error messages */
    int every;         /* snapshot interval in epochs */
} History;

void history_open(History *history, const char *path, int every);
int history_wanted(const History *history, int epoch, int epochs);
void history_write_header(const History *history, const char *network,
                          const char *task, const char *activation,
                          int epochs, const int *layers, int layer_count,
                          int recurrent, const HistoryRows *rows);
void history_begin_snapshot(const History *history, int epoch, double loss,
                            double accuracy);
void history_write_number(FILE *file, double value);
void history_write_numbers(FILE *file, const double *values, int count);
void history_write_matrix(FILE *file, const double *values, int rows,
                          int columns, int stride);
void history_write_row_values(FILE *file, const double *values, int count,
                              int outputs);
void history_write_transpose(FILE *file, const double *values, int rows,
                             int columns, int stride);
void history_close(History *history);

#endif
