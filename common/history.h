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

/* One convolution layer, listed in the header: of an image network, or
 * along time of a network on a series. */
typedef struct {
    int channels;                /* channels the layer reads */
    int filters;                 /* filters it applies */
    int size;                    /* width and height of each image filter,
                                    or taps of a filter along time */
    int dilation;                /* along time only: steps between taps, or
                                    0 to leave the field out */
} HistoryConvolution;

/* What the first line of a history file says. Unused fields stay zero. */
typedef struct {
    const char *network;         /* such as "mlp" */
    const char *task;            /* "logic", "series" or "images" */
    const char *activation;      /* name of the hidden-layer activation */
    int epochs;                  /* epochs the run trains, at most */
    const int *layers;           /* neurons per layer, input first; none
                                    (layer_count 0) for a convolutional
                                    network */
    int layer_count;             /* entries in layers */
    const HistoryConvolution *convolutions;  /* convolutional network, or
                                                NULL */
    int convolution_count;       /* entries in convolutions */
    int recurrent;               /* hidden layer that feeds back, or 0 */
    const char *const *gates;    /* gate names of an LSTM or GRU, or NULL */
    int gate_count;              /* entries in gates */
    const HistoryRows *rows;     /* truth table, or NULL for a series */
} HistoryHeader;

typedef struct {
    FILE *file;        /* NULL while history is disabled */
    const char *path;  /* for error messages */
    int every;         /* snapshot interval in epochs */
} History;

void history_open(History *history, const char *path, int every);
int history_wanted(const History *history, int epoch, int epochs);
void history_write_header(const History *history,
                          const HistoryHeader *header);
void history_begin_fields(const History *history, int epoch, double loss,
                          double accuracy);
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
