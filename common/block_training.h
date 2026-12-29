/*
 * Training and gradient checking for the C networks that predict a block of
 * values at once (mlp_optimized, tcn_optimized, transformer).
 *
 * A network describes itself with a BlockLearner: its trainable parameters
 * in one array, their gradients in a second one, and two functions, one that
 * predicts and one that learns from one sample. Training is then the same
 * for every network: shuffled mini-batches, gradient clipping and Adam.
 * block_training.py does the same for the Python networks.
 */

#ifndef BLOCK_TRAINING_H
#define BLOCK_TRAINING_H

#include <stdio.h>

#include "history.h"
#include "timeseries.h"

/* Predicts the block after `window` like a BlockFunction, adds `weight`
 * times the gradient of the mean squared error over the block to the
 * gradients, and returns that error. */
typedef double (*LearnFunction)(void *model, const double *window,
                                const double *targets, double weight);

/* Writes the network's own fields of a history snapshot, each starting with
 * a comma: "weights" and "biases", or "convolutions". */
typedef void (*HistoryFunction)(void *model, FILE *file);

typedef struct {
    void *model;           /* passed on to predict and learn */
    int window;            /* N: values per input window */
    int block;             /* H: values predicted at once */
    int param_count;       /* number of trainable parameters */
    double *params;        /* the trainable parameters */
    double *grads;         /* their gradients, same layout */
    BlockFunction predict;
    LearnFunction learn;
    HistoryFunction write_history;   /* NULL if never recorded */
} BlockLearner;

double block_mean_error(BlockFunction predict, void *model, int window,
                        int block, const double *series, int start,
                        int stop);
void block_train(const BlockLearner *learner, const double *series,
                 int split, int count, int epochs, int batch_size,
                 double learning_rate, History *history);
int block_gradient_check(const BlockLearner *learner, const double *series);

#endif
