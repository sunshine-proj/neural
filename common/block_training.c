/* Implementation of block_training.h. */

#include "block_training.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "optimizer.h"

/* Largest overall gradient norm, against a rare huge gradient. */
#define CLIP_NORM 1.0
/* Progress is printed after the first epoch, every PRINT_EVERY epochs and
 * after the last. */
#define PRINT_EVERY 5

#define GRAD_CHECK_SAMPLES 4
#define GRAD_CHECK_EPSILON 1e-5
#define GRAD_CHECK_TOLERANCE 1e-5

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
 * Mean squared error of block predictions over a range of the series.
 *
 * Purpose: training and test error, and the loss of the gradient check.
 * Every window whose whole block lies in [start, stop) is predicted.
 *
 * Parameters:
 *   predict - predicts the block after a window, see BlockFunction
 *   model   - passed on to predict
 *   window  - values per input window
 *   block   - values predicted at once
 *   series  - normalized series
 *   start   - first predicted position, at least window
 *   stop    - one past the last index a prediction may reach; at least
 *             start + block
 *
 * Returns: the mean squared error over all predicted values.
 */
double block_mean_error(BlockFunction predict, void *model, int window,
                        int block, const double *series, int start,
                        int stop)
{
    int samples = stop - start - block + 1;
    double *predictions = xcalloc(block, sizeof(double));
    double total = 0.0;

    for (int t = start; t < start + samples; t++) {
        predict(model, series + t - window, predictions);
        for (int h = 0; h < block; h++) {
            double error = predictions[h] - series[t + h];
            total += error * error;
        }
    }
    free(predictions);
    return total / ((double)samples * block);
}

/*
 * Shuffle an array in place (Fisher-Yates).
 *
 * Purpose: visit the training samples in a new order every epoch.
 *
 * Parameters:
 *   values - array to shuffle
 *   count  - number of elements
 */
static void shuffle(int *values, int count)
{
    for (int i = count - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        int tmp = values[i];
        values[i] = values[j];
        values[j] = tmp;
    }
}

/*
 * Write a snapshot of the network to the history file, if one is due.
 *
 * Purpose: let the viewer replay training. The loss is the mean squared
 * error over all training samples with the weights being saved, and the
 * validation loss the same over the test samples; the network adds its
 * weights.
 *
 * Parameters:
 *   history - history to write to, possibly disabled
 *   learner - the network
 *   epoch   - number of epochs trained so far
 *   epochs  - number of epochs the run will train
 *   series  - normalized series
 *   split   - index of the first test value
 *   count   - length of the series
 */
static void record_history(const History *history,
                           const BlockLearner *learner, int epoch, int epochs,
                           const double *series, int split, int count)
{
    int N = learner->window, H = learner->block;

    if (!history_wanted(history, epoch, epochs))
        return;

    history_begin_fields(history, epoch,
                         block_mean_error(learner->predict, learner->model,
                                          N, H, series, N, split), NAN);
    fputs(",\"validation_loss\":", history->file);
    history_write_number(history->file,
                         block_mean_error(learner->predict, learner->model,
                                          N, H, series, split, count));
    learner->write_history(learner->model, history->file);
    fputs("}\n", history->file);
}

/*
 * Train with shuffled mini-batches, Adam and gradient clipping.
 *
 * Purpose: shared training loop. The printed training error is the average
 * over the epoch while the weights changed; the test error is measured with
 * the weights at the end of the epoch. Snapshots go to the history, which
 * the network has opened and given its header, and which is closed at the
 * end.
 *
 * Parameters:
 *   learner       - the network to train
 *   series        - normalized series
 *   split         - index of the first test value; training blocks end
 *                   before it
 *   count         - length of the series
 *   epochs        - passes over the training samples
 *   batch_size    - samples per update
 *   learning_rate - Adam step size
 *   history       - where to record training, possibly disabled
 */
void block_train(const BlockLearner *learner, const double *series,
                 int split, int count, int epochs, int batch_size,
                 double learning_rate, History *history)
{
    int N = learner->window, H = learner->block;
    int train_count = split - N - H + 1;
    int *order = xcalloc(train_count, sizeof(int));
    Adam adam;

    adam_init(&adam, learner->param_count);
    for (int i = 0; i < train_count; i++)
        order[i] = N + i;               /* first predicted position */
    record_history(history, learner, 0, epochs, series, split, count);

    for (int epoch = 1; epoch <= epochs; epoch++) {
        double total_loss = 0.0;
        shuffle(order, train_count);

        for (int first = 0; first < train_count; first += batch_size) {
            int n = train_count - first < batch_size ? train_count - first
                                                     : batch_size;

            memset(learner->grads, 0,
                   learner->param_count * sizeof(double));
            for (int s = first; s < first + n; s++) {
                int t = order[s];
                total_loss += learner->learn(learner->model, series + t - N,
                                             series + t, 1.0 / n);
            }
            clip_gradients(learner->grads, learner->param_count, CLIP_NORM);
            adam_update(&adam, learner->params, learner->grads,
                        learning_rate);
        }

        if (epoch == 1 || epoch % PRINT_EVERY == 0 || epoch == epochs)
            printf("Epoch %3d/%d | train MSE: %.6f | test MSE: %.6f\n",
                   epoch, epochs, total_loss / train_count,
                   block_mean_error(learner->predict, learner->model, N, H,
                                    series, split, count));
        record_history(history, learner, epoch, epochs, series, split, count);
    }
    history_close(history);
    adam_free(&adam);
    free(order);
}

/*
 * Compare the backward pass with numerical gradients.
 *
 * Purpose: verify a hand-written backward pass. Each trainable parameter is
 * moved by a small step in both directions, and the change of the loss on
 * the first GRAD_CHECK_SAMPLES samples is compared with the gradient the
 * network computed.
 *
 * Parameters:
 *   learner - the network, with weights that make every gradient non-zero
 *   series  - normalized series with at least
 *             window + GRAD_CHECK_SAMPLES + block - 1 values
 *
 * Returns: 1 if the largest relative error is below GRAD_CHECK_TOLERANCE,
 * else 0.
 */
int block_gradient_check(const BlockLearner *learner, const double *series)
{
    int N = learner->window, H = learner->block;
    int stop = N + GRAD_CHECK_SAMPLES + H - 1;
    double worst = 0.0;

    memset(learner->grads, 0, learner->param_count * sizeof(double));
    for (int t = N; t < N + GRAD_CHECK_SAMPLES; t++)
        learner->learn(learner->model, series + t - N, series + t,
                       1.0 / GRAD_CHECK_SAMPLES);

    for (int p = 0; p < learner->param_count; p++) {
        double saved = learner->params[p];

        learner->params[p] = saved + GRAD_CHECK_EPSILON;
        double plus = block_mean_error(learner->predict, learner->model, N,
                                       H, series, N, stop);
        learner->params[p] = saved - GRAD_CHECK_EPSILON;
        double minus = block_mean_error(learner->predict, learner->model, N,
                                        H, series, N, stop);
        learner->params[p] = saved;

        double numeric = (plus - minus) / (2.0 * GRAD_CHECK_EPSILON);
        double analytic = learner->grads[p];
        double scale = fabs(numeric) + fabs(analytic);
        double diff = fabs(numeric - analytic) / (scale > 1e-4 ? scale : 1e-4);
        if (diff > worst)
            worst = diff;
    }

    int passed = worst < GRAD_CHECK_TOLERANCE;
    printf("Gradient check over %d parameters: max relative error %.3e "
           "(%s)\n", learner->param_count, worst, passed ? "PASS" : "FAIL");
    return passed;
}
