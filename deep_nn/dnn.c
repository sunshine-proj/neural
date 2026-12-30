/*
 * Deep neural network in plain C
 * ==============================
 *
 * C counterpart of dnn.py: an N-4-6-4-M network with ReLU hidden layers and
 * sigmoid outputs, trained with mini-batch gradient descent on a binary
 * cross-entropy loss.
 *
 * Without --data, N = 2: output 1 learns XOR and output 2 learns AND (M = 2).
 * With --logic it learns the truth table in a file (M = 1, see
 * ../common/logic.h).
 *
 * With --data (M = 2) it classifies a time series: from the last N changes of
 * the series (N = --window) it predicts whether the next value will rise
 * (output 1), fall (output 2) or stay about the same (neither). "About the
 * same" is a change no larger than the smallest third of the training
 * changes. With --ahead K it does so for the value K steps ahead instead of
 * the next one. See ../common/timeseries.h for the file format.
 *
 * With --data and --forecast K the network predicts values instead of
 * classes: one linear output (M = 1), trained on a squared-error loss, gives
 * the size of the next change, which is added to the last value. It then
 * continues the series by K values, each predicted from the ones before.
 *
 * The learned parameters and predictions are saved in ../results (see
 * ../common/results.h). --predict runs the model on new data (a truth table
 * or a time series, matching what it learned), and --load uses saved
 * parameters instead of training. With --history FILE, training is also
 * recorded for the viewer in ../viewer (see ../common/history.h);
 * --history-every N sets the interval in epochs.
 *
 * Build (from this folder):
 *     gcc -std=c99 -O2 -Wall -Wextra dnn.c ../common/timeseries.c \
 *         ../common/logic.c ../common/results.c ../common/cli.c \
 *         ../common/history.c -o dnn -lm
 *
 * Run:
 *     ./dnn
 *     ./dnn --seed 7        (different initial weights)
 *     ./dnn --logic ../data/or.csv
 *     ./dnn --history ../results/dnn_history.jsonl
 *     ./dnn --data ../data/timeseries.csv --window 10 --epochs 30
 *     ./dnn --data ../data/timeseries.csv --ahead 10
 *     ./dnn --data ../data/timeseries.csv --forecast 50
 *     ./dnn --load ../results/dnn_c_timeseries_params.txt \
 *         --predict ../data/timeseries.csv
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/cli.h"
#include "../common/history.h"
#include "../common/logic.h"
#include "../common/results.h"
#include "../common/timeseries.h"

#define OUTPUTS 2         /* most outputs; XOR/AND and time series */
#define LAYERS 4          /* number of weight layers */
#define MAX_WINDOW 64     /* widest input layer */
#define MAX_WIDTH MAX_WINDOW

#define XOR_SAMPLES 4
#define LOGIC_EPOCHS 10000
#define LOGIC_BATCH_SIZE 4
#define LOGIC_LEARNING_RATE 0.01
#define DEFAULT_LOGIC_HISTORY_EVERY 100
#define DEFAULT_SERIES_HISTORY_EVERY 1

#define DEFAULT_WINDOW 10
#define DEFAULT_SERIES_EPOCHS 30
#define DEFAULT_TRAIN_RATIO 0.9
#define SERIES_BATCH_SIZE 32
#define SERIES_LEARNING_RATE 0.05

/* Classes of the time-series task; the first two are output indices. */
enum { RISE, FALL, FLAT, CLASSES };

static const char *const class_names[CLASSES] = {"rise", "fall", "flat"};

/* Kinds of task: logic gates, or the class or value that comes next in a
 * time series. */
typedef enum { TASK_LOGIC, TASK_CLASSES, TASK_VALUES, TASK_KINDS } TaskKind;

/* Names of the kinds in a parameter file. */
static const char *const task_names[TASK_KINDS] = {
    "logic", "series", "values"
};

/* What a network was trained to do, saved with its parameters. */
typedef struct {
    TaskKind kind;
    double scale;      /* time series: divisor of the changes */
    double threshold;  /* TASK_CLASSES: largest "flat" scaled change */
    int ahead;         /* TASK_CLASSES: steps ahead of the value to classify */
} Task;

/* Leaves values unchanged: the network scales changes itself, so the shared
 * functions receive values in the units of the data. */
static const Scaler unscaled = {0.0, 1.0};

typedef struct {
    int sizes[LAYERS + 1];      /* neurons per layer; sizes[0] = inputs */
    int linear_output;          /* 1: predicts values (linear outputs, squared
                                 * error), 0: probabilities (sigmoid outputs,
                                 * cross-entropy) */

    /* weights[l][j][i] connects neuron i of layer l to neuron j of l + 1. */
    double weights[LAYERS][MAX_WIDTH][MAX_WIDTH];
    double biases[LAYERS][MAX_WIDTH];
} Network;

/* A next-value predictor, as passed to timeseries_save_forecast. */
typedef struct {
    const Network *net;
    double scale;               /* divisor of the changes */
} ValueModel;

/* Values from one forward pass; a[0] is the input, a[LAYERS] the output. */
typedef struct {
    double a[LAYERS + 1][MAX_WIDTH];
    double z[LAYERS][MAX_WIDTH];
} Pass;

/*
 * Rectified linear unit.
 *
 * Purpose: activation of the hidden layers.
 *
 * Parameters:
 *   z - weighted sum entering the neuron
 *
 * Returns: z if positive, else 0.
 */
static double relu(double z)
{
    return z > 0.0 ? z : 0.0;
}

/*
 * Derivative of the rectified linear unit.
 *
 * Purpose: carry the error backwards through a hidden neuron.
 *
 * Parameters:
 *   z - weighted sum that entered the neuron
 *
 * Returns: 1 if z is positive, else 0.
 */
static double relu_derivative(double z)
{
    return z > 0.0 ? 1.0 : 0.0;
}

/*
 * Logistic sigmoid, clipped to avoid overflow.
 *
 * Purpose: activation of the output layer when it holds probabilities.
 *
 * Parameters:
 *   z - weighted sum entering the neuron
 *
 * Returns: a value between 0 and 1.
 */
static double sigmoid(double z)
{
    if (z < -500.0)
        z = -500.0;
    else if (z > 500.0)
        z = 500.0;
    return 1.0 / (1.0 + exp(-z));
}

/*
 * Draw a uniform random number.
 *
 * Purpose: source of randomness for randn.
 *
 * Returns: a value strictly between 0 and 1.
 */
static double uniform(void)
{
    return (rand() + 1.0) / (RAND_MAX + 2.0);
}

/*
 * Draw a standard normal random number (Box-Muller transform).
 *
 * Purpose: initialize weights.
 *
 * Returns: a sample with mean 0 and variance 1.
 */
static double randn(void)
{
    const double two_pi = 6.283185307179586;
    double radius = sqrt(-2.0 * log(uniform()));

    return radius * cos(two_pi * uniform());
}

/*
 * Set up an N-4-6-4-M network with He-initialized weights and zero biases.
 *
 * Purpose: prepare a network before training.
 *
 * Parameters:
 *   net     - network to initialize
 *   inputs  - number of input values N, at most MAX_WINDOW
 *   outputs - number of output values M, at most OUTPUTS
 *   linear_output - 1 to predict values, 0 to predict probabilities
 */
static void network_init(Network *net, int inputs, int outputs,
                         int linear_output)
{
    const int sizes[LAYERS + 1] = {inputs, 4, 6, 4, outputs};

    memset(net, 0, sizeof(*net));
    memcpy(net->sizes, sizes, sizeof(sizes));
    net->linear_output = linear_output;

    for (int l = 0; l < LAYERS; l++) {
        int n_in = net->sizes[l];
        double scale = sqrt(2.0 / n_in);

        for (int j = 0; j < net->sizes[l + 1]; j++)
            for (int i = 0; i < n_in; i++)
                net->weights[l][j][i] = randn() * scale;
    }
}

/*
 * Forward propagation for one sample.
 *
 * Purpose: compute the outputs and remember what backward needs.
 *
 * Parameters:
 *   net  - trained or training network
 *   x    - input values, net->sizes[0] of them
 *   pass - receives all weighted sums and activations
 */
static void forward(const Network *net, const double *x, Pass *pass)
{
    memcpy(pass->a[0], x, (size_t)net->sizes[0] * sizeof(double));

    for (int l = 0; l < LAYERS; l++) {
        for (int j = 0; j < net->sizes[l + 1]; j++) {
            double z = 0.0;

            for (int i = 0; i < net->sizes[l]; i++)
                z += net->weights[l][j][i] * pass->a[l][i];
            z += net->biases[l][j];

            pass->z[l][j] = z;
            if (l < LAYERS - 1)
                pass->a[l + 1][j] = relu(z);
            else
                pass->a[l + 1][j] = net->linear_output ? z : sigmoid(z);
        }
    }
}

/*
 * Backpropagation for one sample.
 *
 * Purpose: add this sample's gradients to the batch totals.
 *
 * Parameters:
 *   net  - network that produced the pass
 *   pass - values from forward for this sample
 *   y    - one expected value per output
 *   grad - gradients to add to, stored in the layout of a network
 */
static void backward(const Network *net, const Pass *pass, const double *y,
                     Network *grad)
{
    double delta[MAX_WIDTH];

    /* Output error: the derivatives of the output and its loss combined, the
     * same for sigmoid with cross-entropy and linear with squared error */
    for (int j = 0; j < net->sizes[LAYERS]; j++)
        delta[j] = pass->a[LAYERS][j] - y[j];

    for (int l = LAYERS - 1; l >= 0; l--) {
        for (int j = 0; j < net->sizes[l + 1]; j++) {
            for (int i = 0; i < net->sizes[l]; i++)
                grad->weights[l][j][i] += delta[j] * pass->a[l][i];
            grad->biases[l][j] += delta[j];
        }

        /* Propagate the error to the previous hidden layer. */
        if (l > 0) {
            double previous[MAX_WIDTH];

            for (int i = 0; i < net->sizes[l]; i++) {
                double sum = 0.0;

                for (int j = 0; j < net->sizes[l + 1]; j++)
                    sum += net->weights[l][j][i] * delta[j];
                previous[i] = sum * relu_derivative(pass->z[l - 1][i]);
            }
            memcpy(delta, previous, (size_t)net->sizes[l] * sizeof(double));
        }
    }
}

/*
 * Gradient descent step with gradients averaged over the batch.
 *
 * Purpose: change the network to reduce the loss.
 *
 * Parameters:
 *   net           - network to update
 *   grad          - gradients summed over the batch
 *   batch_size    - number of samples that were summed
 *   learning_rate - step size
 */
static void update_parameters(Network *net, const Network *grad,
                              int batch_size, double learning_rate)
{
    for (int l = 0; l < LAYERS; l++) {
        for (int j = 0; j < net->sizes[l + 1]; j++) {
            for (int i = 0; i < net->sizes[l]; i++)
                net->weights[l][j][i] -=
                    learning_rate * (grad->weights[l][j][i] / batch_size);
            net->biases[l][j] -=
                learning_rate * (grad->biases[l][j] / batch_size);
        }
    }
}

/*
 * Train on one batch of samples.
 *
 * Purpose: forward, backward and update for the chosen samples.
 *
 * Parameters:
 *   net           - network to update
 *   inputs        - input data; sample s starts at inputs + s * stride
 *   stride        - distance between the starts of consecutive samples
 *   targets       - one expected value per output per sample
 *   indices       - which samples form the batch
 *   count         - number of indices
 *   learning_rate - step size
 */
static void train_batch(Network *net, const double *inputs, int stride,
                        const double *targets, const int *indices, int count,
                        double learning_rate)
{
    Network grad;
    Pass pass;

    memset(&grad, 0, sizeof(grad));
    for (int s = 0; s < count; s++) {
        int sample = indices[s];

        forward(net, inputs + sample * stride, &pass);
        backward(net, &pass, targets + sample * net->sizes[LAYERS], &grad);
    }
    update_parameters(net, &grad, count, learning_rate);
}

/*
 * Loss of one output.
 *
 * Purpose: half the squared error for a linear output, else binary
 * cross-entropy.
 *
 * Parameters:
 *   net       - network that made the prediction
 *   predicted - value of the output
 *   expected  - target of the output
 *
 * Returns: the loss, 0 for a perfect prediction.
 */
static double output_loss(const Network *net, double predicted,
                          double expected)
{
    const double epsilon = 1e-12;

    if (net->linear_output) {
        double error = predicted - expected;

        return 0.5 * error * error;
    }

    if (predicted < epsilon)
        predicted = epsilon;
    else if (predicted > 1.0 - epsilon)
        predicted = 1.0 - epsilon;
    return -(expected * log(predicted)
             + (1.0 - expected) * log(1.0 - predicted));
}

/*
 * Loss averaged over samples and outputs.
 *
 * Purpose: report training progress.
 *
 * Parameters:
 *   net     - network to evaluate
 *   inputs  - input data; sample s starts at inputs + s * stride
 *   stride  - distance between the starts of consecutive samples
 *   targets - one expected value per output per sample
 *   count   - number of samples, starting from the first
 *
 * Returns: the mean loss.
 */
static double calculate_loss(const Network *net, const double *inputs,
                             int stride, const double *targets, int count)
{
    int outputs = net->sizes[LAYERS];
    double total = 0.0;
    Pass pass;

    for (int s = 0; s < count; s++) {
        forward(net, inputs + s * stride, &pass);

        for (int j = 0; j < outputs; j++)
            total += output_loss(net, pass.a[LAYERS][j],
                                 targets[s * outputs + j]);
    }
    return total / (count * outputs);
}

/*
 * Write a snapshot of the network to the history file, if one is due.
 *
 * Purpose: let the viewer replay training. The loss and accuracy are
 * measured on the training samples with the weights being saved; the
 * accuracy is the fraction of outputs on the correct side of 0.5, and is
 * left out for a network that predicts values.
 *
 * Parameters:
 *   history      - history to write to, possibly disabled
 *   net          - network to record
 *   epoch        - number of epochs trained so far
 *   epochs       - number of epochs the run will train
 *   inputs       - training inputs; sample s starts at inputs + s * stride
 *   stride       - distance between the starts of consecutive samples
 *   targets      - one expected value per output per sample
 *   count        - number of training samples
 *   list_outputs - 1 to also save the outputs for every sample (truth
 *                  tables, which have few rows), else 0
 */
static void record_history(const History *history, const Network *net,
                           int epoch, int epochs, const double *inputs,
                           int stride, const double *targets, int count,
                           int list_outputs)
{
    FILE *file = history->file;
    int outputs = net->sizes[LAYERS];
    double predictions[LOGIC_MAX_ROWS * OUTPUTS];
    int correct = 0;
    Pass pass;

    if (!history_wanted(history, epoch, epochs))
        return;

    for (int s = 0; s < count; s++) {
        forward(net, inputs + s * stride, &pass);
        for (int j = 0; j < outputs; j++) {
            double p = pass.a[LAYERS][j];

            correct += (p >= 0.5) == (targets[s * outputs + j] >= 0.5);
            if (list_outputs)
                predictions[s * outputs + j] = p;
        }
    }

    history_begin_snapshot(
        history, epoch,
        calculate_loss(net, inputs, stride, targets, count),
        net->linear_output ? NAN : (double)correct / (count * outputs));
    /* The network stores weights[l][j][i] from neuron i to neuron j; the
     * viewer wants them the other way round. */
    for (int l = 0; l < LAYERS; l++) {
        if (l > 0)
            fputc(',', file);
        history_write_transpose(file, &net->weights[l][0][0],
                                net->sizes[l + 1], net->sizes[l],
                                MAX_WIDTH);
    }
    fputs("],\"biases\":[", file);
    for (int l = 0; l < LAYERS; l++) {
        if (l > 0)
            fputc(',', file);
        history_write_numbers(file, net->biases[l], net->sizes[l + 1]);
    }
    fputc(']', file);
    if (list_outputs) {
        fputs(",\"outputs\":", file);
        history_write_row_values(file, predictions, count, outputs);
    }
    fputs("}\n", file);
}

/*
 * Shuffle an array in place (Fisher-Yates).
 *
 * Purpose: present training samples in a new order every epoch.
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
 * Print numbers as a bracketed list.
 *
 * Purpose: format one column of the prediction table.
 *
 * Parameters:
 *   format - printf format of one value
 *   values - numbers to print
 *   count  - how many
 */
static void print_values(const char *format, const double *values, int count)
{
    printf("[");
    for (int j = 0; j < count; j++) {
        if (j > 0)
            printf(" ");
        printf(format, values[j]);
    }
    printf("]");
}

/*
 * Print accuracy over all outputs, then each prediction.
 *
 * Purpose: show what was learned.
 *
 * Parameters:
 *   net     - trained network
 *   inputs  - LOGIC_INPUTS values per row
 *   targets - one value per output per row
 *   count   - number of rows
 */
static void evaluate_logic(const Network *net, const double *inputs,
                           const double *targets, int count)
{
    int outputs = net->sizes[LAYERS];
    int correct = 0;
    Pass pass;

    for (int s = 0; s < count; s++) {
        forward(net, inputs + s * LOGIC_INPUTS, &pass);

        for (int j = 0; j < outputs; j++)
            correct += (pass.a[LAYERS][j] >= 0.5)
                       == (targets[s * outputs + j] >= 0.5);
    }
    printf("\nAccuracy: %.1f %%\n", 100.0 * correct / (count * outputs));

    printf("\nPredictions:\n");
    for (int s = 0; s < count; s++) {
        double classes[OUTPUTS];

        forward(net, inputs + s * LOGIC_INPUTS, &pass);
        for (int j = 0; j < outputs; j++)
            classes[j] = pass.a[LAYERS][j] >= 0.5;

        printf("Input: ");
        print_values("%.0f", inputs + s * LOGIC_INPUTS, LOGIC_INPUTS);
        printf(" | Expected: ");
        print_values("%.0f", targets + s * outputs, outputs);
        printf(" | Predicted: ");
        print_values("%.4f", pass.a[LAYERS], outputs);
        printf(" | Class: ");
        print_values("%.0f", classes, outputs);
        printf("\n");
    }
}

/*
 * Train on logic data and print the predictions.
 *
 * Purpose: the mode used without --data.
 *
 * Parameters:
 *   net     - initialized network
 *   inputs  - LOGIC_INPUTS values per row
 *   targets - one value per output per row
 *   count   - number of rows
 *   history - where to record training, possibly disabled
 */
static void run_logic(Network *net, const double *inputs,
                      const double *targets, int count, History *history)
{
    HistoryRows rows = {count, net->sizes[LAYERS], inputs, targets};

    history_write_header(history, &(HistoryHeader){
        .network = "dnn", .task = "logic", .activation = "relu",
        .epochs = LOGIC_EPOCHS, .layers = net->sizes,
        .layer_count = LAYERS + 1, .rows = &rows});
    record_history(history, net, 0, LOGIC_EPOCHS, inputs, LOGIC_INPUTS,
                   targets, count, 1);

    for (int epoch = 0; epoch < LOGIC_EPOCHS; epoch++) {
        int indices[LOGIC_MAX_ROWS];

        for (int s = 0; s < count; s++)
            indices[s] = s;
        shuffle(indices, count);

        for (int start = 0; start < count; start += LOGIC_BATCH_SIZE) {
            int left = count - start;

            train_batch(net, inputs, LOGIC_INPUTS, targets, indices + start,
                        left < LOGIC_BATCH_SIZE ? left : LOGIC_BATCH_SIZE,
                        LOGIC_LEARNING_RATE);
        }
        record_history(history, net, epoch + 1, LOGIC_EPOCHS, inputs,
                       LOGIC_INPUTS, targets, count, 1);

        if (epoch % 500 == 0)
            printf("Epoch: %5d | Loss: %.6f\n", epoch,
                   calculate_loss(net, inputs, LOGIC_INPUTS, targets, count));
    }
    history_close(history);
    printf("Training completed.\n");
    evaluate_logic(net, inputs, targets, count);
}

/*
 * Order two doubles for qsort.
 *
 * Purpose: sort change sizes to find the "about the same" threshold.
 *
 * Parameters:
 *   a - pointer to the first value
 *   b - pointer to the second value
 *
 * Returns: negative, zero or positive as a is below, equal to or above b.
 */
static int compare_doubles(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;

    return (x > y) - (x < y);
}

/*
 * Find the largest change that still counts as "about the same".
 *
 * Purpose: choose a threshold that puts about a third of the training
 * samples in the flat class, whatever the units of the data.
 *
 * Parameters:
 *   set - samples from the data file
 *
 * Returns: the one-third quantile of the absolute training target changes.
 */
static double flat_threshold(const ChangeSet *set)
{
    double *sizes = malloc((size_t)set->train_count * sizeof(double));

    if (!sizes) {
        fprintf(stderr, "Out of memory\n");
        exit(EXIT_FAILURE);
    }
    for (int s = 0; s < set->train_count; s++)
        sizes[s] = fabs(set->targets[s]);
    qsort(sizes, (size_t)set->train_count, sizeof(double), compare_doubles);

    double threshold = sizes[set->train_count / 3];
    free(sizes);
    return threshold;
}

/*
 * Turn a pair of outputs (or targets) into a class.
 *
 * Purpose: decide between rise, fall and flat.
 *
 * Parameters:
 *   outputs - OUTPUTS values: probability of rising and of falling
 *
 * Returns: RISE, FALL or FLAT.
 */
static int to_class(const double *outputs)
{
    if (outputs[RISE] < 0.5 && outputs[FALL] < 0.5)
        return FLAT;
    return outputs[RISE] >= outputs[FALL] ? RISE : FALL;
}

/*
 * Measure accuracy on the test samples.
 *
 * Purpose: compare the classifier with always guessing the class that was
 * most common in training.
 *
 * Parameters:
 *   net     - trained network
 *   set     - samples from the data file
 *   targets - OUTPUTS expected values per sample
 */
static void report_accuracy(const Network *net, const ChangeSet *set,
                            const double *targets)
{
    int seen[CLASSES] = {0};
    int common = 0, correct = 0, baseline = 0;
    int test_count = set->sample_count - set->train_count;
    Pass pass;

    for (int s = 0; s < set->train_count; s++)
        seen[to_class(targets + s * OUTPUTS)]++;
    for (int c = 1; c < CLASSES; c++)
        if (seen[c] > seen[common])
            common = c;

    for (int s = set->train_count; s < set->sample_count; s++) {
        int actual = to_class(targets + s * OUTPUTS);

        forward(net, set->changes + s, &pass);
        correct += to_class(pass.a[LAYERS]) == actual;
        baseline += common == actual;
    }

    printf("\nTest accuracy (rise / fall / flat): %.2f %% "
           "(always '%s': %.2f %%)\n",
           100.0 * correct / test_count, class_names[common],
           100.0 * baseline / test_count);
}

/*
 * Train on windows of a time series, recording history if asked.
 *
 * Purpose: shared by the classifier and the next-value predictor.
 *
 * Parameters:
 *   net     - network initialized with set->window inputs
 *   set     - samples from the data file
 *   targets - one expected value per output per training sample
 *   epochs  - passes over the training samples
 *   history - where to record training, possibly disabled
 */
static void train_on_series(Network *net, const ChangeSet *set,
                            const double *targets, int epochs,
                            History *history)
{
    int *order = malloc((size_t)set->train_count * sizeof(int));

    if (!order) {
        fprintf(stderr, "Out of memory\n");
        exit(EXIT_FAILURE);
    }
    for (int s = 0; s < set->train_count; s++)
        order[s] = s;

    history_write_header(history, &(HistoryHeader){
        .network = "dnn", .task = "series", .activation = "relu",
        .epochs = epochs, .layers = net->sizes,
        .layer_count = LAYERS + 1});
    record_history(history, net, 0, epochs, set->changes, 1, targets,
                   set->train_count, 0);

    for (int epoch = 0; epoch < epochs; epoch++) {
        shuffle(order, set->train_count);
        for (int first = 0; first < set->train_count;
             first += SERIES_BATCH_SIZE) {
            int left = set->train_count - first;
            int count = left < SERIES_BATCH_SIZE ? left : SERIES_BATCH_SIZE;

            train_batch(net, set->changes, 1, targets, order + first, count,
                        SERIES_LEARNING_RATE);
        }

        if (epoch % 5 == 0)
            printf("Epoch: %5d | Loss: %.6f\n", epoch,
                   calculate_loss(net, set->changes, 1, targets,
                                  set->train_count));
        record_history(history, net, epoch + 1, epochs, set->changes, 1,
                       targets, set->train_count, 0);
    }
    history_close(history);
    free(order);
}

/*
 * Train the network to classify the next movement of a time series.
 *
 * Purpose: the --data mode without --forecast.
 *
 * Parameters:
 *   net    - network initialized with set->window inputs
 *   set    - samples from the data file
 *   epochs - passes over the training samples
 *   history - where to record training, possibly disabled
 *
 * Returns: the largest change that was counted as flat.
 */
static double run_series(Network *net, const ChangeSet *set, int epochs,
                         History *history)
{
    double *targets = malloc((size_t)set->sample_count * OUTPUTS
                             * sizeof(double));

    if (!targets) {
        fprintf(stderr, "Out of memory\n");
        exit(EXIT_FAILURE);
    }

    double threshold = flat_threshold(set);
    for (int s = 0; s < set->sample_count; s++) {
        double change = set->targets[s];

        targets[s * OUTPUTS + RISE] = change > threshold;
        targets[s * OUTPUTS + FALL] = change < -threshold;
    }

    train_on_series(net, set, targets, epochs, history);
    report_accuracy(net, set, targets);

    free(targets);
    return threshold;
}

/*
 * Predict the value after the last ones.
 *
 * Purpose: the step timeseries_save_forecast repeats for --forecast, also
 * used for single predictions. The network expects a change, which is added
 * to the last value.
 *
 * Parameters:
 *   model  - a ValueModel
 *   values - one value more than the network has inputs, in the units of the
 *            data
 *
 * Returns: the predicted next value.
 */
static double predict_next(void *model, const double *values)
{
    const ValueModel *predictor = model;
    int window = predictor->net->sizes[0];
    double changes[MAX_WINDOW];
    Pass pass;

    for (int i = 0; i < window; i++)
        changes[i] = (values[i + 1] - values[i]) / predictor->scale;
    forward(predictor->net, changes, &pass);
    return values[window] + pass.a[LAYERS][0] * predictor->scale;
}

/*
 * Predict a range of positions of a series.
 *
 * Purpose: each value is predicted from the values before it.
 *
 * Parameters:
 *   model  - trained predictor
 *   values - series in the units of the data
 *   first  - first position to predict, more than the window length
 *   stop   - one past the last position, at most the series length + 1
 *
 * Returns: the predicted values, which the caller frees.
 */
static double *predict_values(ValueModel *model, const double *values,
                              int first, int stop)
{
    int window = model->net->sizes[0];
    double *predictions = malloc((size_t)(stop - first) * sizeof(double));

    if (!predictions) {
        fprintf(stderr, "Out of memory\n");
        exit(EXIT_FAILURE);
    }
    for (int t = first; t < stop; t++)
        predictions[t - first] = predict_next(model, values + t - window - 1);
    return predictions;
}

/*
 * Measure the one-step-ahead error on the test values.
 *
 * Purpose: compare the predictor with always repeating the last value.
 *
 * Parameters:
 *   values      - series in the units of the data
 *   predictions - predictions of positions first to count - 1
 *   first       - position of the first test value
 *   count       - length of the series
 */
static void report_value_error(const double *values,
                               const double *predictions, int first,
                               int count)
{
    double squares = 0.0, repeat_squares = 0.0;

    for (int t = first; t < count; t++) {
        double error = predictions[t - first] - values[t];
        double change = values[t] - values[t - 1];

        squares += error * error;
        repeat_squares += change * change;
    }
    printf("\nTest one-step-ahead MSE: %.6g "
           "(repeating the last value: %.6g)\n",
           squares / (count - first), repeat_squares / (count - first));
}

/*
 * Save the settings, weights and biases.
 *
 * Purpose: let a later run use the model with --load.
 *
 * Parameters:
 *   net  - trained network
 *   task - what it was trained to do
 *   run  - name of the run
 */
static void save_params(const Network *net, const Task *task,
                        const char *run)
{
    char path[RESULTS_PATH_SIZE];
    double outputs = net->sizes[LAYERS];

    results_params_path(path, run);

    FILE *file = results_create(path);
    params_write_text(file, "network", "dnn");
    params_write_text(file, "task", task_names[task->kind]);
    params_write_matrix(file, "outputs", &outputs, 1, 1, 0);
    if (task->kind != TASK_LOGIC) {
        double window = net->sizes[0];

        params_write_matrix(file, "window", &window, 1, 1, 0);
        params_write_matrix(file, "scale", &task->scale, 1, 1, 0);
    }
    if (task->kind == TASK_CLASSES)
        params_write_matrix(file, "threshold", &task->threshold, 1, 1, 0);
    for (int l = 0; l < LAYERS; l++) {
        char name[16];

        snprintf(name, sizeof(name), "weights%d", l + 1);
        params_write_matrix(file, name, &net->weights[l][0][0],
                            net->sizes[l + 1], net->sizes[l], MAX_WIDTH);
        snprintf(name, sizeof(name), "biases%d", l + 1);
        params_write_matrix(file, name, net->biases[l],
                            1, net->sizes[l + 1], 0);
    }
    if (task->kind == TASK_CLASSES) {
        double ahead = task->ahead;

        params_write_matrix(file, "ahead", &ahead, 1, 1, 0);
    }
    results_close(file, path);
}

/*
 * Load a network saved by save_params.
 *
 * Purpose: the --load option.
 *
 * Parameters:
 *   net  - receives the network
 *   task - receives what it was trained to do
 *   path - parameter file
 */
static void load_params(Network *net, Task *task, const char *path)
{
    ParamsReader reader;
    char word[16];
    int window = LOGIC_INPUTS;

    params_open(&reader, path);
    params_expect(&reader, "network", "dnn");
    params_read_text(&reader, "task", word, sizeof(word));
    *task = (Task){TASK_LOGIC, 1.0, 0.0, 1};
    while (task->kind < TASK_KINDS && strcmp(word, task_names[task->kind]))
        task->kind++;
    if (task->kind == TASK_KINDS)
        params_fail(&reader, "unknown task", word);

    /* Logic models have one or two outputs, the others a fixed number. */
    int outputs = (int)params_read_number(
        &reader, "outputs", task->kind == TASK_CLASSES ? OUTPUTS : 1,
        task->kind == TASK_VALUES ? 1 : OUTPUTS);
    if (task->kind != TASK_LOGIC) {
        window = (int)params_read_number(&reader, "window", 1, MAX_WINDOW);
        task->scale = params_read_number(&reader, "scale", 1e-300, 1e300);
    }
    if (task->kind == TASK_CLASSES)
        task->threshold = params_read_number(&reader, "threshold", 0, 1e300);

    network_init(net, window, outputs, task->kind == TASK_VALUES);
    for (int l = 0; l < LAYERS; l++) {
        char name[16];

        snprintf(name, sizeof(name), "weights%d", l + 1);
        params_read_matrix(&reader, name, &net->weights[l][0][0],
                           net->sizes[l + 1], net->sizes[l], MAX_WIDTH);
        snprintf(name, sizeof(name), "biases%d", l + 1);
        params_read_matrix(&reader, name, net->biases[l],
                           1, net->sizes[l + 1], 0);
    }
    if (task->kind == TASK_CLASSES)
        task->ahead = (int)params_read_last_number(
            &reader, "ahead", 1, TIMESERIES_MAX_AHEAD, 1);
    params_close(&reader);
}

/*
 * Classify logic samples and save the results.
 *
 * Purpose: used for the training data and for --predict data.
 *
 * Parameters:
 *   net     - trained network
 *   samples - rows to classify, with as many outputs as the network
 *   run     - name of the run
 *   data    - the --predict file, or NULL for the training data
 */
static void save_logic_predictions(const Network *net,
                                   const LogicSamples *samples,
                                   const char *run, const char *data)
{
    int outputs = samples->outputs;
    size_t total = (size_t)samples->count * outputs;
    double *values = malloc(total * sizeof(double));
    int *classes = malloc(total * sizeof(int));
    char path[RESULTS_PATH_SIZE];
    Pass pass;

    if (!values || !classes) {
        fprintf(stderr, "Out of memory\n");
        exit(EXIT_FAILURE);
    }
    for (int s = 0; s < samples->count; s++) {
        forward(net, samples->inputs + s * LOGIC_INPUTS, &pass);

        for (int j = 0; j < outputs; j++) {
            values[s * outputs + j] = pass.a[LAYERS][j];
            classes[s * outputs + j] = pass.a[LAYERS][j] >= 0.5;
        }
    }

    results_predictions_path(path, run, data);
    logic_save_predictions(path, samples, values, classes);
    if (data)
        logic_print_accuracy(samples, classes);

    free(values);
    free(classes);
}

/*
 * Find what actually happened after a window.
 *
 * Purpose: label a sample with the threshold learned in training.
 *
 * Parameters:
 *   change    - scaled change after the window
 *   threshold - largest change that still counts as flat
 *
 * Returns: RISE, FALL or FLAT.
 */
static int actual_class(double change, double threshold)
{
    if (change > threshold)
        return RISE;
    return change < -threshold ? FALL : FLAT;
}

/*
 * Classify time-series windows and save the results.
 *
 * Purpose: used for the test samples and for --predict data. The index
 * column is the position in the data file of the predicted value.
 *
 * Parameters:
 *   net       - trained network
 *   set       - windows of the data file
 *   threshold - largest change that counts as flat
 *   first     - first sample to classify
 *   path      - CSV file to write
 */
static void save_series_predictions(const Network *net, const ChangeSet *set,
                                    double threshold, int first,
                                    const char *path)
{
    FILE *file = results_create(path);
    int correct = 0;
    Pass pass;

    fprintf(file, "index,real_class,predicted_class,p_rise,p_fall\n");
    for (int s = first; s < set->sample_count; s++) {
        forward(net, set->changes + s, &pass);
        int predicted = to_class(pass.a[LAYERS]);

        fprintf(file, "%d,", s + set->window + set->ahead);
        if (s < set->labelled) {
            int actual = actual_class(set->targets[s], threshold);

            fprintf(file, "%s", class_names[actual]);
            correct += predicted == actual;
        }
        fprintf(file, ",%s,%.6f,%.6f\n", class_names[predicted],
                pass.a[LAYERS][RISE], pass.a[LAYERS][FALL]);
    }
    results_close(file, path);

    /* The last samples have no label; the very last looks furthest ahead. */
    if (set->labelled < set->sample_count) {
        if (set->labelled > first)
            printf("Accuracy on %d samples: %.2f %%\n",
                   set->labelled - first,
                   100.0 * correct / (set->labelled - first));
        if (set->ahead == 1)
            printf("Next value after the data: ");
        else
            printf("Value %d steps after the data: ", set->ahead);
        forward(net, set->changes + set->sample_count - 1, &pass);
        printf("%s\n", class_names[to_class(pass.a[LAYERS])]);
    }
}

/*
 * Train on logic data, then save the parameters and predictions.
 *
 * Purpose: the training mode without --data.
 *
 * Parameters:
 *   net        - network to train
 *   logic_path - truth table file, or NULL for the built-in XOR and AND
 *   history_path  - file to record training in, or NULL for none
 *   history_every - epochs between snapshots, or 0 for the default
 *   run        - receives the name of the run, RESULTS_PATH_SIZE bytes
 */
static void train_logic(Network *net, const char *logic_path,
                        const char *history_path, int history_every,
                        char *run)
{
    History history = {0};

    /* Built-in data: inputs, and targets (XOR, AND) per row */
    double X[XOR_SAMPLES][LOGIC_INPUTS] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    double Y[XOR_SAMPLES][OUTPUTS] = {{0, 0}, {1, 0}, {1, 0}, {0, 1}};

    LogicSamples samples = {XOR_SAMPLES, OUTPUTS, &X[0][0], &Y[0][0]};
    LogicTable table;

    if (logic_path) {
        logic_load(&table, logic_path);
        samples = (LogicSamples){table.count, 1, &table.inputs[0][0],
                                 table.targets};
    }

    network_init(net, LOGIC_INPUTS, samples.outputs, 0);
    if (history_path)
        history_open(&history, history_path,
                     history_every ? history_every
                                   : DEFAULT_LOGIC_HISTORY_EVERY);
    run_logic(net, samples.inputs, samples.targets, samples.count, &history);

    Task task = {TASK_LOGIC, 1.0, 0.0, 1};
    results_run_name(run, "dnn", logic_path ? logic_path : "xor_and");
    printf("\n");
    save_params(net, &task, run);
    save_logic_predictions(net, &samples, run, NULL);
}

/*
 * Forecast values after the end of a series and save them.
 *
 * Purpose: the --forecast option.
 *
 * Parameters:
 *   model  - trained predictor
 *   values - series in the units of the data, longer than the window
 *   count  - length of the series
 *   steps  - number of values to forecast
 *   run    - name of the run
 *   data   - the --predict file, or NULL for the training data
 */
static void run_forecast(ValueModel *model, const double *values, int count,
                         int steps, const char *run, const char *data)
{
    char path[RESULTS_PATH_SIZE];

    /* A window of N changes spans N + 1 values. */
    results_forecast_path(path, run, data);
    timeseries_save_forecast(path, predict_next, model, values, count,
                             model->net->sizes[0] + 1, steps, &unscaled);
}

/*
 * Train on a time series, then save the parameters and predictions.
 *
 * Purpose: the training mode with --data.
 *
 * Parameters:
 *   net           - network to train
 *   task          - receives what it was trained to do
 *   data_path     - CSV time series
 *   window        - past changes in one input
 *   ahead         - steps ahead of the value to learn; 1 for a predictor
 *   epochs        - passes over the training samples
 *   train_ratio   - fraction used for training
 *   history_path  - file to record training in, or NULL for none
 *   history_every - epochs between snapshots, or 0 for the default
 *   forecast_steps - values to forecast after the data, or 0 to train a
 *                   classifier instead of a predictor
 *   run           - receives the name of the run, RESULTS_PATH_SIZE bytes
 */
static void train_series(Network *net, Task *task, const char *data_path,
                         int window, int ahead, int epochs,
                         double train_ratio,
                         const char *history_path, int history_every,
                         int forecast_steps, char *run)
{
    ChangeSet set;
    History history = {0};
    char path[RESULTS_PATH_SIZE];

    change_set_load(&set, data_path, window, ahead, train_ratio);
    printf("Data: %s | %d training, %d test samples\n", data_path,
           set.train_count, set.sample_count - set.train_count);

    *task = (Task){forecast_steps ? TASK_VALUES : TASK_CLASSES,
                   set.scale, 0.0, ahead};
    network_init(net, window, forecast_steps ? 1 : OUTPUTS,
                 forecast_steps > 0);
    if (history_path)
        history_open(&history, history_path,
                     history_every ? history_every
                                   : DEFAULT_SERIES_HISTORY_EVERY);

    results_run_name(run, forecast_steps ? "dnn_value" : "dnn", data_path);
    results_predictions_path(path, run, NULL);

    if (forecast_steps) {
        ValueModel model = {net, set.scale};
        int count, first = set.train_count + window + 1;
        double *values = timeseries_load(data_path, &count);

        /* The target of sample s is the change that follows its window. */
        train_on_series(net, &set, set.targets, epochs, &history);

        double *predictions = predict_values(&model, values, first, count);
        report_value_error(values, predictions, first, count);
        printf("\n");
        save_params(net, task, run);
        timeseries_save_predictions(path, values, count, first, predictions,
                                    count - first, &unscaled);
        run_forecast(&model, values, count, forecast_steps, run, NULL);
        free(predictions);
        free(values);
    } else {
        task->threshold = run_series(net, &set, epochs, &history);
        printf("\n");
        save_params(net, task, run);
        save_series_predictions(net, &set, task->threshold, set.train_count,
                                path);
    }
    change_set_free(&set);
}

/*
 * Predict every value of a new series, and forecast if asked.
 *
 * Purpose: the --predict option for a next-value predictor.
 *
 * Parameters:
 *   model - trained predictor
 *   data  - new data file
 *   run   - name of the run
 *   forecast_steps - values to forecast after the data, or 0 for none
 */
static void run_value_prediction(ValueModel *model, const char *data,
                                 const char *run, int forecast_steps)
{
    int count, first = model->net->sizes[0] + 1;
    double *values = timeseries_load_new(data, first, &unscaled, &count);
    double *predictions = predict_values(model, values, first, count + 1);
    char path[RESULTS_PATH_SIZE];

    results_predictions_path(path, run, data);
    timeseries_save_predictions(path, values, count, first, predictions,
                                count + 1 - first, &unscaled);
    if (forecast_steps)
        run_forecast(model, values, count, forecast_steps, run, data);
    free(predictions);
    free(values);
}

/*
 * Run a trained network on a new data set.
 *
 * Purpose: the --predict option.
 *
 * Parameters:
 *   net  - trained network
 *   task - what it was trained to do, which decides the file format
 *   data - new data file
 *   run  - name of the run
 *   forecast_steps - values to forecast after the data (TASK_VALUES only),
 *                    or 0 for none
 */
static void run_prediction(const Network *net, const Task *task,
                           const char *data, const char *run,
                           int forecast_steps)
{
    if (task->kind == TASK_LOGIC) {
        LogicSamples samples;

        logic_samples_load(&samples, data, net->sizes[LAYERS]);
        save_logic_predictions(net, &samples, run, data);
        logic_samples_free(&samples);
        return;
    }
    if (task->kind == TASK_VALUES) {
        ValueModel model = {net, task->scale};

        run_value_prediction(&model, data, run, forecast_steps);
        return;
    }

    ChangeSet set;
    char path[RESULTS_PATH_SIZE];

    change_set_load_new(&set, data, net->sizes[0], task->ahead,
                        task->scale);
    results_predictions_path(path, run, data);
    save_series_predictions(net, &set, task->threshold, 0, path);
    change_set_free(&set);
}

/*
 * Parse the options and run the logic or the time-series task.
 *
 * Purpose: program entry point.
 *
 * Parameters:
 *   argc - number of command-line arguments
 *   argv - the arguments; see the header comment
 *
 * Returns: EXIT_SUCCESS, or EXIT_FAILURE on bad arguments or data.
 */
int main(int argc, char **argv)
{
    unsigned seed = 42;
    const char *data_path = NULL;
    const char *logic_path = NULL;
    const char *load_path = NULL;
    const char *predict_path = NULL;
    int training_option = 0;
    int window = DEFAULT_WINDOW, epochs = DEFAULT_SERIES_EPOCHS;
    int ahead = 1;
    double train_ratio = DEFAULT_TRAIN_RATIO;
    int series_option = 0;
    const char *history_path = NULL;
    int history_every = 0;
    int forecast_steps = 0;

    for (int a = 1; a < argc; a += 2) {
        const char *name = argv[a];
        const char *value = a + 1 < argc ? argv[a + 1] : NULL;

        if (value && strcmp(name, "--load") == 0) {
            load_path = value;
            continue;
        }
        if (value && strcmp(name, "--predict") == 0) {
            predict_path = value;
            continue;
        }
        if (value && strcmp(name, "--forecast") == 0) {
            forecast_steps = (int)cli_number(name, value, 1,
                                             TIMESERIES_MAX_FORECAST);
            continue;
        }

        training_option = 1;
        if (value && strcmp(name, "--seed") == 0) {
            seed = (unsigned)cli_number(name, value, 0, 4294967295.0);
        } else if (value && strcmp(name, "--logic") == 0) {
            logic_path = value;
        } else if (value && strcmp(name, "--data") == 0) {
            data_path = value;
        } else if (value && strcmp(name, "--history") == 0) {
            history_path = value;
        } else if (value && strcmp(name, "--history-every") == 0) {
            history_every = (int)cli_number(name, value, 1, 1000000);
        } else if (value && strcmp(name, "--window") == 0) {
            window = (int)cli_number(name, value, 1, MAX_WINDOW);
            series_option = 1;
        } else if (value && strcmp(name, "--ahead") == 0) {
            ahead = (int)cli_number(name, value, 1, TIMESERIES_MAX_AHEAD);
            series_option = 1;
        } else if (value && strcmp(name, "--epochs") == 0) {
            epochs = (int)cli_number(name, value, 1, 1000000);
            series_option = 1;
        } else if (value && strcmp(name, "--train-ratio") == 0) {
            train_ratio = cli_number(name, value, 0.01, 0.99);
            series_option = 1;
        } else {
            fprintf(stderr,
                    "Usage: %s [--seed N]\n"
                    "          [--logic FILE.csv]\n"
                    "          [--data FILE.csv [--window N] [--epochs N]\n"
                    "           [--train-ratio X] "
                    "[--ahead K | --forecast N]]\n"
                    "          [--history FILE.jsonl [--history-every N]]\n"
                    "          [--predict FILE.csv]\n"
                    "       %s --load PARAMS --predict FILE.csv "
                    "[--forecast N]\n",
                    argv[0], argv[0]);
            return EXIT_FAILURE;
        }
    }

    if (series_option && !data_path) {
        fprintf(stderr, "--window, --ahead, --epochs and --train-ratio need "
                "--data\n");
        return EXIT_FAILURE;
    }

    if (forecast_steps && ahead > 1) {
        fprintf(stderr, "Use either --ahead or --forecast, not both\n");
        return EXIT_FAILURE;
    }

    if (forecast_steps && !data_path && !load_path) {
        fprintf(stderr, "--forecast needs --data or --load\n");
        return EXIT_FAILURE;
    }

    if (history_every && !history_path) {
        fprintf(stderr, "--history-every needs --history\n");
        return EXIT_FAILURE;
    }

    if (logic_path && data_path) {
        fprintf(stderr, "Use either --logic or --data, not both\n");
        return EXIT_FAILURE;
    }

    if (load_path && (training_option || !predict_path)) {
        fprintf(stderr, "Use --load together with --predict only\n");
        return EXIT_FAILURE;
    }

    srand(seed);
    Network net;
    Task task = {TASK_LOGIC, 1.0, 0.0, 1};
    char run[RESULTS_PATH_SIZE];

    if (load_path) {
        load_params(&net, &task, load_path);
        results_loaded_run_name(run, load_path);
        if (forecast_steps && task.kind != TASK_VALUES) {
            fprintf(stderr, "%s: --forecast needs a model trained with "
                    "--forecast\n", load_path);
            return EXIT_FAILURE;
        }
    } else if (!data_path) {
        train_logic(&net, logic_path, history_path, history_every, run);
    } else {
        train_series(&net, &task, data_path, window, ahead, epochs,
                     train_ratio, history_path, history_every,
                     forecast_steps, run);
    }

    if (predict_path)
        run_prediction(&net, &task, predict_path, run, forecast_steps);
    return EXIT_SUCCESS;
}
