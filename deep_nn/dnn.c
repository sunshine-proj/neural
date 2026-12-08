/*
 * Deep neural network in plain C
 * ==============================
 *
 * C counterpart of dnn.py: an N-4-6-4-2 network with ReLU hidden layers and
 * sigmoid outputs, trained with mini-batch gradient descent on a binary
 * cross-entropy loss.
 *
 * Without --data, N = 2: output 1 learns XOR and output 2 learns AND.
 *
 * With --data it classifies a time series: from the last N changes of the
 * series (N = --window) it predicts whether the next value will rise
 * (output 1), fall (output 2) or stay about the same (neither). "About the
 * same" is a change no larger than the smallest third of the training
 * changes. See ../common/timeseries.h for the file format.
 *
 * Build (from this folder):
 *     gcc -std=c99 -O2 -Wall -Wextra dnn.c ../common/timeseries.c \
 *         ../common/cli.c -o dnn -lm
 *
 * Run:
 *     ./dnn
 *     ./dnn --seed 7        (different initial weights)
 *     ./dnn --data ../data/timeseries.csv --window 10 --epochs 30
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/cli.h"
#include "../common/timeseries.h"

#define OUTPUTS 2
#define LAYERS 4          /* number of weight layers */
#define MAX_WINDOW 64     /* widest input layer */
#define MAX_WIDTH MAX_WINDOW

#define XOR_SAMPLES 4
#define XOR_INPUTS 2
#define XOR_EPOCHS 10000
#define XOR_BATCH_SIZE 4
#define XOR_LEARNING_RATE 0.01

#define DEFAULT_WINDOW 10
#define DEFAULT_SERIES_EPOCHS 30
#define DEFAULT_TRAIN_RATIO 0.9
#define SERIES_BATCH_SIZE 32
#define SERIES_LEARNING_RATE 0.05

/* Classes of the time-series task; the first two are output indices. */
enum { RISE, FALL, FLAT, CLASSES };

typedef struct {
    int sizes[LAYERS + 1];      /* neurons per layer; sizes[0] = inputs */

    /* weights[l][j][i] connects neuron i of layer l to neuron j of l + 1. */
    double weights[LAYERS][MAX_WIDTH][MAX_WIDTH];
    double biases[LAYERS][MAX_WIDTH];
} Network;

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
 * Purpose: activation of the output layer.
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
 * Set up an N-4-6-4-2 network with He-initialized weights and zero biases.
 *
 * Purpose: prepare a network before training.
 *
 * Parameters:
 *   net    - network to initialize
 *   inputs - number of input values N, at most MAX_WINDOW
 */
static void network_init(Network *net, int inputs)
{
    const int sizes[LAYERS + 1] = {inputs, 4, 6, 4, OUTPUTS};

    memset(net, 0, sizeof(*net));
    memcpy(net->sizes, sizes, sizeof(sizes));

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
            pass->a[l + 1][j] = (l < LAYERS - 1) ? relu(z) : sigmoid(z);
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
 *   y    - OUTPUTS expected values
 *   grad - gradients to add to, stored in the layout of a network
 */
static void backward(const Network *net, const Pass *pass, const double *y,
                     Network *grad)
{
    double delta[MAX_WIDTH];

    /* Output error: sigmoid and cross-entropy derivatives combined */
    for (int j = 0; j < OUTPUTS; j++)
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
 *   targets       - OUTPUTS expected values per sample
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
        backward(net, &pass, targets + sample * OUTPUTS, &grad);
    }
    update_parameters(net, &grad, count, learning_rate);
}

/*
 * Binary cross-entropy averaged over samples and outputs.
 *
 * Purpose: report training progress.
 *
 * Parameters:
 *   net     - network to evaluate
 *   inputs  - input data; sample s starts at inputs + s * stride
 *   stride  - distance between the starts of consecutive samples
 *   targets - OUTPUTS expected values per sample
 *   count   - number of samples, starting from the first
 *
 * Returns: the mean loss.
 */
static double calculate_loss(const Network *net, const double *inputs,
                             int stride, const double *targets, int count)
{
    const double epsilon = 1e-12;
    double total = 0.0;
    Pass pass;

    for (int s = 0; s < count; s++) {
        forward(net, inputs + s * stride, &pass);

        for (int j = 0; j < OUTPUTS; j++) {
            double p = pass.a[LAYERS][j];
            double y = targets[s * OUTPUTS + j];

            if (p < epsilon)
                p = epsilon;
            else if (p > 1.0 - epsilon)
                p = 1.0 - epsilon;
            total += y * log(p) + (1.0 - y) * log(1.0 - p);
        }
    }
    return -total / (count * OUTPUTS);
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
 * Print accuracy over all XOR / AND outputs, then each prediction.
 *
 * Purpose: show what the default demonstration learned.
 *
 * Parameters:
 *   net - trained network
 *   X   - XOR_SAMPLES inputs
 *   Y   - expected outputs
 */
static void evaluate_xor(const Network *net, const double X[][XOR_INPUTS],
                         const double Y[][OUTPUTS])
{
    double predictions[XOR_SAMPLES][OUTPUTS];
    int correct = 0;
    Pass pass;

    for (int s = 0; s < XOR_SAMPLES; s++) {
        forward(net, X[s], &pass);

        for (int j = 0; j < OUTPUTS; j++) {
            predictions[s][j] = pass.a[LAYERS][j];
            correct += (predictions[s][j] >= 0.5) == (Y[s][j] >= 0.5);
        }
    }

    printf("\nAccuracy: %.1f %%\n", 100.0 * correct / (XOR_SAMPLES * OUTPUTS));

    printf("\nPredictions:\n");
    for (int s = 0; s < XOR_SAMPLES; s++)
        printf("Input: [%.0f %.0f] | Expected: [%.0f %.0f] | "
               "Predicted: [%.4f %.4f] | Class: [%d %d]\n",
               X[s][0], X[s][1], Y[s][0], Y[s][1],
               predictions[s][0], predictions[s][1],
               predictions[s][0] >= 0.5, predictions[s][1] >= 0.5);
}

/*
 * Train on XOR and AND and print the predictions.
 *
 * Purpose: the default demonstration when no data file is given.
 *
 * Parameters:
 *   net - network initialized with XOR_INPUTS inputs
 */
static void run_xor(Network *net)
{
    /* One sample per row: inputs, then targets (XOR, AND) */
    const double X[XOR_SAMPLES][XOR_INPUTS] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    const double Y[XOR_SAMPLES][OUTPUTS] = {{0, 0}, {1, 0}, {1, 0}, {0, 1}};

    for (int epoch = 0; epoch < XOR_EPOCHS; epoch++) {
        int indices[XOR_SAMPLES];

        for (int s = 0; s < XOR_SAMPLES; s++)
            indices[s] = s;
        shuffle(indices, XOR_SAMPLES);

        for (int start = 0; start < XOR_SAMPLES; start += XOR_BATCH_SIZE) {
            int left = XOR_SAMPLES - start;

            train_batch(net, &X[0][0], XOR_INPUTS, &Y[0][0], indices + start,
                        left < XOR_BATCH_SIZE ? left : XOR_BATCH_SIZE,
                        XOR_LEARNING_RATE);
        }

        if (epoch % 500 == 0)
            printf("Epoch: %5d | Loss: %.6f\n", epoch,
                   calculate_loss(net, &X[0][0], XOR_INPUTS, &Y[0][0],
                                  XOR_SAMPLES));
    }
    printf("Training completed.\n");
    evaluate_xor(net, X, Y);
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
        sizes[s] = fabs(set->changes[s + set->window]);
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
    static const char *const names[CLASSES] = {"rise", "fall", "flat"};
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
           100.0 * correct / test_count, names[common],
           100.0 * baseline / test_count);
}

/*
 * Train the network to classify the next movement of a time series.
 *
 * Purpose: the --data mode.
 *
 * Parameters:
 *   net    - network initialized with set->window inputs
 *   set    - samples from the data file
 *   epochs - passes over the training samples
 */
static void run_series(Network *net, const ChangeSet *set, int epochs)
{
    double *targets = malloc((size_t)set->sample_count * OUTPUTS
                             * sizeof(double));
    int *order = malloc((size_t)set->train_count * sizeof(int));

    if (!targets || !order) {
        fprintf(stderr, "Out of memory\n");
        exit(EXIT_FAILURE);
    }

    double threshold = flat_threshold(set);
    for (int s = 0; s < set->sample_count; s++) {
        double change = set->changes[s + set->window];

        targets[s * OUTPUTS + RISE] = change > threshold;
        targets[s * OUTPUTS + FALL] = change < -threshold;
    }
    for (int s = 0; s < set->train_count; s++)
        order[s] = s;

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
    }

    report_accuracy(net, set, targets);

    free(targets);
    free(order);
}

/*
 * Parse the options and run the XOR or the time-series task.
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
    int window = DEFAULT_WINDOW, epochs = DEFAULT_SERIES_EPOCHS;
    double train_ratio = DEFAULT_TRAIN_RATIO;
    int series_option = 0;

    for (int a = 1; a < argc; a += 2) {
        const char *name = argv[a];
        const char *value = a + 1 < argc ? argv[a + 1] : NULL;

        if (value && strcmp(name, "--seed") == 0) {
            seed = (unsigned)cli_number(name, value, 0, 4294967295.0);
        } else if (value && strcmp(name, "--data") == 0) {
            data_path = value;
        } else if (value && strcmp(name, "--window") == 0) {
            window = (int)cli_number(name, value, 1, MAX_WINDOW);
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
                    "          [--data FILE.csv [--window N] [--epochs N]\n"
                    "           [--train-ratio X]]\n",
                    argv[0]);
            return EXIT_FAILURE;
        }
    }

    if (series_option && !data_path) {
        fprintf(stderr, "--window, --epochs and --train-ratio need --data\n");
        return EXIT_FAILURE;
    }

    srand(seed);
    Network net;

    if (!data_path) {
        network_init(&net, XOR_INPUTS);
        run_xor(&net);
        return EXIT_SUCCESS;
    }

    ChangeSet set;
    change_set_load(&set, data_path, window, train_ratio);
    printf("Data: %s | %d training, %d test samples\n", data_path,
           set.train_count, set.sample_count - set.train_count);

    network_init(&net, window);
    run_series(&net, &set, epochs);

    change_set_free(&set);
    return EXIT_SUCCESS;
}
