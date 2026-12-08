/*
 * Multilayer perceptron in plain C
 * ================================
 *
 * C counterpart of mlp.py: an N-4-3-1 network trained with gradient descent
 * and a mean squared error loss. Hidden layers use the selected activation;
 * the output layer is always sigmoid.
 *
 * Without --data it learns XOR, or a truth table given with --logic (see
 * ../common/logic.h), with N = 2 and full-batch training.
 *
 * With --data it classifies a time series: from the last N changes of the
 * series (N = --window) it predicts whether the next value will rise. See
 * ../common/timeseries.h for the file format.
 *
 * Build (from this folder):
 *     gcc -std=c99 -O2 -Wall -Wextra mlp.c ../common/timeseries.c \
 *         ../common/logic.c ../common/cli.c -o mlp -lm
 *
 * Run:
 *     ./mlp
 *     ./mlp --activation tanh          (relu, sigmoid or tanh)
 *     ./mlp --seed 7                   (different initial weights)
 *     ./mlp --logic ../data/or.csv
 *     ./mlp --data ../data/timeseries.csv --window 10 --epochs 30
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/cli.h"
#include "../common/logic.h"
#include "../common/timeseries.h"

#define LAYERS 3          /* number of weight layers */
#define MAX_WINDOW 64     /* widest input layer */
#define MAX_WIDTH MAX_WINDOW
#define LEARNING_RATE 0.1

#define LOGIC_EPOCHS 10000

#define DEFAULT_WINDOW 10
#define DEFAULT_SERIES_EPOCHS 30
#define DEFAULT_TRAIN_RATIO 0.9
#define SERIES_BATCH_SIZE 32

typedef enum { RELU, SIGMOID, TANH } Activation;

typedef struct {
    Activation activation;
    int sizes[LAYERS + 1];      /* neurons per layer; sizes[0] = inputs */

    /* weights[l][i][j] connects neuron i of layer l to neuron j of l + 1. */
    double weights[LAYERS][MAX_WIDTH][MAX_WIDTH];
    double biases[LAYERS][MAX_WIDTH];
} MLP;

/* Values from one forward pass; a[0] is the input, a[LAYERS] the output. */
typedef struct {
    double a[LAYERS + 1][MAX_WIDTH];
    double z[LAYERS][MAX_WIDTH];
} Pass;

typedef struct {
    double weights[LAYERS][MAX_WIDTH][MAX_WIDTH];
    double biases[LAYERS][MAX_WIDTH];
} Gradients;

/*
 * Logistic sigmoid, clipped to avoid overflow.
 *
 * Purpose: squash the output neuron into a probability.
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
 * Apply the hidden-layer activation function.
 *
 * Purpose: add the non-linearity between layers.
 *
 * Parameters:
 *   activation - which function to use
 *   z          - weighted sum entering the neuron
 *
 * Returns: the neuron's output.
 */
static double activate(Activation activation, double z)
{
    switch (activation) {
    case RELU:    return z > 0.0 ? z : 0.0;
    case SIGMOID: return sigmoid(z);
    default:      return tanh(z);
    }
}

/*
 * Derivative of the hidden-layer activation function.
 *
 * Purpose: carry the error backwards through a hidden neuron.
 *
 * Parameters:
 *   activation - which function the neuron uses
 *   z          - weighted sum that entered the neuron
 *
 * Returns: the slope of the activation at z.
 */
static double activate_derivative(Activation activation, double z)
{
    switch (activation) {
    case RELU:
        return z > 0.0 ? 1.0 : 0.0;
    case SIGMOID: {
        double s = sigmoid(z);
        return s * (1.0 - s);
    }
    default: {
        double t = tanh(z);
        return 1.0 - t * t;
    }
    }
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
 * Set up an N-4-3-1 network with random weights and zero biases.
 *
 * Purpose: prepare a network before training.
 *
 * Parameters:
 *   net        - network to initialize
 *   inputs     - number of input values N, at most MAX_WINDOW
 *   activation - hidden-layer activation function
 */
static void mlp_init(MLP *net, int inputs, Activation activation)
{
    const int sizes[LAYERS + 1] = {inputs, 4, 3, 1};

    memset(net, 0, sizeof(*net));
    net->activation = activation;
    memcpy(net->sizes, sizes, sizeof(sizes));

    for (int l = 0; l < LAYERS; l++) {
        int n_in = net->sizes[l];
        int n_out = net->sizes[l + 1];

        /* He initialization for ReLU */
        double scale = sqrt((activation == RELU ? 2.0 : 1.0) / n_in);

        for (int i = 0; i < n_in; i++)
            for (int j = 0; j < n_out; j++)
                net->weights[l][i][j] = randn() * scale;
    }
}

/*
 * Forward propagation for one sample.
 *
 * Purpose: compute the network output and remember what backward needs.
 *
 * Parameters:
 *   net  - trained or training network
 *   x    - input values, net->sizes[0] of them
 *   pass - receives all weighted sums and activations
 *
 * Returns: the output, a probability between 0 and 1.
 */
static double forward(const MLP *net, const double *x, Pass *pass)
{
    memcpy(pass->a[0], x, (size_t)net->sizes[0] * sizeof(double));

    for (int l = 0; l < LAYERS; l++) {
        for (int j = 0; j < net->sizes[l + 1]; j++) {
            double z = 0.0;

            for (int i = 0; i < net->sizes[l]; i++)
                z += pass->a[l][i] * net->weights[l][i][j];
            z += net->biases[l][j];

            pass->z[l][j] = z;
            pass->a[l + 1][j] = (l == LAYERS - 1)
                ? sigmoid(z)
                : activate(net->activation, z);
        }
    }
    return pass->a[LAYERS][0];
}

/*
 * Backpropagation for one sample of a batch.
 *
 * Purpose: add this sample's share of the mean squared error gradient.
 *
 * Parameters:
 *   net        - network that produced the pass
 *   pass       - values from forward for this sample
 *   target     - expected output, 0 or 1
 *   batch_size - samples in the batch, used to average the loss
 *   grad       - gradients to add to
 */
static void backward(const MLP *net, const Pass *pass, double target,
                     int batch_size, Gradients *grad)
{
    double delta[MAX_WIDTH];
    double output = pass->a[LAYERS][0];

    /* Output layer: MSE derivative times sigmoid derivative */
    delta[0] = (2.0 / batch_size) * (output - target)
             * (output * (1.0 - output));

    for (int l = LAYERS - 1; l >= 0; l--) {
        for (int j = 0; j < net->sizes[l + 1]; j++) {
            for (int i = 0; i < net->sizes[l]; i++)
                grad->weights[l][i][j] += pass->a[l][i] * delta[j];
            grad->biases[l][j] += delta[j];
        }

        if (l > 0) {
            double previous[MAX_WIDTH];

            for (int i = 0; i < net->sizes[l]; i++) {
                double sum = 0.0;

                for (int j = 0; j < net->sizes[l + 1]; j++)
                    sum += delta[j] * net->weights[l][i][j];
                previous[i] = sum * activate_derivative(net->activation,
                                                        pass->z[l - 1][i]);
            }
            memcpy(delta, previous, (size_t)net->sizes[l] * sizeof(double));
        }
    }
}

/*
 * One gradient descent step on a batch of samples.
 *
 * Purpose: the basic training update.
 *
 * Parameters:
 *   net     - network to update
 *   inputs  - input data; sample s starts at inputs + s * stride
 *   stride  - distance between the starts of consecutive samples
 *   targets - expected output per sample
 *   indices - which samples form the batch
 *   count   - number of indices
 *
 * Returns: sum of squared errors over the batch, before the update.
 */
static double train_batch(MLP *net, const double *inputs, int stride,
                          const double *targets, const int *indices,
                          int count)
{
    Gradients grad;
    Pass pass;
    double squared_error = 0.0;

    memset(&grad, 0, sizeof(grad));
    for (int s = 0; s < count; s++) {
        int sample = indices[s];
        double output = forward(net, inputs + sample * stride, &pass);
        double error = targets[sample] - output;

        squared_error += error * error;
        backward(net, &pass, targets[sample], count, &grad);
    }

    for (int l = 0; l < LAYERS; l++) {
        for (int j = 0; j < net->sizes[l + 1]; j++) {
            for (int i = 0; i < net->sizes[l]; i++)
                net->weights[l][i][j] -= LEARNING_RATE * grad.weights[l][i][j];
            net->biases[l][j] -= LEARNING_RATE * grad.biases[l][j];
        }
    }
    return squared_error;
}

/*
 * Train on a truth table and print the predictions.
 *
 * Purpose: the mode used without --data.
 *
 * Parameters:
 *   net   - network initialized with LOGIC_INPUTS inputs
 *   table - truth table to learn
 */
static void run_logic(MLP *net, const LogicTable *table)
{
    int indices[LOGIC_MAX_ROWS];
    double predictions[LOGIC_MAX_ROWS];
    Pass pass;

    for (int s = 0; s < table->count; s++)
        indices[s] = s;

    for (int epoch = 0; epoch < LOGIC_EPOCHS; epoch++) {
        double squared_error = train_batch(net, &table->inputs[0][0],
                                           LOGIC_INPUTS, table->targets,
                                           indices, table->count);

        if (epoch % 1000 == 0)
            printf("Epoch: %5d | Loss: %.6f\n",
                   epoch, squared_error / table->count);
    }

    printf("\nPredictions:\n");
    for (int s = 0; s < table->count; s++) {
        const double *x = table->inputs[s];

        predictions[s] = forward(net, x, &pass);
        printf("Input: [%.0f. %.0f.] Expected: %.1f Predicted: %.4f\n",
               x[0], x[1], table->targets[s], predictions[s]);
    }

    printf("\nClassification:\n");
    for (int s = 0; s < table->count; s++)
        printf("%s[%d]%s\n", s == 0 ? "[" : " ", predictions[s] >= 0.5,
               s == table->count - 1 ? "]" : "");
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
 * Measure accuracy on the test samples.
 *
 * Purpose: compare the classifier with always guessing the class that was
 * most common in training.
 *
 * Parameters:
 *   net     - trained network
 *   set     - samples from the data file
 *   targets - 1 if the next value rises, else 0, per sample
 */
static void report_accuracy(const MLP *net, const ChangeSet *set,
                            const double *targets)
{
    int rises = 0, correct = 0, baseline = 0;
    int test_count = set->sample_count - set->train_count;
    Pass pass;

    for (int s = 0; s < set->train_count; s++)
        rises += targets[s] > 0.5;
    int common = 2 * rises >= set->train_count;

    for (int s = set->train_count; s < set->sample_count; s++) {
        int actual = targets[s] > 0.5;

        correct += (forward(net, set->changes + s, &pass) >= 0.5) == actual;
        baseline += common == actual;
    }

    printf("\nTest accuracy (rise / no rise): %.2f %% "
           "(always '%s': %.2f %%)\n",
           100.0 * correct / test_count, common ? "rise" : "no rise",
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
static void run_series(MLP *net, const ChangeSet *set, int epochs)
{
    double *targets = malloc((size_t)set->sample_count * sizeof(double));
    int *order = malloc((size_t)set->train_count * sizeof(int));

    if (!targets || !order) {
        fprintf(stderr, "Out of memory\n");
        exit(EXIT_FAILURE);
    }
    for (int s = 0; s < set->sample_count; s++)
        targets[s] = set->changes[s + set->window] > 0.0;
    for (int s = 0; s < set->train_count; s++)
        order[s] = s;

    for (int epoch = 0; epoch < epochs; epoch++) {
        double squared_error = 0.0;

        shuffle(order, set->train_count);
        for (int first = 0; first < set->train_count;
             first += SERIES_BATCH_SIZE) {
            int left = set->train_count - first;
            int count = left < SERIES_BATCH_SIZE ? left : SERIES_BATCH_SIZE;

            squared_error += train_batch(net, set->changes, 1, targets,
                                         order + first, count);
        }

        if (epoch % 5 == 0)
            printf("Epoch: %5d | Loss: %.6f\n",
                   epoch, squared_error / set->train_count);
    }

    report_accuracy(net, set, targets);

    free(targets);
    free(order);
}

/*
 * Translate an activation name from the command line.
 *
 * Purpose: parse the --activation option; exits on an unknown name.
 *
 * Parameters:
 *   name - "relu", "sigmoid" or "tanh"
 *
 * Returns: the matching activation.
 */
static Activation parse_activation(const char *name)
{
    if (strcmp(name, "relu") == 0)
        return RELU;
    if (strcmp(name, "sigmoid") == 0)
        return SIGMOID;
    if (strcmp(name, "tanh") == 0)
        return TANH;

    fprintf(stderr, "Invalid activation: %s\n", name);
    exit(EXIT_FAILURE);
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
    Activation activation = RELU;
    unsigned seed = 42;
    const char *data_path = NULL;
    const char *logic_path = NULL;
    int window = DEFAULT_WINDOW, epochs = DEFAULT_SERIES_EPOCHS;
    double train_ratio = DEFAULT_TRAIN_RATIO;
    int series_option = 0;

    for (int a = 1; a < argc; a += 2) {
        const char *name = argv[a];
        const char *value = a + 1 < argc ? argv[a + 1] : NULL;

        if (value && strcmp(name, "--activation") == 0) {
            activation = parse_activation(value);
        } else if (value && strcmp(name, "--seed") == 0) {
            seed = (unsigned)cli_number(name, value, 0, 4294967295.0);
        } else if (value && strcmp(name, "--logic") == 0) {
            logic_path = value;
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
                    "Usage: %s [--activation relu|sigmoid|tanh] [--seed N]\n"
                    "          [--logic FILE.csv]\n"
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

    if (logic_path && data_path) {
        fprintf(stderr, "Use either --logic or --data, not both\n");
        return EXIT_FAILURE;
    }

    srand(seed);
    MLP net;

    if (!data_path) {
        /* Built-in training data: the XOR logic gate */
        LogicTable table = {
            4,
            {{0, 0}, {0, 1}, {1, 0}, {1, 1}},
            {0, 1, 1, 0}
        };
        if (logic_path)
            logic_load(&table, logic_path);

        mlp_init(&net, LOGIC_INPUTS, activation);
        run_logic(&net, &table);
        return EXIT_SUCCESS;
    }

    ChangeSet set;
    change_set_load(&set, data_path, window, train_ratio);
    printf("Data: %s | %d training, %d test samples\n", data_path,
           set.train_count, set.sample_count - set.train_count);

    mlp_init(&net, window, activation);
    run_series(&net, &set, epochs);

    change_set_free(&set);
    return EXIT_SUCCESS;
}
