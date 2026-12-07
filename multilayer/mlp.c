/*
 * Multilayer perceptron in plain C
 * ================================
 *
 * C counterpart of mlp.py: a 2-4-3-1 network trained on XOR with full-batch
 * gradient descent and a mean squared error loss. Hidden layers use the
 * selected activation; the output layer is always sigmoid.
 *
 * Build:
 *     gcc -std=c99 -O2 -Wall -Wextra mlp.c -o mlp -lm
 *
 * Run:
 *     ./mlp
 *     ./mlp --activation tanh          (relu, sigmoid or tanh)
 *     ./mlp --seed 7                   (different initial weights)
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SAMPLES 4
#define LAYERS 3          /* number of weight layers */
#define MAX_WIDTH 4       /* largest entry in layer_sizes */
#define LEARNING_RATE 0.1
#define EPOCHS 10000

/* 2 inputs, hidden layers of 4 and 3 neurons, 1 output */
static const int layer_sizes[LAYERS + 1] = {2, 4, 3, 1};

typedef enum { RELU, SIGMOID, TANH } Activation;

typedef struct {
    Activation activation;

    /* weights[l][i][j] connects neuron i of layer l to neuron j of l + 1. */
    double weights[LAYERS][MAX_WIDTH][MAX_WIDTH];
    double biases[LAYERS][MAX_WIDTH];

    /* Saved by the forward pass for backpropagation. */
    double a[LAYERS + 1][SAMPLES][MAX_WIDTH];   /* activations; a[0] = input */
    double z[LAYERS][SAMPLES][MAX_WIDTH];       /* weighted sums */
} MLP;

static double sigmoid(double z)
{
    if (z < -500.0)
        z = -500.0;
    else if (z > 500.0)
        z = 500.0;
    return 1.0 / (1.0 + exp(-z));
}

static double activate(Activation activation, double z)
{
    switch (activation) {
    case RELU:    return z > 0.0 ? z : 0.0;
    case SIGMOID: return sigmoid(z);
    default:      return tanh(z);
    }
}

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

/* Uniform value in (0, 1). */
static double uniform(void)
{
    return (rand() + 1.0) / (RAND_MAX + 2.0);
}

/* Standard normal value (Box-Muller transform). */
static double randn(void)
{
    const double two_pi = 6.283185307179586;
    double radius = sqrt(-2.0 * log(uniform()));

    return radius * cos(two_pi * uniform());
}

static void mlp_init(MLP *net, Activation activation)
{
    memset(net, 0, sizeof(*net));   /* biases start at zero */
    net->activation = activation;

    for (int l = 0; l < LAYERS; l++) {
        int n_in = layer_sizes[l];
        int n_out = layer_sizes[l + 1];

        /* He initialization for ReLU */
        double scale = sqrt((activation == RELU ? 2.0 : 1.0) / n_in);

        for (int i = 0; i < n_in; i++)
            for (int j = 0; j < n_out; j++)
                net->weights[l][i][j] = randn() * scale;
    }
}

/* Forward propagation for the whole batch. Output is in a[LAYERS]. */
static void forward(MLP *net, double X[SAMPLES][MAX_WIDTH])
{
    memcpy(net->a[0], X, sizeof(net->a[0]));

    for (int l = 0; l < LAYERS; l++) {
        for (int s = 0; s < SAMPLES; s++) {
            for (int j = 0; j < layer_sizes[l + 1]; j++) {
                double z = 0.0;

                for (int i = 0; i < layer_sizes[l]; i++)
                    z += net->a[l][s][i] * net->weights[l][i][j];
                z += net->biases[l][j];

                net->z[l][s][j] = z;
                net->a[l + 1][s][j] = (l == LAYERS - 1)
                    ? sigmoid(z)
                    : activate(net->activation, z);
            }
        }
    }
}

/* Mean squared error of the most recent forward pass. */
static double loss(const MLP *net, const double *y)
{
    double total = 0.0;

    for (int s = 0; s < SAMPLES; s++) {
        double error = y[s] - net->a[LAYERS][s][0];
        total += error * error;
    }
    return total / SAMPLES;
}

/* Backpropagation followed by a gradient descent update. */
static void backward(MLP *net, const double *y)
{
    double grad_w[LAYERS][MAX_WIDTH][MAX_WIDTH] = {{{0.0}}};
    double grad_b[LAYERS][MAX_WIDTH] = {{0.0}};
    double delta[SAMPLES][MAX_WIDTH] = {{0.0}};

    /* Output layer: MSE derivative times sigmoid derivative */
    for (int s = 0; s < SAMPLES; s++) {
        double y_pred = net->a[LAYERS][s][0];

        delta[s][0] = (2.0 / SAMPLES) * (y_pred - y[s])
                    * (y_pred * (1.0 - y_pred));
    }

    /* Backpropagate through the layers */
    for (int l = LAYERS - 1; l >= 0; l--) {
        for (int s = 0; s < SAMPLES; s++) {
            for (int j = 0; j < layer_sizes[l + 1]; j++) {
                for (int i = 0; i < layer_sizes[l]; i++)
                    grad_w[l][i][j] += net->a[l][s][i] * delta[s][j];
                grad_b[l][j] += delta[s][j];
            }
        }

        if (l == 0)
            break;

        for (int s = 0; s < SAMPLES; s++) {
            double previous[MAX_WIDTH] = {0.0};

            for (int i = 0; i < layer_sizes[l]; i++) {
                for (int j = 0; j < layer_sizes[l + 1]; j++)
                    previous[i] += delta[s][j] * net->weights[l][i][j];
                previous[i] *= activate_derivative(net->activation,
                                                   net->z[l - 1][s][i]);
            }
            memcpy(delta[s], previous, sizeof(previous));
        }
    }

    /* Update weights and biases */
    for (int l = 0; l < LAYERS; l++) {
        for (int j = 0; j < layer_sizes[l + 1]; j++) {
            for (int i = 0; i < layer_sizes[l]; i++)
                net->weights[l][i][j] -= LEARNING_RATE * grad_w[l][i][j];
            net->biases[l][j] -= LEARNING_RATE * grad_b[l][j];
        }
    }
}

static void train(MLP *net, double X[SAMPLES][MAX_WIDTH], const double *y)
{
    for (int epoch = 0; epoch < EPOCHS; epoch++) {
        forward(net, X);
        double error = loss(net, y);
        backward(net, y);

        if (epoch % 1000 == 0)
            printf("Epoch: %5d | Loss: %.6f\n", epoch, error);
    }
}

int main(int argc, char **argv)
{
    Activation activation = RELU;
    unsigned seed = 42;

    for (int a = 1; a < argc; a += 2) {
        const char *value = a + 1 < argc ? argv[a + 1] : "";
        char *end;

        if (strcmp(argv[a], "--activation") == 0 && !strcmp(value, "relu")) {
            activation = RELU;
        } else if (strcmp(argv[a], "--activation") == 0
                   && !strcmp(value, "sigmoid")) {
            activation = SIGMOID;
        } else if (strcmp(argv[a], "--activation") == 0
                   && !strcmp(value, "tanh")) {
            activation = TANH;
        } else if (strcmp(argv[a], "--seed") == 0 && *value
                   && (seed = (unsigned)strtoul(value, &end, 10), !*end)) {
            continue;
        } else {
            fprintf(stderr,
                    "Usage: %s [--activation relu|sigmoid|tanh] [--seed N]\n",
                    argv[0]);
            return EXIT_FAILURE;
        }
    }

    /* XOR dataset */
    double X[SAMPLES][MAX_WIDTH] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    const double y[SAMPLES] = {0, 1, 1, 0};

    srand(seed);

    MLP net;
    mlp_init(&net, activation);
    train(&net, X, y);

    forward(&net, X);

    printf("\nPredictions:\n");
    for (int s = 0; s < SAMPLES; s++)
        printf("Input: [%.0f. %.0f.] Expected: %.1f Predicted: %.4f\n",
               X[s][0], X[s][1], y[s], net.a[LAYERS][s][0]);

    printf("\nClassification:\n");
    for (int s = 0; s < SAMPLES; s++)
        printf("%s[%d]%s\n", s == 0 ? "[" : " ",
               net.a[LAYERS][s][0] >= 0.5,
               s == SAMPLES - 1 ? "]" : "");

    return EXIT_SUCCESS;
}
