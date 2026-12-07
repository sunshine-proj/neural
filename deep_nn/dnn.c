/*
 * Deep neural network in plain C
 * ==============================
 *
 * C counterpart of dnn.py: a 2-4-6-4-2 network with ReLU hidden layers and
 * sigmoid outputs, trained with mini-batch gradient descent on a binary
 * cross-entropy loss. Output 1 learns XOR and output 2 learns AND.
 *
 * Build:
 *     gcc -std=c99 -O2 -Wall -Wextra dnn.c -o dnn -lm
 *
 * Run:
 *     ./dnn
 *     ./dnn --seed 7        (different initial weights)
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SAMPLES 4
#define INPUTS 2
#define OUTPUTS 2
#define LAYERS 4          /* number of weight layers */
#define MAX_WIDTH 6       /* largest entry in layer_sizes */
#define LEARNING_RATE 0.01
#define EPOCHS 10000
#define BATCH_SIZE 4

static const int layer_sizes[LAYERS + 1] = {INPUTS, 4, 6, 4, OUTPUTS};

typedef struct {
    /* weights[l][j][i] connects neuron i of layer l to neuron j of l + 1. */
    double weights[LAYERS][MAX_WIDTH][MAX_WIDTH];
    double biases[LAYERS][MAX_WIDTH];
} Network;

/* Values from one forward pass; a[0] is the input, a[LAYERS] the output. */
typedef struct {
    double a[LAYERS + 1][MAX_WIDTH];
    double z[LAYERS][MAX_WIDTH];
} Pass;

static double relu(double z)
{
    return z > 0.0 ? z : 0.0;
}

static double relu_derivative(double z)
{
    return z > 0.0 ? 1.0 : 0.0;
}

static double sigmoid(double z)
{
    if (z < -500.0)
        z = -500.0;
    else if (z > 500.0)
        z = 500.0;
    return 1.0 / (1.0 + exp(-z));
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

/* He initialization for the weights; biases start at zero. */
static void network_init(Network *net)
{
    memset(net, 0, sizeof(*net));

    for (int l = 0; l < LAYERS; l++) {
        int n_in = layer_sizes[l];
        double scale = sqrt(2.0 / n_in);

        for (int j = 0; j < layer_sizes[l + 1]; j++)
            for (int i = 0; i < n_in; i++)
                net->weights[l][j][i] = randn() * scale;
    }
}

/* Forward propagation for one sample. */
static void forward(const Network *net, const double *x, Pass *pass)
{
    memcpy(pass->a[0], x, INPUTS * sizeof(double));

    for (int l = 0; l < LAYERS; l++) {
        for (int j = 0; j < layer_sizes[l + 1]; j++) {
            double z = 0.0;

            for (int i = 0; i < layer_sizes[l]; i++)
                z += net->weights[l][j][i] * pass->a[l][i];
            z += net->biases[l][j];

            pass->z[l][j] = z;
            pass->a[l + 1][j] = (l < LAYERS - 1) ? relu(z) : sigmoid(z);
        }
    }
}

/* Backpropagation for one sample, adding its gradients to grad. */
static void backward(const Network *net, const Pass *pass, const double *y,
                     Network *grad)
{
    double delta[MAX_WIDTH];

    /* Output error: sigmoid and cross-entropy derivatives combined */
    for (int j = 0; j < OUTPUTS; j++)
        delta[j] = pass->a[LAYERS][j] - y[j];

    for (int l = LAYERS - 1; l >= 0; l--) {
        for (int j = 0; j < layer_sizes[l + 1]; j++) {
            for (int i = 0; i < layer_sizes[l]; i++)
                grad->weights[l][j][i] += delta[j] * pass->a[l][i];
            grad->biases[l][j] += delta[j];
        }

        /* Propagate the error to the previous hidden layer. */
        if (l > 0) {
            double previous[MAX_WIDTH];

            for (int i = 0; i < layer_sizes[l]; i++) {
                double sum = 0.0;

                for (int j = 0; j < layer_sizes[l + 1]; j++)
                    sum += net->weights[l][j][i] * delta[j];
                previous[i] = sum * relu_derivative(pass->z[l - 1][i]);
            }
            memcpy(delta, previous, layer_sizes[l] * sizeof(double));
        }
    }
}

/* Gradient descent using the gradients averaged over the batch. */
static void update_parameters(Network *net, const Network *grad,
                              int batch_size)
{
    for (int l = 0; l < LAYERS; l++) {
        for (int j = 0; j < layer_sizes[l + 1]; j++) {
            for (int i = 0; i < layer_sizes[l]; i++)
                net->weights[l][j][i] -=
                    LEARNING_RATE * (grad->weights[l][j][i] / batch_size);
            net->biases[l][j] -=
                LEARNING_RATE * (grad->biases[l][j] / batch_size);
        }
    }
}

static void train_batch(Network *net, double X[][INPUTS],
                        double Y[][OUTPUTS], const int *indices, int count)
{
    Network grad;
    Pass pass;

    memset(&grad, 0, sizeof(grad));
    for (int s = 0; s < count; s++) {
        forward(net, X[indices[s]], &pass);
        backward(net, &pass, Y[indices[s]], &grad);
    }
    update_parameters(net, &grad, count);
}

/* Binary cross-entropy averaged over all samples and outputs. */
static double calculate_loss(const Network *net, double X[][INPUTS],
                             double Y[][OUTPUTS])
{
    const double epsilon = 1e-12;
    double total = 0.0;
    Pass pass;

    for (int s = 0; s < SAMPLES; s++) {
        forward(net, X[s], &pass);

        for (int j = 0; j < OUTPUTS; j++) {
            double p = pass.a[LAYERS][j];

            if (p < epsilon)
                p = epsilon;
            else if (p > 1.0 - epsilon)
                p = 1.0 - epsilon;
            total += Y[s][j] * log(p) + (1.0 - Y[s][j]) * log(1.0 - p);
        }
    }
    return -total / (SAMPLES * OUTPUTS);
}

static void shuffle(int *values, int count)
{
    for (int i = count - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        int tmp = values[i];
        values[i] = values[j];
        values[j] = tmp;
    }
}

static void train(Network *net, double X[][INPUTS], double Y[][OUTPUTS])
{
    for (int epoch = 0; epoch < EPOCHS; epoch++) {
        int indices[SAMPLES];

        for (int s = 0; s < SAMPLES; s++)
            indices[s] = s;
        shuffle(indices, SAMPLES);

        for (int start = 0; start < SAMPLES; start += BATCH_SIZE) {
            int left = SAMPLES - start;

            train_batch(net, X, Y, indices + start,
                        left < BATCH_SIZE ? left : BATCH_SIZE);
        }

        if (epoch % 500 == 0)
            printf("Epoch: %5d | Loss: %.6f\n",
                   epoch, calculate_loss(net, X, Y));
    }
    printf("Training completed.\n");
}

/* Print accuracy over all outputs, then each prediction. */
static void evaluate(const Network *net, double X[][INPUTS],
                     double Y[][OUTPUTS])
{
    double predictions[SAMPLES][OUTPUTS];
    int correct = 0;
    Pass pass;

    for (int s = 0; s < SAMPLES; s++) {
        forward(net, X[s], &pass);

        for (int j = 0; j < OUTPUTS; j++) {
            predictions[s][j] = pass.a[LAYERS][j];
            correct += (predictions[s][j] >= 0.5) == (Y[s][j] >= 0.5);
        }
    }

    printf("\nAccuracy: %.1f %%\n", 100.0 * correct / (SAMPLES * OUTPUTS));

    printf("\nPredictions:\n");
    for (int s = 0; s < SAMPLES; s++)
        printf("Input: [%.0f %.0f] | Expected: [%.0f %.0f] | "
               "Predicted: [%.4f %.4f] | Class: [%d %d]\n",
               X[s][0], X[s][1], Y[s][0], Y[s][1],
               predictions[s][0], predictions[s][1],
               predictions[s][0] >= 0.5, predictions[s][1] >= 0.5);
}

int main(int argc, char **argv)
{
    unsigned seed = 42;

    if (argc != 1) {
        char *end = NULL;

        if (argc == 3 && strcmp(argv[1], "--seed") == 0 && argv[2][0])
            seed = (unsigned)strtoul(argv[2], &end, 10);

        if (!end || *end) {
            fprintf(stderr, "Usage: %s [--seed N]\n", argv[0]);
            return EXIT_FAILURE;
        }
    }

    /* One sample per row: inputs, then targets (XOR, AND) */
    double X[SAMPLES][INPUTS] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    double Y[SAMPLES][OUTPUTS] = {{0, 0}, {1, 0}, {1, 0}, {0, 1}};

    srand(seed);

    Network net;
    network_init(&net);
    train(&net, X, Y);
    evaluate(&net, X, Y);

    return EXIT_SUCCESS;
}
