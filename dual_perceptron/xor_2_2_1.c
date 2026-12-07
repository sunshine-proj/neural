/*
 * 2-2-1 feedforward network that learns XOR, in plain C
 * =====================================================
 *
 * C counterpart of xor_2_2_1.py:
 *     2 inputs -> 2 hidden sigmoid neurons -> 1 sigmoid output
 *
 * Trained with full-batch gradient descent on a binary cross-entropy loss.
 *
 * Build:
 *     gcc -std=c99 -O2 -Wall -Wextra xor_2_2_1.c -o xor_2_2_1 -lm
 *
 * Run:
 *     ./xor_2_2_1
 *     ./xor_2_2_1 --seed 3      (different initial weights)
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SAMPLES 4
#define INPUTS 2
#define HIDDEN 2
#define LEARNING_RATE 1.0
#define EPOCHS 30000
#define PRINT_EVERY 5000

typedef struct {
    double W1[HIDDEN][INPUTS];   /* input -> hidden */
    double b1[HIDDEN];
    double W2[HIDDEN];           /* hidden -> output */
    double b2;
} Network;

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

/* Normally distributed weights, zero biases. */
static void network_init(Network *net)
{
    memset(net, 0, sizeof(*net));

    for (int j = 0; j < HIDDEN; j++)
        for (int i = 0; i < INPUTS; i++)
            net->W1[j][i] = randn();
    for (int j = 0; j < HIDDEN; j++)
        net->W2[j] = randn();
}

/* Return the output for one sample and store the hidden activations. */
static double forward(const Network *net, const double *x, double *a1)
{
    double z2 = 0.0;

    for (int j = 0; j < HIDDEN; j++) {
        double z1 = 0.0;

        for (int i = 0; i < INPUTS; i++)
            z1 += net->W1[j][i] * x[i];
        a1[j] = sigmoid(z1 + net->b1[j]);
        z2 += net->W2[j] * a1[j];
    }
    return sigmoid(z2 + net->b2);
}

/* One full-batch update. Returns the loss measured before the update. */
static double train_epoch(Network *net, double X[SAMPLES][INPUTS],
                          const double *y)
{
    const double eps = 1e-12;
    Network grad;
    double loss = 0.0;

    memset(&grad, 0, sizeof(grad));

    for (int s = 0; s < SAMPLES; s++) {
        double a1[HIDDEN];
        double a2 = forward(net, X[s], a1);

        /* Binary cross-entropy, clipped for numerical safety */
        double p = a2 < eps ? eps : (a2 > 1.0 - eps ? 1.0 - eps : a2);
        loss -= y[s] * log(p) + (1.0 - y[s]) * log(1.0 - p);

        /* Backpropagation for sigmoid output + cross-entropy */
        double dz2 = a2 - y[s];

        grad.b2 += dz2;
        for (int j = 0; j < HIDDEN; j++) {
            double dz1 = net->W2[j] * dz2 * a1[j] * (1.0 - a1[j]);

            grad.W2[j] += dz2 * a1[j];
            grad.b1[j] += dz1;
            for (int i = 0; i < INPUTS; i++)
                grad.W1[j][i] += dz1 * X[s][i];
        }
    }

    /* Gradient descent with the gradients averaged over the samples */
    for (int j = 0; j < HIDDEN; j++) {
        net->W2[j] -= LEARNING_RATE * (grad.W2[j] / SAMPLES);
        net->b1[j] -= LEARNING_RATE * (grad.b1[j] / SAMPLES);
        for (int i = 0; i < INPUTS; i++)
            net->W1[j][i] -= LEARNING_RATE * (grad.W1[j][i] / SAMPLES);
    }
    net->b2 -= LEARNING_RATE * (grad.b2 / SAMPLES);

    return loss / SAMPLES;
}

static void train(Network *net, double X[SAMPLES][INPUTS], const double *y)
{
    for (int epoch = 1; epoch <= EPOCHS; epoch++) {
        double loss = train_epoch(net, X, y);

        if (epoch % PRINT_EVERY == 0)
            printf("Epoch %5d | loss = %.6f\n", epoch, loss);
    }
}

static void print_results(const Network *net, double X[SAMPLES][INPUTS],
                          const double *y)
{
    int correct = 0;

    printf("\nXOR results\n");
    printf("X1  X2  Target  Probability  Prediction\n");
    printf("----------------------------------------\n");

    for (int s = 0; s < SAMPLES; s++) {
        double a1[HIDDEN];
        double probability = forward(net, X[s], a1);
        int prediction = probability >= 0.5;

        correct += prediction == (int)y[s];
        printf("%d   %d     %d       %.4f         %d\n",
               (int)X[s][0], (int)X[s][1], (int)y[s],
               probability, prediction);
    }

    printf("\nTraining accuracy: %.1f%%\n", 100.0 * correct / SAMPLES);

    printf("\nLearned parameters:\n");
    printf("W1 =\n [[% .8f % .8f]\n  [% .8f % .8f]]\n",
           net->W1[0][0], net->W1[0][1], net->W1[1][0], net->W1[1][1]);
    printf("b1 =\n [[% .8f]\n  [% .8f]]\n", net->b1[0], net->b1[1]);
    printf("W2 =\n [[% .8f % .8f]]\n", net->W2[0], net->W2[1]);
    printf("b2 =\n [[% .8f]]\n", net->b2);
}

int main(int argc, char **argv)
{
    /* The Python uses seed 7, but C's generator gives different weights for
     * the same number, and with 7 training gets stuck at 50% accuracy. */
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

    /* One sample per row, with its XOR target */
    double X[SAMPLES][INPUTS] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    const double y[SAMPLES] = {0, 1, 1, 0};

    srand(seed);

    Network net;
    network_init(&net);
    train(&net, X, y);
    print_results(&net, X, y);

    return EXIT_SUCCESS;
}
