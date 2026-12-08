/*
 * 2-2-1 feedforward network that learns XOR, in plain C
 * =====================================================
 *
 * C counterpart of xor_2_2_1.py:
 *     2 inputs -> 2 hidden sigmoid neurons -> 1 sigmoid output
 *
 * Trained with full-batch gradient descent on a binary cross-entropy loss. It
 * learns XOR, or a truth table given with --logic (see ../common/logic.h).
 *
 * Build (from this folder):
 *     gcc -std=c99 -O2 -Wall -Wextra xor_2_2_1.c ../common/logic.c \
 *         ../common/cli.c -o xor_2_2_1 -lm
 *
 * Run:
 *     ./xor_2_2_1
 *     ./xor_2_2_1 --seed 3      (different initial weights)
 *     ./xor_2_2_1 --logic ../data/and.csv
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/cli.h"
#include "../common/logic.h"

#define INPUTS LOGIC_INPUTS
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

/*
 * Logistic sigmoid, clipped to avoid overflow.
 *
 * Purpose: activation of all neurons.
 *
 * Parameters:
 *   z - weighted sum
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
 * Draw a standard normal number (Box-Muller).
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
 * Set random weights and zero biases.
 *
 * Purpose: prepare the network before training.
 *
 * Parameters:
 *   net - network to initialize
 */
static void network_init(Network *net)
{
    memset(net, 0, sizeof(*net));

    for (int j = 0; j < HIDDEN; j++)
        for (int i = 0; i < INPUTS; i++)
            net->W1[j][i] = randn();
    for (int j = 0; j < HIDDEN; j++)
        net->W2[j] = randn();
}

/*
 * Forward propagation for one sample.
 *
 * Purpose: compute the output.
 *
 * Parameters:
 *   net - the network
 *   x   - the input values
 *   a1  - receives the hidden activations
 *
 * Returns: the output probability.
 */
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

/*
 * One full-batch gradient descent update.
 *
 * Purpose: learn from all rows once.
 *
 * Parameters:
 *   net   - network to update
 *   table - truth table to learn
 *
 * Returns: the loss measured before the update.
 */
static double train_epoch(Network *net, const LogicTable *table)
{
    const double eps = 1e-12;
    Network grad;
    double loss = 0.0;

    memset(&grad, 0, sizeof(grad));

    for (int s = 0; s < table->count; s++) {
        const double *x = table->inputs[s];
        double y = table->targets[s];
        double a1[HIDDEN];
        double a2 = forward(net, x, a1);

        /* Binary cross-entropy, clipped for numerical safety */
        double p = a2 < eps ? eps : (a2 > 1.0 - eps ? 1.0 - eps : a2);
        loss -= y * log(p) + (1.0 - y) * log(1.0 - p);

        /* Backpropagation for sigmoid output + cross-entropy */
        double dz2 = a2 - y;

        grad.b2 += dz2;
        for (int j = 0; j < HIDDEN; j++) {
            double dz1 = net->W2[j] * dz2 * a1[j] * (1.0 - a1[j]);

            grad.W2[j] += dz2 * a1[j];
            grad.b1[j] += dz1;
            for (int i = 0; i < INPUTS; i++)
                grad.W1[j][i] += dz1 * x[i];
        }
    }

    /* Gradient descent with the gradients averaged over the samples */
    for (int j = 0; j < HIDDEN; j++) {
        net->W2[j] -= LEARNING_RATE * (grad.W2[j] / table->count);
        net->b1[j] -= LEARNING_RATE * (grad.b1[j] / table->count);
        for (int i = 0; i < INPUTS; i++)
            net->W1[j][i] -= LEARNING_RATE * (grad.W1[j][i] / table->count);
    }
    net->b2 -= LEARNING_RATE * (grad.b2 / table->count);

    return loss / table->count;
}

/*
 * Train for EPOCHS epochs and print progress.
 *
 * Purpose: fit the network to the table.
 *
 * Parameters:
 *   net   - network to train
 *   table - truth table to learn
 */
static void train(Network *net, const LogicTable *table)
{
    for (int epoch = 1; epoch <= EPOCHS; epoch++) {
        double loss = train_epoch(net, table);

        if (epoch % PRINT_EVERY == 0)
            printf("Epoch %5d | loss = %.6f\n", epoch, loss);
    }
}

/*
 * Print predictions, accuracy and parameters.
 *
 * Purpose: show what was learned.
 *
 * Parameters:
 *   net   - trained network
 *   table - truth table to compare with
 *   title - heading of the result table
 */
static void print_results(const Network *net, const LogicTable *table,
                          const char *title)
{
    int correct = 0;

    printf("\n%s\n", title);
    printf("X1  X2  Target  Probability  Prediction\n");
    printf("----------------------------------------\n");

    for (int s = 0; s < table->count; s++) {
        const double *x = table->inputs[s];
        int target = (int)table->targets[s];
        double a1[HIDDEN];
        double probability = forward(net, x, a1);
        int prediction = probability >= 0.5;

        correct += prediction == target;
        printf("%d   %d     %d       %.4f         %d\n",
               (int)x[0], (int)x[1], target,
               probability, prediction);
    }

    printf("\nTraining accuracy: %.1f%%\n", 100.0 * correct / table->count);

    printf("\nLearned parameters:\n");
    printf("W1 =\n [[% .8f % .8f]\n  [% .8f % .8f]]\n",
           net->W1[0][0], net->W1[0][1], net->W1[1][0], net->W1[1][1]);
    printf("b1 =\n [[% .8f]\n  [% .8f]]\n", net->b1[0], net->b1[1]);
    printf("W2 =\n [[% .8f % .8f]]\n", net->W2[0], net->W2[1]);
    printf("b2 =\n [[% .8f]]\n", net->b2);
}

/*
 * Train on a truth table and print the results.
 *
 * Purpose: program entry point.
 *
 * Parameters:
 *   argc - number of arguments
 *   argv - the arguments
 *
 * Returns: EXIT_SUCCESS, or EXIT_FAILURE on bad input.
 */
int main(int argc, char **argv)
{
    /* The Python uses seed 7, but C's generator gives different weights for
     * the same number, and with 7 training gets stuck at 50% accuracy. */
    unsigned seed = 42;
    const char *logic_path = NULL;

    for (int a = 1; a < argc; a += 2) {
        const char *name = argv[a];
        const char *value = a + 1 < argc ? argv[a + 1] : NULL;

        if (value && strcmp(name, "--seed") == 0) {
            seed = (unsigned)cli_number(name, value, 0, 4294967295.0);
        } else if (value && strcmp(name, "--logic") == 0) {
            logic_path = value;
        } else {
            fprintf(stderr, "Usage: %s [--seed N] [--logic FILE.csv]\n",
                    argv[0]);
            return EXIT_FAILURE;
        }
    }

    /* Built-in training data: the XOR logic gate */
    LogicTable table = {
        4,
        {{0, 0}, {0, 1}, {1, 0}, {1, 1}},
        {0, 1, 1, 0}
    };
    if (logic_path)
        logic_load(&table, logic_path);

    srand(seed);

    Network net;
    network_init(&net);
    train(&net, &table);
    print_results(&net, &table, logic_path ? "Results" : "XOR results");

    return EXIT_SUCCESS;
}
