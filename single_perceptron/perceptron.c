/*
 * Single perceptron in plain C
 * ============================
 *
 * C counterpart of perceptron.py: a perceptron with a binary step activation,
 * trained on the AND logic gate, or on a truth table given with --logic (see
 * ../common/logic.h). A single perceptron cannot learn XOR.
 *
 *     z = w . x + b
 *     prediction = 1 if z > 0 else 0
 *     w += learning_rate * (target - prediction) * x
 *     b += learning_rate * (target - prediction)
 *
 * Build (from this folder):
 *     gcc -std=c99 -O2 -Wall -Wextra perceptron.c ../common/logic.c \
 *         -o perceptron
 *
 * Run:
 *     ./perceptron
 *     ./perceptron --logic ../data/or.csv
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/logic.h"

#define INPUT_SIZE LOGIC_INPUTS
#define LEARNING_RATE 0.1
#define MAX_EPOCHS 1000

typedef struct {
    double weights[INPUT_SIZE];
    double bias;
} Perceptron;

/*
 * Compute w . x + b.
 *
 * Purpose: first stage of the perceptron.
 *
 * Parameters:
 *   p - the perceptron
 *   x - the input values
 *
 * Returns: the weighted sum.
 */
static double weighted_sum(const Perceptron *p, const double *x)
{
    double sum = 0.0;

    for (int i = 0; i < INPUT_SIZE; i++)
        sum += p->weights[i] * x[i];
    return sum + p->bias;
}

/*
 * Binary step function.
 *
 * Purpose: turn the weighted sum into a class.
 *
 * Parameters:
 *   z - weighted sum
 *
 * Returns: 1 if z is positive, else 0.
 */
static int activation(double z)
{
    return z > 0 ? 1 : 0;
}

/*
 * Classify one input.
 *
 * Purpose: use the perceptron.
 *
 * Parameters:
 *   p - the perceptron
 *   x - the input values
 *
 * Returns: the class, 0 or 1.
 */
static int predict(const Perceptron *p, const double *x)
{
    return activation(weighted_sum(p, x));
}

/*
 * Apply the perceptron learning rule.
 *
 * Purpose: adjust weights until every row is classified correctly or
 * MAX_EPOCHS is reached.
 *
 * Parameters:
 *   p     - perceptron to train
 *   table - truth table to learn
 */
static void train(Perceptron *p, const LogicTable *table)
{
    int epoch;

    for (epoch = 1; epoch <= MAX_EPOCHS; epoch++) {
        int total_errors = 0;

        for (int s = 0; s < table->count; s++) {
            const double *x = table->inputs[s];
            int error = (int)table->targets[s] - predict(p, x);

            for (int i = 0; i < INPUT_SIZE; i++)
                p->weights[i] += LEARNING_RATE * error * x[i];
            p->bias += LEARNING_RATE * error;

            if (error != 0)
                total_errors++;
        }

        /* Stop if all samples are classified correctly. */
        if (total_errors == 0) {
            printf("Training completed at epoch %d\n", epoch);
            break;
        }
    }

    if (epoch > MAX_EPOCHS)
        printf("Maximum epochs reached.\n");

    printf("Final weights: [%g %g]\n", p->weights[0], p->weights[1]);
    printf("Final bias: %g\n", p->bias);
}

/*
 * Print a list of classes on one line.
 *
 * Purpose: show expected and predicted values.
 *
 * Parameters:
 *   title  - text before the list
 *   values - classes
 *   count  - number of classes
 */
static void print_labels(const char *title, const int *values, int count)
{
    printf("%s[", title);
    for (int s = 0; s < count; s++)
        printf("%s%d", s ? " " : "", values[s]);
    printf("]\n");
}

/*
 * Print predictions and accuracy.
 *
 * Purpose: show what was learned.
 *
 * Parameters:
 *   p     - trained perceptron
 *   table - truth table to compare with
 */
static void evaluate(const Perceptron *p, const LogicTable *table)
{
    int expected[LOGIC_MAX_ROWS], predictions[LOGIC_MAX_ROWS];
    int correct = 0;

    for (int s = 0; s < table->count; s++) {
        expected[s] = (int)table->targets[s];
        predictions[s] = predict(p, table->inputs[s]);
        correct += predictions[s] == expected[s];
    }

    printf("\nEvaluation:\n");
    print_labels("Expected:   ", expected, table->count);
    print_labels("Predicted:  ", predictions, table->count);
    printf("Accuracy:  %.2f%%\n", 100.0 * correct / table->count);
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
    /* Built-in training data: the AND logic gate */
    LogicTable table = {
        4,
        {{0, 0}, {0, 1}, {1, 0}, {1, 1}},
        {0, 0, 0, 1}
    };

    if (argc == 3 && strcmp(argv[1], "--logic") == 0) {
        logic_load(&table, argv[2]);
    } else if (argc != 1) {
        fprintf(stderr, "Usage: %s [--logic FILE.csv]\n", argv[0]);
        return EXIT_FAILURE;
    }

    Perceptron p = {{0.0}, 0.0};   /* weights and bias start at zero */

    train(&p, &table);
    evaluate(&p, &table);

    printf("\nIndividual predictions:\n");
    for (int s = 0; s < table.count; s++)
        printf("Input: [%.0f, %.0f] -> Output: %d\n",
               table.inputs[s][0], table.inputs[s][1],
               predict(&p, table.inputs[s]));

    return EXIT_SUCCESS;
}
