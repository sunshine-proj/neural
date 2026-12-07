/*
 * Single perceptron in plain C
 * ============================
 *
 * C counterpart of perceptron.py: a perceptron with a binary step activation,
 * trained on the AND logic gate.
 *
 *     z = w . x + b
 *     prediction = 1 if z > 0 else 0
 *     w += learning_rate * (target - prediction) * x
 *     b += learning_rate * (target - prediction)
 *
 * Build:
 *     gcc -std=c99 -O2 -Wall -Wextra perceptron.c -o perceptron
 *
 * Run:
 *     ./perceptron
 */

#include <stdio.h>

#define INPUT_SIZE 2
#define SAMPLE_COUNT 4
#define LEARNING_RATE 0.1
#define MAX_EPOCHS 1000

typedef struct {
    double weights[INPUT_SIZE];
    double bias;
} Perceptron;

/* 1. Weighted sum */
static double weighted_sum(const Perceptron *p, const int *x)
{
    double sum = 0.0;

    for (int i = 0; i < INPUT_SIZE; i++)
        sum += p->weights[i] * x[i];
    return sum + p->bias;
}

/* 2. Activation function (binary step) */
static int activation(double z)
{
    return z > 0 ? 1 : 0;
}

/* 3. Prediction */
static int predict(const Perceptron *p, const int *x)
{
    return activation(weighted_sum(p, x));
}

/* 4. Training algorithm */
static void train(Perceptron *p, int X[][INPUT_SIZE], const int *y)
{
    int epoch;

    for (epoch = 1; epoch <= MAX_EPOCHS; epoch++) {
        int total_errors = 0;

        for (int s = 0; s < SAMPLE_COUNT; s++) {
            int error = y[s] - predict(p, X[s]);

            for (int i = 0; i < INPUT_SIZE; i++)
                p->weights[i] += LEARNING_RATE * error * X[s][i];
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

static void print_labels(const char *title, const int *values)
{
    printf("%s[", title);
    for (int s = 0; s < SAMPLE_COUNT; s++)
        printf("%s%d", s ? " " : "", values[s]);
    printf("]\n");
}

/* 5. Evaluation */
static void evaluate(const Perceptron *p, int X[][INPUT_SIZE], const int *y)
{
    int predictions[SAMPLE_COUNT];
    int correct = 0;

    for (int s = 0; s < SAMPLE_COUNT; s++) {
        predictions[s] = predict(p, X[s]);
        correct += predictions[s] == y[s];
    }

    printf("\nEvaluation:\n");
    print_labels("Expected:   ", y);
    print_labels("Predicted:  ", predictions);
    printf("Accuracy:  %.2f%%\n", 100.0 * correct / SAMPLE_COUNT);
}

int main(void)
{
    /* Training dataset: AND logic gate */
    int X[SAMPLE_COUNT][INPUT_SIZE] = {
        {0, 0},
        {0, 1},
        {1, 0},
        {1, 1}
    };
    const int y[SAMPLE_COUNT] = {0, 0, 0, 1};

    Perceptron p = {{0.0}, 0.0};   /* weights and bias start at zero */

    train(&p, X, y);
    evaluate(&p, X, y);

    printf("\nIndividual predictions:\n");
    for (int s = 0; s < SAMPLE_COUNT; s++)
        printf("Input: [%d, %d] -> Output: %d\n",
               X[s][0], X[s][1], predict(&p, X[s]));

    return 0;
}
