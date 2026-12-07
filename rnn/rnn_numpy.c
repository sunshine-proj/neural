/*
 * Vanilla RNN in plain C
 * ======================
 *
 * C counterpart of rnn_numpy.py:
 *     input -> tanh recurrent hidden state -> linear output
 *
 *     h_t = tanh(W_xh x_t + W_hh h_{t-1} + b_h)
 *     y_t = W_hy h_t + b_y
 *
 * It is trained to predict the next value in a synthetic time series, using
 * Backpropagation Through Time, gradient clipping and plain gradient descent.
 *
 * Build:
 *     gcc -std=c99 -O2 -Wall -Wextra rnn_numpy.c -o rnn_numpy -lm
 *
 * Run:
 *     ./rnn_numpy
 *     ./rnn_numpy --csv predictions.csv    (save test predictions for plotting)
 *     ./rnn_numpy --grad-check             (compare BPTT with numerical gradients)
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define POINTS 1200
#define TRAIN_POINTS 960          /* first 80% of the series */
#define WINDOW 20
#define TRAIN_WINDOWS (TRAIN_POINTS - WINDOW)

#define HIDDEN 24
#define EPOCHS 25
#define LEARNING_RATE 0.005
#define CLIP_NORM 1.0

/* Input and output are single values. All parameters live in one array so
 * that clipping and the update are simple loops. */
#define PARAM_COUNT (HIDDEN + HIDDEN * HIDDEN + HIDDEN + HIDDEN + 1)
#define W_XH(p) (p)                         /* [HIDDEN] */
#define W_HH(p) (W_XH(p) + HIDDEN)          /* [HIDDEN][HIDDEN], row major */
#define W_HY(p) (W_HH(p) + HIDDEN * HIDDEN) /* [HIDDEN] */
#define B_H(p)  (W_HY(p) + HIDDEN)          /* [HIDDEN] */
#define B_Y(p)  (B_H(p) + HIDDEN)           /* [1] */

typedef struct {
    double params[PARAM_COUNT];
    double grads[PARAM_COUNT];

    /* Saved by the forward pass for BPTT. h[0] is the zero initial state and
     * h[t + 1] is the state after input t. */
    double h[WINDOW + 1][HIDDEN];
    double y[WINDOW];
} RNN;

/* Uniform value in (0, 1). */
static double uniform(void)
{
    return (rand() + 1.0) / (RAND_MAX + 2.0);
}

/* Normally distributed value (Box-Muller transform). */
static double normal(double stddev)
{
    const double two_pi = 6.283185307179586;
    double radius = sqrt(-2.0 * log(uniform()));

    return stddev * radius * cos(two_pi * uniform());
}

static void rnn_init(RNN *rnn, unsigned seed)
{
    memset(rnn, 0, sizeof(*rnn));   /* biases start at zero */
    srand(seed);

    /* Xavier-style initialization, with the same scales as the Python. */
    for (int i = 0; i < HIDDEN; i++)
        W_XH(rnn->params)[i] = normal(1.0);
    for (int i = 0; i < HIDDEN * HIDDEN; i++)
        W_HH(rnn->params)[i] = normal(sqrt(1.0 / HIDDEN));
    for (int i = 0; i < HIDDEN; i++)
        W_HY(rnn->params)[i] = normal(sqrt(1.0 / HIDDEN));
}

/* Process WINDOW inputs, filling rnn->h and rnn->y. */
static void rnn_forward(RNN *rnn, const double *x)
{
    const double *p = rnn->params;

    for (int t = 0; t < WINDOW; t++) {
        const double *h_previous = rnn->h[t];
        double *h = rnn->h[t + 1];
        double y = B_Y(p)[0];

        for (int i = 0; i < HIDDEN; i++) {
            double z = W_XH(p)[i] * x[t] + B_H(p)[i];

            for (int j = 0; j < HIDDEN; j++)
                z += W_HH(p)[i * HIDDEN + j] * h_previous[j];

            h[i] = tanh(z);
            y += W_HY(p)[i] * h[i];
        }
        rnn->y[t] = y;
    }
}

/* Mean squared error of the most recent forward pass. */
static double rnn_loss(const RNN *rnn, const double *targets)
{
    double total = 0.0;

    for (int t = 0; t < WINDOW; t++) {
        double error = rnn->y[t] - targets[t];
        total += error * error;
    }
    return total / WINDOW;
}

/* Forward pass plus Backpropagation Through Time. Fills rnn->grads and
 * returns the loss. */
static double rnn_gradients(RNN *rnn, const double *x, const double *targets)
{
    const double *p = rnn->params;
    double *g = rnn->grads;
    double dh_next[HIDDEN] = {0.0};

    rnn_forward(rnn, x);
    memset(g, 0, sizeof(rnn->grads));

    for (int t = WINDOW - 1; t >= 0; t--) {
        const double *h_previous = rnn->h[t];
        const double *h = rnn->h[t + 1];
        double dy = (2.0 / WINDOW) * (rnn->y[t] - targets[t]);
        double dz[HIDDEN];

        B_Y(g)[0] += dy;

        for (int i = 0; i < HIDDEN; i++) {
            double dh = W_HY(p)[i] * dy + dh_next[i];

            dz[i] = dh * (1.0 - h[i] * h[i]);   /* derivative of tanh */

            W_HY(g)[i] += dy * h[i];
            W_XH(g)[i] += dz[i] * x[t];
            B_H(g)[i] += dz[i];

            for (int j = 0; j < HIDDEN; j++)
                W_HH(g)[i * HIDDEN + j] += dz[i] * h_previous[j];
        }

        /* dh_next = W_hh^T dz */
        for (int j = 0; j < HIDDEN; j++) {
            dh_next[j] = 0.0;
            for (int i = 0; i < HIDDEN; i++)
                dh_next[j] += W_HH(p)[i * HIDDEN + j] * dz[i];
        }
    }

    return rnn_loss(rnn, targets);
}

/* One training update on a single window. */
static double rnn_train_sequence(RNN *rnn, const double *x,
                                 const double *targets)
{
    double loss = rnn_gradients(rnn, x, targets);

    /* Global gradient clipping helps prevent exploding gradients. */
    double sum = 0.0;
    for (int i = 0; i < PARAM_COUNT; i++)
        sum += rnn->grads[i] * rnn->grads[i];

    double norm = sqrt(sum);
    double scale = norm > CLIP_NORM ? CLIP_NORM / (norm + 1e-12) : 1.0;

    for (int i = 0; i < PARAM_COUNT; i++)
        rnn->params[i] -= LEARNING_RATE * scale * rnn->grads[i];

    return loss;
}

/* Build the normalized series and report the mean and std used. */
static void make_dataset(double *series, double *mean, double *std)
{
    double sum = 0.0, squares = 0.0;

    for (int i = 0; i < POINTS; i++) {
        double t = 80.0 * i / (POINTS - 1);

        series[i] = sin(t) + 0.35 * sin(0.23 * t) + 0.10 * sin(2.7 * t);
        sum += series[i];
    }
    *mean = sum / POINTS;

    for (int i = 0; i < POINTS; i++)
        squares += (series[i] - *mean) * (series[i] - *mean);
    *std = sqrt(squares / POINTS);

    for (int i = 0; i < POINTS; i++)
        series[i] = (series[i] - *mean) / *std;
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

static void train(RNN *rnn, const double *series)
{
    int order[TRAIN_WINDOWS];

    srand(42);

    for (int epoch = 1; epoch <= EPOCHS; epoch++) {
        double total = 0.0;

        for (int i = 0; i < TRAIN_WINDOWS; i++)
            order[i] = i;
        shuffle(order, TRAIN_WINDOWS);

        for (int i = 0; i < TRAIN_WINDOWS; i++) {
            const double *x = series + order[i];

            /* The target window is the input window shifted by one step. */
            total += rnn_train_sequence(rnn, x, x + 1);
        }

        printf("Epoch %02d/%d - mean training loss: %.6f\n",
               epoch, EPOCHS, total / TRAIN_WINDOWS);
    }
}

/* One-step-ahead prediction over the test part, in the original scale. */
static int evaluate(RNN *rnn, const double *series, double mean, double std,
                    const char *csv_path)
{
    /* As in the Python, the first test target is index TRAIN_POINTS - 1. */
    const int first = TRAIN_POINTS - 1;
    FILE *csv = NULL;
    double total = 0.0;

    if (csv_path) {
        csv = fopen(csv_path, "w");
        if (!csv) {
            perror(csv_path);
            return 0;
        }
        fprintf(csv, "step,actual,prediction\n");
    }

    for (int target = first; target < POINTS; target++) {
        rnn_forward(rnn, series + target - WINDOW);

        double predicted = rnn->y[WINDOW - 1] * std + mean;
        double actual = series[target] * std + mean;

        total += (predicted - actual) * (predicted - actual);
        if (csv)
            fprintf(csv, "%d,%.8f,%.8f\n", target - first, actual, predicted);
    }

    printf("\nTest one-step-ahead MSE (original scale): %.6f\n",
           total / (POINTS - first));

    if (csv) {
        int failed = ferror(csv);

        if (fclose(csv) != 0 || failed) {
            fprintf(stderr, "Could not write %s\n", csv_path);
            return 0;
        }
        printf("Predictions saved to %s\n", csv_path);
    }
    return 1;
}

/* Compare every BPTT gradient with a central finite difference. */
static int gradient_check(RNN *rnn, const double *series)
{
    const double eps = 1e-5;
    double analytic[PARAM_COUNT];
    double worst = 0.0;

    rnn_gradients(rnn, series, series + 1);
    memcpy(analytic, rnn->grads, sizeof(analytic));

    for (int i = 0; i < PARAM_COUNT; i++) {
        double saved = rnn->params[i];

        rnn->params[i] = saved + eps;
        rnn_forward(rnn, series);
        double plus = rnn_loss(rnn, series + 1);

        rnn->params[i] = saved - eps;
        rnn_forward(rnn, series);
        double minus = rnn_loss(rnn, series + 1);

        rnn->params[i] = saved;

        double numeric = (plus - minus) / (2.0 * eps);
        double scale = fabs(numeric) + fabs(analytic[i]);
        double diff = fabs(numeric - analytic[i]) / (scale > 1e-4 ? scale : 1e-4);
        if (diff > worst)
            worst = diff;
    }

    int passed = worst < 1e-5;
    printf("Gradient check over %d parameters: max relative error %.3e (%s)\n",
           PARAM_COUNT, worst, passed ? "PASS" : "FAIL");
    return passed;
}

int main(int argc, char **argv)
{
    const char *csv_path = NULL;
    int check_only = 0;

    for (int a = 1; a < argc; a++) {
        if (strcmp(argv[a], "--grad-check") == 0) {
            check_only = 1;
        } else if (strcmp(argv[a], "--csv") == 0 && a + 1 < argc) {
            csv_path = argv[++a];
        } else {
            fprintf(stderr, "Usage: %s [--csv FILE] [--grad-check]\n", argv[0]);
            return EXIT_FAILURE;
        }
    }

    double series[POINTS];
    double mean, std;
    make_dataset(series, &mean, &std);

    RNN rnn;
    rnn_init(&rnn, 7);

    if (check_only)
        return gradient_check(&rnn, series) ? EXIT_SUCCESS : EXIT_FAILURE;

    train(&rnn, series);
    return evaluate(&rnn, series, mean, std, csv_path) ? EXIT_SUCCESS
                                                       : EXIT_FAILURE;
}
