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
 * The learned parameters and predictions are saved in ../results (see
 * ../common/results.h). --predict runs the model on new data, and --load uses
 * saved parameters instead of training. With --history FILE, training is also
 * recorded for the viewer in ../viewer (see ../common/history.h);
 * --history-every N sets the interval in epochs.
 *
 * Build (from this folder):
 *     gcc -std=c99 -O2 -Wall -Wextra xor_2_2_1.c ../common/logic.c \
 *         ../common/results.c ../common/cli.c ../common/history.c \
 *         -o xor_2_2_1 -lm
 *
 * Run:
 *     ./xor_2_2_1
 *     ./xor_2_2_1 --seed 3      (different initial weights)
 *     ./xor_2_2_1 --logic ../data/and.csv
 *     ./xor_2_2_1 --history ../results/xor_2_2_1_history.jsonl
 *     ./xor_2_2_1 --load ../results/xor_2_2_1_c_xor_params.txt \
 *         --predict ../data/xor_test.csv
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/cli.h"
#include "../common/history.h"
#include "../common/logic.h"
#include "../common/results.h"

#define INPUTS LOGIC_INPUTS
#define HIDDEN 2
#define LEARNING_RATE 1.0
#define EPOCHS 30000
#define PRINT_EVERY 5000
/* About 100 snapshots per run. */
#define DEFAULT_HISTORY_EVERY 300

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
 * Write a snapshot of the network to the history file, if one is due.
 *
 * Purpose: let the viewer replay training. The loss and accuracy are
 * measured on the truth table with the weights being saved.
 *
 * Parameters:
 *   history - history to write to, possibly disabled
 *   net     - network to record
 *   epoch   - number of epochs trained so far
 *   table   - truth table being learned
 */
static void record_history(const History *history, const Network *net,
                           int epoch, const LogicTable *table)
{
    const double eps = 1e-12;
    FILE *file = history->file;
    double outputs[LOGIC_MAX_ROWS];
    double loss = 0.0;
    int correct = 0;

    if (!history_wanted(history, epoch, EPOCHS))
        return;

    for (int s = 0; s < table->count; s++) {
        double y = table->targets[s];
        double a1[HIDDEN];
        double p = forward(net, table->inputs[s], a1);
        double clipped = p < eps ? eps : (p > 1.0 - eps ? 1.0 - eps : p);

        loss -= y * log(clipped) + (1.0 - y) * log(1.0 - clipped);
        correct += (p >= 0.5) == (y >= 0.5);
        outputs[s] = p;
    }

    history_begin_snapshot(history, epoch, loss / table->count,
                           (double)correct / table->count);
    /* The viewer wants weights[l][i][j] from neuron i to neuron j, which is
     * the transpose of W1[j][i]. */
    history_write_transpose(file, &net->W1[0][0], HIDDEN, INPUTS, INPUTS);
    fputc(',', file);
    history_write_transpose(file, net->W2, 1, HIDDEN, HIDDEN);
    fputs("],\"biases\":[", file);
    history_write_numbers(file, net->b1, HIDDEN);
    fputs(",[", file);
    history_write_number(file, net->b2);
    fputs("]],\"outputs\":", file);
    history_write_numbers(file, outputs, table->count);
    fputs("}\n", file);
}

/*
 * Train for EPOCHS epochs and print progress.
 *
 * Purpose: fit the network to the table.
 *
 * Parameters:
 *   net     - network to train
 *   table   - truth table to learn
 *   history - where to record training, possibly disabled
 */
static void train(Network *net, const LogicTable *table, History *history)
{
    static const int layers[] = {INPUTS, HIDDEN, 1};
    HistoryRows rows = {table->count, 1, &table->inputs[0][0],
                        table->targets};

    history_write_header(history, &(HistoryHeader){
        .network = "xor_2_2_1", .task = "logic", .activation = "sigmoid",
        .epochs = EPOCHS, .layers = layers, .layer_count = 3,
        .rows = &rows});
    record_history(history, net, 0, table);
    for (int epoch = 1; epoch <= EPOCHS; epoch++) {
        double loss = train_epoch(net, table);

        record_history(history, net, epoch, table);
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
 * Save the weights and biases.
 *
 * Purpose: let a later run use the model with --load.
 *
 * Parameters:
 *   net - trained network
 *   run - name of the run
 */
static void save_params(const Network *net, const char *run)
{
    char path[RESULTS_PATH_SIZE];

    results_params_path(path, run);

    FILE *file = results_create(path);
    params_write_text(file, "network", "xor_2_2_1");
    params_write_matrix(file, "W1", &net->W1[0][0], HIDDEN, INPUTS, INPUTS);
    params_write_matrix(file, "b1", net->b1, 1, HIDDEN, 0);
    params_write_matrix(file, "W2", net->W2, 1, HIDDEN, 0);
    params_write_matrix(file, "b2", &net->b2, 1, 1, 0);
    results_close(file, path);
}

/*
 * Load the weights and biases saved by save_params.
 *
 * Purpose: the --load option.
 *
 * Parameters:
 *   net  - receives the parameters
 *   path - parameter file
 */
static void load_params(Network *net, const char *path)
{
    ParamsReader reader;

    params_open(&reader, path);
    params_expect(&reader, "network", "xor_2_2_1");
    params_read_matrix(&reader, "W1", &net->W1[0][0], HIDDEN, INPUTS, INPUTS);
    params_read_matrix(&reader, "b1", net->b1, 1, HIDDEN, 0);
    params_read_matrix(&reader, "W2", net->W2, 1, HIDDEN, 0);
    params_read_matrix(&reader, "b2", &net->b2, 1, 1, 0);
    params_close(&reader);
}

/*
 * Classify samples and save the results.
 *
 * Purpose: used for the training table and for --predict data.
 *
 * Parameters:
 *   net     - trained network
 *   samples - rows to classify
 *   run     - name of the run
 *   data    - the --predict file, or NULL for the training table
 */
static void save_predictions(const Network *net, const LogicSamples *samples,
                             const char *run, const char *data)
{
    double *outputs = malloc((size_t)samples->count * sizeof(double));
    int *classes = malloc((size_t)samples->count * sizeof(int));
    char path[RESULTS_PATH_SIZE];

    if (!outputs || !classes) {
        fprintf(stderr, "Out of memory\n");
        exit(EXIT_FAILURE);
    }
    for (int s = 0; s < samples->count; s++) {
        double a1[HIDDEN];

        outputs[s] = forward(net, samples->inputs + s * INPUTS, a1);
        classes[s] = outputs[s] >= 0.5;
    }

    results_predictions_path(path, run, data);
    logic_save_predictions(path, samples, outputs, classes);
    if (data)
        logic_print_accuracy(samples, classes);

    free(outputs);
    free(classes);
}

/*
 * Train on a truth table, report and save the results.
 *
 * Purpose: the mode used without --load.
 *
 * Parameters:
 *   net        - network to train
 *   logic_path - truth table file, or NULL for the built-in XOR gate
 *   seed       - random seed for the initial weights
 *   history_path  - file to record training in, or NULL for none
 *   history_every - epochs between snapshots, or 0 for the default
 *   run        - receives the name of the run, RESULTS_PATH_SIZE bytes
 */
static void run_training(Network *net, const char *logic_path, unsigned seed,
                         const char *history_path, int history_every,
                         char *run)
{
    History history = {0};

    /* Built-in training data: the XOR logic gate */
    LogicTable table = {
        4,
        {{0, 0}, {0, 1}, {1, 0}, {1, 1}},
        {0, 1, 1, 0}
    };
    if (logic_path)
        logic_load(&table, logic_path);

    if (history_path)
        history_open(&history, history_path,
                     history_every ? history_every : DEFAULT_HISTORY_EVERY);
    srand(seed);
    network_init(net);
    train(net, &table, &history);
    history_close(&history);
    print_results(net, &table, logic_path ? "Results" : "XOR results");

    LogicSamples samples = {table.count, 1, &table.inputs[0][0],
                            table.targets};
    results_run_name(run, "xor_2_2_1", logic_path ? logic_path : "xor");
    printf("\n");
    save_params(net, run);
    save_predictions(net, &samples, run, NULL);
}

/*
 * Train or load a network, then classify new data if asked.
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
    const char *load_path = NULL;
    const char *predict_path = NULL;
    const char *history_path = NULL;
    int history_every = 0;
    int training_option = 0;

    for (int a = 1; a < argc; a += 2) {
        const char *name = argv[a];
        const char *value = a + 1 < argc ? argv[a + 1] : NULL;

        if (value && strcmp(name, "--seed") == 0) {
            seed = (unsigned)cli_number(name, value, 0, 4294967295.0);
            training_option = 1;
        } else if (value && strcmp(name, "--logic") == 0) {
            logic_path = value;
            training_option = 1;
        } else if (value && strcmp(name, "--history") == 0) {
            history_path = value;
            training_option = 1;
        } else if (value && strcmp(name, "--history-every") == 0) {
            history_every = (int)cli_number(name, value, 1, 1000000);
            training_option = 1;
        } else if (value && strcmp(name, "--load") == 0) {
            load_path = value;
        } else if (value && strcmp(name, "--predict") == 0) {
            predict_path = value;
        } else {
            fprintf(stderr,
                    "Usage: %s [--seed N] [--logic FILE.csv]\n"
                    "          [--history FILE.jsonl [--history-every N]]\n"
                    "          [--predict FILE.csv]\n"
                    "       %s --load PARAMS --predict FILE.csv\n",
                    argv[0], argv[0]);
            return EXIT_FAILURE;
        }
    }
    if (history_every && !history_path) {
        fprintf(stderr, "--history-every needs --history\n");
        return EXIT_FAILURE;
    }
    if (load_path && (training_option || !predict_path)) {
        fprintf(stderr, "Use --load together with --predict only\n");
        return EXIT_FAILURE;
    }

    Network net;
    char run[RESULTS_PATH_SIZE];

    if (load_path) {
        load_params(&net, load_path);
        results_loaded_run_name(run, load_path);
    } else {
        run_training(&net, logic_path, seed, history_path, history_every,
                     run);
    }

    if (predict_path) {
        LogicSamples samples;

        logic_samples_load(&samples, predict_path, 1);
        save_predictions(&net, &samples, run, predict_path);
        logic_samples_free(&samples);
    }
    return EXIT_SUCCESS;
}
