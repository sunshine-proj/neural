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
 * The learned parameters and predictions are saved in ../results (see
 * ../common/results.h). --predict runs the model on new data, and --load uses
 * saved parameters instead of training. With --history FILE, training is also
 * recorded for the viewer in ../viewer (see ../common/history.h);
 * --history-every N sets the interval in epochs.
 *
 * Build (from this folder):
 *     gcc -std=c99 -O2 -Wall -Wextra perceptron.c ../common/logic.c \
 *         ../common/results.c ../common/cli.c ../common/history.c \
 *         -o perceptron -lm
 *
 * Run:
 *     ./perceptron
 *     ./perceptron --logic ../data/or.csv --predict ../data/or_test.csv
 *     ./perceptron --history ../results/perceptron_history.jsonl
 *     ./perceptron --load ../results/perceptron_c_or_params.txt \
 *         --predict ../data/or_test.csv
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/cli.h"
#include "../common/history.h"
#include "../common/logic.h"
#include "../common/results.h"

#define INPUT_SIZE LOGIC_INPUTS
#define LEARNING_RATE 0.1
#define MAX_EPOCHS 1000
/* Training usually stops within a few epochs, so every epoch is recorded. */
#define DEFAULT_HISTORY_EVERY 1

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
 * Write a snapshot of the perceptron to the history file, if one is due.
 *
 * Purpose: let the viewer replay training. The perceptron has no smooth
 * loss, so the loss is the mean squared error of its 0/1 answers, which is
 * the fraction of rows it gets wrong.
 *
 * Parameters:
 *   history - history to write to, possibly disabled
 *   p       - perceptron to record
 *   epoch   - number of epochs trained so far
 *   epochs  - epoch after which training ends; MAX_EPOCHS unless training
 *             stopped early, so the last epoch is always recorded
 *   table   - truth table being learned
 */
static void record_history(const History *history, const Perceptron *p,
                           int epoch, int epochs, const LogicTable *table)
{
    FILE *file = history->file;
    double outputs[LOGIC_MAX_ROWS];
    int wrong = 0;

    if (!history_wanted(history, epoch, epochs))
        return;

    for (int s = 0; s < table->count; s++) {
        outputs[s] = predict(p, table->inputs[s]);
        wrong += outputs[s] != table->targets[s];
    }

    history_begin_snapshot(history, epoch, (double)wrong / table->count,
                           1.0 - (double)wrong / table->count);
    /* One layer: INPUT_SIZE rows of one weight each. */
    history_write_transpose(file, p->weights, 1, INPUT_SIZE, INPUT_SIZE);
    fputs("],\"biases\":[[", file);
    history_write_number(file, p->bias);
    fputs("]],\"outputs\":", file);
    history_write_numbers(file, outputs, table->count);
    fputs("}\n", file);
}

/*
 * Apply the perceptron learning rule.
 *
 * Purpose: adjust weights until every row is classified correctly or
 * MAX_EPOCHS is reached.
 *
 * Parameters:
 *   p       - perceptron to train
 *   table   - truth table to learn
 *   history - where to record training, possibly disabled
 */
static void train(Perceptron *p, const LogicTable *table, History *history)
{
    static const int layers[] = {INPUT_SIZE, 1};
    HistoryRows rows = {table->count, 1, &table->inputs[0][0],
                        table->targets};
    int epoch;

    history_write_header(history, &(HistoryHeader){
        .network = "perceptron", .task = "logic", .activation = "step",
        .epochs = MAX_EPOCHS, .layers = layers, .layer_count = 2,
        .rows = &rows});
    record_history(history, p, 0, MAX_EPOCHS, table);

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
            record_history(history, p, epoch, epoch, table);
            printf("Training completed at epoch %d\n", epoch);
            break;
        }
        record_history(history, p, epoch, MAX_EPOCHS, table);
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
 * Save the weights and bias.
 *
 * Purpose: let a later run use the model with --load.
 *
 * Parameters:
 *   p   - trained perceptron
 *   run - name of the run
 */
static void save_params(const Perceptron *p, const char *run)
{
    char path[RESULTS_PATH_SIZE];

    results_params_path(path, run);

    FILE *file = results_create(path);
    params_write_text(file, "network", "perceptron");
    params_write_matrix(file, "weights", p->weights, 1, INPUT_SIZE, 0);
    params_write_matrix(file, "bias", &p->bias, 1, 1, 0);
    results_close(file, path);
}

/*
 * Load the weights and bias saved by save_params.
 *
 * Purpose: the --load option.
 *
 * Parameters:
 *   p    - receives the parameters
 *   path - parameter file
 */
static void load_params(Perceptron *p, const char *path)
{
    ParamsReader reader;

    params_open(&reader, path);
    params_expect(&reader, "network", "perceptron");
    params_read_matrix(&reader, "weights", p->weights, 1, INPUT_SIZE, 0);
    params_read_matrix(&reader, "bias", &p->bias, 1, 1, 0);
    params_close(&reader);
}

/*
 * Classify samples and save the results.
 *
 * Purpose: used for the training table and for --predict data.
 *
 * Parameters:
 *   p       - trained perceptron
 *   samples - rows to classify
 *   run     - name of the run
 *   data    - the --predict file, or NULL for the training table
 */
static void save_predictions(const Perceptron *p, const LogicSamples *samples,
                             const char *run, const char *data)
{
    double *sums = malloc((size_t)samples->count * sizeof(double));
    int *classes = malloc((size_t)samples->count * sizeof(int));
    char path[RESULTS_PATH_SIZE];

    if (!sums || !classes) {
        fprintf(stderr, "Out of memory\n");
        exit(EXIT_FAILURE);
    }
    for (int s = 0; s < samples->count; s++) {
        sums[s] = weighted_sum(p, samples->inputs + s * INPUT_SIZE);
        classes[s] = activation(sums[s]);
    }

    results_predictions_path(path, run, data);
    logic_save_predictions(path, samples, sums, classes);
    if (data)
        logic_print_accuracy(samples, classes);

    free(sums);
    free(classes);
}

/*
 * Train on a truth table, report and save the results.
 *
 * Purpose: the mode used without --load.
 *
 * Parameters:
 *   p          - perceptron to train
 *   logic_path - truth table file, or NULL for the built-in AND gate
 *   history_path  - file to record training in, or NULL for none
 *   history_every - epochs between snapshots, or 0 for the default
 *   run        - receives the name of the run, RESULTS_PATH_SIZE bytes
 */
static void run_training(Perceptron *p, const char *logic_path,
                         const char *history_path, int history_every,
                         char *run)
{
    History history = {0};

    /* Built-in training data: the AND logic gate */
    LogicTable table = {
        4,
        {{0, 0}, {0, 1}, {1, 0}, {1, 1}},
        {0, 0, 0, 1}
    };
    if (logic_path)
        logic_load(&table, logic_path);

    if (history_path)
        history_open(&history, history_path,
                     history_every ? history_every : DEFAULT_HISTORY_EVERY);
    train(p, &table, &history);
    history_close(&history);
    evaluate(p, &table);

    printf("\nIndividual predictions:\n");
    for (int s = 0; s < table.count; s++)
        printf("Input: [%.0f, %.0f] -> Output: %d\n",
               table.inputs[s][0], table.inputs[s][1],
               predict(p, table.inputs[s]));

    LogicSamples samples = {table.count, 1, &table.inputs[0][0],
                            table.targets};
    results_run_name(run, "perceptron", logic_path ? logic_path : "and");
    printf("\n");
    save_params(p, run);
    save_predictions(p, &samples, run, NULL);
}

/*
 * Train or load a perceptron, then classify new data if asked.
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
    const char *logic_path = NULL;
    const char *load_path = NULL;
    const char *predict_path = NULL;
    const char *history_path = NULL;
    int history_every = 0;

    for (int a = 1; a < argc; a += 2) {
        const char *name = argv[a];
        const char *value = a + 1 < argc ? argv[a + 1] : NULL;

        if (value && strcmp(name, "--logic") == 0) {
            logic_path = value;
        } else if (value && strcmp(name, "--history") == 0) {
            history_path = value;
        } else if (value && strcmp(name, "--history-every") == 0) {
            history_every = (int)cli_number(name, value, 1, 1000000);
        } else if (value && strcmp(name, "--load") == 0) {
            load_path = value;
        } else if (value && strcmp(name, "--predict") == 0) {
            predict_path = value;
        } else {
            fprintf(stderr,
                    "Usage: %s [--logic FILE.csv] [--predict FILE.csv]\n"
                    "          [--history FILE.jsonl [--history-every N]]\n"
                    "       %s --load PARAMS --predict FILE.csv\n",
                    argv[0], argv[0]);
            return EXIT_FAILURE;
        }
    }
    if (history_every && !history_path) {
        fprintf(stderr, "--history-every needs --history\n");
        return EXIT_FAILURE;
    }
    if (load_path && (logic_path || history_path || !predict_path)) {
        fprintf(stderr, "Use --load together with --predict only\n");
        return EXIT_FAILURE;
    }

    Perceptron p = {{0.0}, 0.0};   /* weights and bias start at zero */
    char run[RESULTS_PATH_SIZE];

    if (load_path) {
        load_params(&p, load_path);
        results_loaded_run_name(run, load_path);
    } else {
        run_training(&p, logic_path, history_path, history_every, run);
    }

    if (predict_path) {
        LogicSamples samples;

        logic_samples_load(&samples, predict_path, 1);
        save_predictions(&p, &samples, run, predict_path);
        logic_samples_free(&samples);
    }
    return EXIT_SUCCESS;
}
