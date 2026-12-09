/* Implementation of logic.h. */

#include "logic.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "results.h"

#define MAX_LINE 128

/*
 * Parse one "x1,x2,target" row.
 *
 * Purpose: accept only complete rows of zeros and ones.
 *
 * Parameters:
 *   line   - one line of the file, with or without its line ending
 *   fields - receives x1, x2 and the target
 *
 * Returns: 1 on success, 0 if the line is not a valid row.
 */
static int parse_row(const char *line, double fields[LOGIC_INPUTS + 1])
{
    const char *next = line;

    for (int f = 0; f <= LOGIC_INPUTS; f++) {
        char *end;

        fields[f] = strtod(next, &end);
        if (end == next || (fields[f] != 0.0 && fields[f] != 1.0))
            return 0;
        next = end + strspn(end, " \t\r\n");

        if (f < LOGIC_INPUTS && *next++ != ',')
            return 0;
    }
    return *next == '\0';
}

/*
 * Read a truth table from a CSV file.
 *
 * Purpose: load the samples of the --logic option. The program exits with a
 * message naming the file and line on any error.
 *
 * Parameters:
 *   table - receives the rows
 *   path  - file to read; see logic.h for the format
 */
void logic_load(LogicTable *table, const char *path)
{
    FILE *file = fopen(path, "r");
    if (!file) {
        perror(path);
        exit(EXIT_FAILURE);
    }

    char line[MAX_LINE];
    int line_number = 0;

    table->count = 0;
    while (fgets(line, sizeof(line), file)) {
        double fields[LOGIC_INPUTS + 1];

        line_number++;
        if (line[strspn(line, " \t\r\n")] == '\0')
            continue;

        if (!parse_row(line, fields)) {
            /* A first line starting with a letter is the header. */
            if (line_number == 1 && !strchr("01", line[0]))
                continue;
            fprintf(stderr, "%s:%d: expected x1,x2,target of 0 or 1\n",
                    path, line_number);
            exit(EXIT_FAILURE);
        }
        if (table->count == LOGIC_MAX_ROWS) {
            fprintf(stderr, "%s: more than %d rows\n", path, LOGIC_MAX_ROWS);
            exit(EXIT_FAILURE);
        }

        memcpy(table->inputs[table->count], fields,
               sizeof(table->inputs[0]));
        table->targets[table->count] = fields[LOGIC_INPUTS];
        table->count++;
    }

    if (ferror(file) || table->count == 0) {
        fprintf(stderr, "%s: no rows could be read\n", path);
        exit(EXIT_FAILURE);
    }
    fclose(file);
}

/*
 * Parse one line of comma-separated numbers between 0 and 1.
 *
 * Purpose: read a row of new data.
 *
 * Parameters:
 *   line   - one line of the file, with or without its line ending
 *   fields - receives the numbers
 *   max    - most numbers to accept
 *
 * Returns: how many numbers the line holds, or 0 if it is not valid.
 */
static int parse_fractions(const char *line, double *fields, int max)
{
    const char *next = line;

    for (int count = 0; count < max; count++) {
        char *end;

        fields[count] = strtod(next, &end);
        if (end == next || !(fields[count] >= 0.0 && fields[count] <= 1.0))
            return 0;
        next = end + strspn(end, " \t\r\n");

        if (*next == '\0')
            return count + 1;
        if (*next++ != ',')
            return 0;
    }
    return 0;
}

/*
 * Append one row to the samples.
 *
 * Purpose: grow the arrays as the file is read.
 *
 * Parameters:
 *   samples     - samples to extend
 *   fields      - the inputs, followed by the targets if there are any
 *   has_targets - whether fields holds targets
 */
static void append_row(LogicSamples *samples, const double *fields,
                       int has_targets)
{
    size_t rows = (size_t)samples->count + 1;

    samples->inputs = realloc(samples->inputs,
                              rows * LOGIC_INPUTS * sizeof(double));
    if (has_targets)
        samples->targets = realloc(samples->targets,
                                   rows * samples->outputs * sizeof(double));
    if (!samples->inputs || (has_targets && !samples->targets)) {
        fprintf(stderr, "Out of memory\n");
        exit(EXIT_FAILURE);
    }

    memcpy(samples->inputs + samples->count * LOGIC_INPUTS, fields,
           LOGIC_INPUTS * sizeof(double));
    if (has_targets)
        memcpy(samples->targets + samples->count * samples->outputs,
               fields + LOGIC_INPUTS, samples->outputs * sizeof(double));
    samples->count++;
}

/*
 * Read new data for a trained model.
 *
 * Purpose: load the file of the --predict option. The program exits with a
 * message naming the file and line on any error.
 *
 * Parameters:
 *   samples - receives the rows; release with logic_samples_free
 *   path    - file to read; see logic.h for the format
 *   outputs - outputs of the model, 1 or 2
 */
void logic_samples_load(LogicSamples *samples, const char *path, int outputs)
{
    FILE *file = fopen(path, "r");
    if (!file) {
        perror(path);
        exit(EXIT_FAILURE);
    }

    char line[MAX_LINE];
    int line_number = 0, width = 0;

    *samples = (LogicSamples){0, outputs, NULL, NULL};
    while (fgets(line, sizeof(line), file)) {
        double fields[MAX_LINE / 2];

        line_number++;
        if (line[strspn(line, " \t\r\n")] == '\0')
            continue;
        if (line_number == 1 && isalpha((unsigned char)line[0]))
            continue;                       /* header */

        int count = parse_fractions(line, fields, MAX_LINE / 2);

        /* Every row must look like the first one. */
        if ((count != LOGIC_INPUTS && count != LOGIC_INPUTS + outputs)
            || (width && count != width)) {
            fprintf(stderr, "%s:%d: expected x1,x2 and optionally %d "
                    "target(s), all from 0 to 1\n",
                    path, line_number, outputs);
            exit(EXIT_FAILURE);
        }
        width = count;

        for (int t = LOGIC_INPUTS; t < count; t++) {
            if (fields[t] != 0.0 && fields[t] != 1.0) {
                fprintf(stderr, "%s:%d: targets must be 0 or 1\n",
                        path, line_number);
                exit(EXIT_FAILURE);
            }
        }
        append_row(samples, fields, count > LOGIC_INPUTS);
    }

    if (ferror(file) || samples->count == 0) {
        fprintf(stderr, "%s: no rows could be read\n", path);
        exit(EXIT_FAILURE);
    }
    fclose(file);
}

/*
 * Release samples read by logic_samples_load.
 *
 * Purpose: pair with logic_samples_load.
 *
 * Parameters:
 *   samples - samples to release
 */
void logic_samples_free(LogicSamples *samples)
{
    free(samples->inputs);
    free(samples->targets);
}

/*
 * Write the column names of one kind of value.
 *
 * Purpose: number the columns only when there are several outputs.
 *
 * Parameters:
 *   file    - file being written
 *   name    - column name
 *   outputs - how many columns
 */
static void write_names(FILE *file, const char *name, int outputs)
{
    for (int j = 0; j < outputs; j++) {
        if (outputs == 1)
            fprintf(file, ",%s", name);
        else
            fprintf(file, ",%s%d", name, j + 1);
    }
}

/*
 * Save the results of a logic model as CSV.
 *
 * Purpose: keep inputs, real classes (if known), predicted classes and raw
 * outputs together.
 *
 * Parameters:
 *   path    - file to write
 *   samples - rows the model was run on
 *   values  - raw model outputs, samples->count x samples->outputs
 *   classes - predicted classes, same layout
 */
void logic_save_predictions(const char *path, const LogicSamples *samples,
                            const double *values, const int *classes)
{
    FILE *file = results_create(path);
    int outputs = samples->outputs;

    fprintf(file, "x1,x2");
    if (samples->targets)
        write_names(file, "real_class", outputs);
    write_names(file, "predicted_class", outputs);
    write_names(file, "output", outputs);
    fprintf(file, "\n");

    for (int s = 0; s < samples->count; s++) {
        const double *x = samples->inputs + s * LOGIC_INPUTS;

        fprintf(file, "%g,%g", x[0], x[1]);
        for (int j = 0; samples->targets && j < outputs; j++)
            fprintf(file, ",%.0f", samples->targets[s * outputs + j]);
        for (int j = 0; j < outputs; j++)
            fprintf(file, ",%d", classes[s * outputs + j]);
        for (int j = 0; j < outputs; j++)
            fprintf(file, ",%.6f", values[s * outputs + j]);
        fprintf(file, "\n");
    }
    results_close(file, path);
}

/*
 * Print the accuracy on new data, if its targets are known.
 *
 * Purpose: tell how well a model does on data it was not trained on.
 *
 * Parameters:
 *   samples - rows the model was run on
 *   classes - predicted classes, samples->count x samples->outputs
 */
void logic_print_accuracy(const LogicSamples *samples, const int *classes)
{
    int total = samples->count * samples->outputs;
    int correct = 0;

    if (!samples->targets) {
        printf("Classified %d rows (no targets given)\n", samples->count);
        return;
    }
    for (int i = 0; i < total; i++)
        correct += classes[i] == (int)samples->targets[i];
    printf("Accuracy on %d rows: %.2f %%\n",
           samples->count, 100.0 * correct / total);
}
