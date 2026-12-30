/* Implementation of results.h. */

#include "results.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define WORD_SIZE 64

/*
 * Find the file name of a path without its folders and extension.
 *
 * Purpose: build readable result names from data file names.
 *
 * Parameters:
 *   path - file path or plain name
 *   stem - receives the stem, RESULTS_PATH_SIZE bytes
 */
static void file_stem(const char *path, char *stem)
{
    size_t end = strlen(path);

    while (end > 1 && path[end - 1] == '/')   /* a folder such as "data/" */
        end--;

    size_t start = end;
    while (start > 0 && path[start - 1] != '/')
        start--;

    size_t dot = end;
    while (dot > start + 1 && path[dot - 1] != '.')
        dot--;
    if (dot > start + 1)
        end = dot - 1;

    snprintf(stem, RESULTS_PATH_SIZE, "%.*s", (int)(end - start),
             path + start);
}

/*
 * Stop if a formatted name did not fit its buffer.
 *
 * Purpose: never write to a silently shortened file name.
 *
 * Parameters:
 *   written - return value of snprintf for a RESULTS_PATH_SIZE buffer
 */
static void check_length(int written)
{
    if (written < 0 || written >= RESULTS_PATH_SIZE) {
        fprintf(stderr, "Result file name is too long\n");
        exit(EXIT_FAILURE);
    }
}

/*
 * Name a training run.
 *
 * Purpose: keep results of different networks and data sets apart.
 *
 * Parameters:
 *   run     - receives the name, RESULTS_PATH_SIZE bytes
 *   network - name of the network
 *   data    - training data file, or the name of a built-in data set
 */
void results_run_name(char *run, const char *network, const char *data)
{
    char stem[RESULTS_PATH_SIZE];

    file_stem(data, stem);
    check_length(snprintf(run, RESULTS_PATH_SIZE, "%s_c_%s", network, stem));
}

/*
 * Recover the run name from a parameter file name.
 *
 * Purpose: name the results of a --load run after the model they came from.
 *
 * Parameters:
 *   run         - receives the name, RESULTS_PATH_SIZE bytes
 *   params_path - parameter file that was loaded
 */
void results_loaded_run_name(char *run, const char *params_path)
{
    const char *suffix = "_params";
    size_t suffix_length = strlen(suffix);

    file_stem(params_path, run);

    size_t length = strlen(run);
    if (length > suffix_length
        && strcmp(run + length - suffix_length, suffix) == 0)
        run[length - suffix_length] = '\0';
}

/*
 * Find the folder results are written to.
 *
 * Purpose: a program that starts many runs, such as the dashboard, can give
 * each its own folder, so runs with equal names do not overwrite each other.
 *
 * Returns: the folder in NEURAL_RESULTS_DIR, or RESULTS_DIR if it is not set.
 */
const char *results_dir(void)
{
    const char *folder = getenv(RESULTS_DIR_VARIABLE);

    return folder && *folder ? folder : RESULTS_DIR;
}

/*
 * Build the path of a run's parameter file.
 *
 * Purpose: one naming rule for all networks.
 *
 * Parameters:
 *   path - receives the path, RESULTS_PATH_SIZE bytes
 *   run  - name of the run
 */
void results_params_path(char *path, const char *run)
{
    check_length(snprintf(path, RESULTS_PATH_SIZE, "%s/%s_params.txt",
                          results_dir(), run));
}

/*
 * Build the path of a results file about some data.
 *
 * Purpose: shared by the predictions and forecast files, which are named the
 * same way.
 *
 * Parameters:
 *   path - receives the path, RESULTS_PATH_SIZE bytes
 *   run  - name of the run
 *   data - new data set that was used, or NULL for the training run
 *   kind - last part of the name, such as "predictions"
 */
static void data_results_path(char *path, const char *run, const char *data,
                              const char *kind)
{
    char stem[RESULTS_PATH_SIZE] = "";

    if (data)
        file_stem(data, stem);
    check_length(snprintf(path, RESULTS_PATH_SIZE, "%s/%s%s%s_%s.csv",
                          results_dir(), run, data ? "_on_" : "", stem, kind));
}

/*
 * Build the path of a predictions file.
 *
 * Purpose: one naming rule for all networks.
 *
 * Parameters:
 *   path - receives the path, RESULTS_PATH_SIZE bytes
 *   run  - name of the run
 *   data - new data set that was predicted, or NULL for the training run
 */
void results_predictions_path(char *path, const char *run, const char *data)
{
    data_results_path(path, run, data, "predictions");
}

/*
 * Build the path of a forecast file.
 *
 * Purpose: one naming rule for the --forecast option of all networks.
 *
 * Parameters:
 *   path - receives the path, RESULTS_PATH_SIZE bytes
 *   run  - name of the run
 *   data - new data set that was continued, or NULL for the training data
 */
void results_forecast_path(char *path, const char *run, const char *data)
{
    data_results_path(path, run, data, "forecast");
}

/*
 * Open a result file for writing, exiting on failure.
 *
 * Purpose: report the usual cause, running from the wrong folder.
 *
 * Parameters:
 *   path - file to create
 *
 * Returns: the open file; close it with results_close.
 */
FILE *results_create(const char *path)
{
    FILE *file = fopen(path, "w");

    if (!file) {
        perror(path);
        fprintf(stderr, "Run the program from its network's folder.\n");
        exit(EXIT_FAILURE);
    }
    return file;
}

/*
 * Close a result file and report it.
 *
 * Purpose: detect write errors, such as a full disk.
 *
 * Parameters:
 *   file - file from results_create
 *   path - its path, for the message
 */
void results_close(FILE *file, const char *path)
{
    int failed = ferror(file);

    if (fclose(file) != 0 || failed) {
        fprintf(stderr, "Could not write %s\n", path);
        exit(EXIT_FAILURE);
    }
    printf("Saved %s\n", path);
}

/*
 * Write a parameter entry holding a word.
 *
 * Purpose: store settings such as the network name.
 *
 * Parameters:
 *   file  - parameter file being written
 *   name  - entry name
 *   value - word without spaces
 */
void params_write_text(FILE *file, const char *name, const char *value)
{
    fprintf(file, "%s %s\n", name, value);
}

/*
 * Write a parameter entry holding numbers, row by row.
 *
 * Purpose: store settings, vectors and matrices with full precision.
 *
 * Parameters:
 *   file    - parameter file being written
 *   name    - entry name
 *   values  - first element; row r starts at values + r * stride
 *   rows    - number of rows, 1 for a vector or a single number
 *   columns - numbers per row
 *   stride  - distance between the starts of consecutive rows
 */
void params_write_matrix(FILE *file, const char *name, const double *values,
                         int rows, int columns, int stride)
{
    fprintf(file, "%s", name);
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < columns; c++)
            fprintf(file, " %.17g", values[r * stride + c]);
    fprintf(file, "\n");
}

/*
 * Open a parameter file for reading, exiting on failure.
 *
 * Purpose: start loading a model.
 *
 * Parameters:
 *   reader - receives the open file; release with params_close
 *   path   - parameter file
 */
void params_open(ParamsReader *reader, const char *path)
{
    reader->path = path;
    reader->file = fopen(path, "r");
    if (!reader->file) {
        perror(path);
        exit(EXIT_FAILURE);
    }
}

/*
 * Report a bad parameter file and exit.
 *
 * Purpose: say what is wrong and where.
 *
 * Parameters:
 *   reader  - file being read
 *   message - what is wrong
 *   name    - entry concerned
 */
void params_fail(const ParamsReader *reader, const char *message,
                 const char *name)
{
    fprintf(stderr, "%s: %s '%s'\n", reader->path, message, name);
    exit(EXIT_FAILURE);
}

/*
 * Read the name that starts the next entry.
 *
 * Purpose: make sure entries are the expected ones.
 *
 * Parameters:
 *   reader - file being read
 *   name   - expected entry name
 */
static void read_name(ParamsReader *reader, const char *name)
{
    char word[WORD_SIZE];

    if (fscanf(reader->file, " %63s", word) != 1 || strcmp(word, name) != 0)
        params_fail(reader, "expected entry", name);
}

/*
 * Check that an entry has no more values.
 *
 * Purpose: reject files made for a network of another size.
 *
 * Parameters:
 *   reader - file being read, just after the entry's last value
 *   name   - entry name
 */
static void end_entry(ParamsReader *reader, const char *name)
{
    int c = fgetc(reader->file);

    while (c == ' ' || c == '\r')
        c = fgetc(reader->file);
    if (c != '\n' && c != EOF)
        params_fail(reader, "too many values in", name);
}

/*
 * Read an entry holding a word.
 *
 * Purpose: load settings such as the activation name.
 *
 * Parameters:
 *   reader - file being read
 *   name   - expected entry name
 *   value  - receives the word
 *   size   - bytes available in value
 */
void params_read_text(ParamsReader *reader, const char *name, char *value,
                      size_t size)
{
    char word[WORD_SIZE];

    read_name(reader, name);
    if (fscanf(reader->file, "%*[ ]%63s", word) != 1 || strlen(word) >= size)
        params_fail(reader, "bad value for", name);
    strcpy(value, word);
    end_entry(reader, name);
}

/*
 * Read an entry that must hold a given word.
 *
 * Purpose: refuse the parameters of a different network.
 *
 * Parameters:
 *   reader   - file being read
 *   name     - expected entry name
 *   expected - the only accepted word
 */
void params_expect(ParamsReader *reader, const char *name,
                   const char *expected)
{
    char value[WORD_SIZE];

    params_read_text(reader, name, value, sizeof(value));
    if (strcmp(value, expected) != 0) {
        fprintf(stderr, "%s: %s is '%s', expected '%s'\n",
                reader->path, name, value, expected);
        exit(EXIT_FAILURE);
    }
}

/*
 * Read an entry holding numbers, row by row.
 *
 * Purpose: load vectors and matrices written by params_write_matrix.
 *
 * Parameters:
 *   reader  - file being read
 *   name    - expected entry name
 *   values  - first element; row r starts at values + r * stride
 *   rows    - number of rows
 *   columns - numbers per row
 *   stride  - distance between the starts of consecutive rows
 */
void params_read_matrix(ParamsReader *reader, const char *name,
                        double *values, int rows, int columns, int stride)
{
    read_name(reader, name);

    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < columns; c++) {
            double *value = values + r * stride + c;
            int next = fgetc(reader->file);

            /* fscanf would silently continue on the following line. */
            while (next == ' ')
                next = fgetc(reader->file);
            if (next == '\n' || next == '\r' || next == EOF)
                params_fail(reader, "too few values in", name);
            ungetc(next, reader->file);

            if (fscanf(reader->file, "%lf", value) != 1 || !isfinite(*value))
                params_fail(reader, "bad value in", name);
        }
    }
    end_entry(reader, name);
}

/*
 * Read an entry holding one number within limits.
 *
 * Purpose: load settings such as the window size safely.
 *
 * Parameters:
 *   reader - file being read
 *   name   - expected entry name
 *   min    - smallest accepted value
 *   max    - largest accepted value
 *
 * Returns: the number.
 */
double params_read_number(ParamsReader *reader, const char *name,
                          double min, double max)
{
    double value;

    params_read_matrix(reader, name, &value, 1, 1, 1);
    if (!(value >= min && value <= max))
        params_fail(reader, "value out of range for", name);
    return value;
}

/*
 * Read a number at the end of a file that older files do not have.
 *
 * Purpose: keep files readable that were saved before a setting existed.
 *
 * Parameters:
 *   reader  - file being read, after all other entries
 *   name    - expected entry name
 *   min     - smallest accepted value
 *   max     - largest accepted value
 *   missing - value to use if the file ends here
 *
 * Returns: the number.
 */
double params_read_last_number(ParamsReader *reader, const char *name,
                               double min, double max, double missing)
{
    int next = fgetc(reader->file);

    while (next == ' ' || next == '\r' || next == '\n')
        next = fgetc(reader->file);
    if (next == EOF)
        return missing;
    ungetc(next, reader->file);
    return params_read_number(reader, name, min, max);
}

/*
 * Finish reading a parameter file.
 *
 * Purpose: reject files with unexpected extra entries.
 *
 * Parameters:
 *   reader - file to close
 */
void params_close(ParamsReader *reader)
{
    char word[WORD_SIZE];

    if (fscanf(reader->file, " %63s", word) == 1)
        params_fail(reader, "unexpected entry", word);
    fclose(reader->file);
}
