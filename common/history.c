/* Implementation of history.h. */

#include "history.h"

#include <math.h>

#include "results.h"

/* Digits that keep a double accurate enough to replay training. */
#define HISTORY_DIGITS 9

/*
 * Start a history file.
 *
 * Purpose: enable history for one training run. The program exits if the
 * file cannot be created.
 *
 * Parameters:
 *   history - receives the open file
 *   path    - file to create
 *   every   - snapshot interval in epochs, at least 1
 */
void history_open(History *history, const char *path, int every)
{
    history->file = results_create(path);
    history->path = path;
    history->every = every;
}

/*
 * Tell whether a snapshot is due.
 *
 * Purpose: keep files small by recording only some epochs. The state before
 * training (epoch 0) and after the last epoch are always recorded.
 *
 * Parameters:
 *   history - the history, possibly disabled
 *   epoch   - number of epochs trained so far, 0 before training
 *   epochs  - number of epochs the run will train
 *
 * Returns: 1 if a snapshot should be written now, else 0.
 */
int history_wanted(const History *history, int epoch, int epochs)
{
    if (!history->file)
        return 0;
    return epoch % history->every == 0 || epoch == epochs;
}

/*
 * Write one number as JSON.
 *
 * Purpose: building block for snapshot lines. JSON has no NaN or infinity,
 * so such values are written as null.
 *
 * Parameters:
 *   file  - file to write to
 *   value - the number
 */
void history_write_number(FILE *file, double value)
{
    if (isfinite(value))
        fprintf(file, "%.*g", HISTORY_DIGITS, value);
    else
        fputs("null", file);
}

/*
 * Write numbers as a JSON array.
 *
 * Purpose: building block for snapshot lines.
 *
 * Parameters:
 *   file   - file to write to
 *   values - the numbers
 *   count  - number of values
 */
void history_write_numbers(FILE *file, const double *values, int count)
{
    fputc('[', file);
    for (int i = 0; i < count; i++) {
        if (i > 0)
            fputc(',', file);
        history_write_number(file, values[i]);
    }
    fputc(']', file);
}

/*
 * Write a matrix as a JSON array of rows.
 *
 * Purpose: weights and input tables, which may sit inside a larger array.
 *
 * Parameters:
 *   file    - file to write to
 *   values  - first element; element (r, c) is values[r * stride + c]
 *   rows    - number of rows
 *   columns - number of columns written
 *   stride  - distance between the starts of consecutive rows
 */
void history_write_matrix(FILE *file, const double *values, int rows,
                          int columns, int stride)
{
    fputc('[', file);
    for (int r = 0; r < rows; r++) {
        if (r > 0)
            fputc(',', file);
        history_write_numbers(file, values + r * stride, columns);
    }
    fputc(']', file);
}

/*
 * Finish a history file.
 *
 * Purpose: detect write errors and tell the user where the file is. Does
 * nothing for a disabled history.
 *
 * Parameters:
 *   history - the history; disabled afterwards
 */
void history_close(History *history)
{
    if (!history->file)
        return;
    results_close(history->file, history->path);
    history->file = NULL;
}
