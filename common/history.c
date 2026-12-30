/* Implementation of history.h. */

#include "history.h"

#include <math.h>

#include "logic.h"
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
    /* Write line by line, so the dashboard can follow the training. */
    setvbuf(history->file, NULL, _IOLBF, BUFSIZ);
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
 * Write the first line of a history file.
 *
 * Purpose: tell the viewer what network it is going to replay. Every C
 * network writes its header through this function so the files agree.
 *
 * Parameters:
 *   history - open history; nothing is written if it is disabled
 *   header  - what to say; see HistoryHeader. Targets of the truth table are
 *             written as one number per row when there is one output, else
 *             as a list per row.
 */
void history_write_header(const History *history,
                          const HistoryHeader *header)
{
    FILE *file = history->file;

    if (!file)
        return;
    fprintf(file, "{\"format\":\"%s\",\"version\":%d,\"network\":\"%s\","
            "\"language\":\"c\",\"task\":\"%s\",\"activation\":\"%s\","
            "\"epochs\":%d",
            HISTORY_FORMAT, HISTORY_VERSION, header->network, header->task,
            header->activation, header->epochs);
    if (header->layer_count > 0) {
        fputs(",\"layers\":[", file);
        for (int l = 0; l < header->layer_count; l++)
            fprintf(file, l ? ",%d" : "%d", header->layers[l]);
        fputc(']', file);
    }
    if (header->convolutions) {
        fputs(",\"convolutions\":[", file);
        for (int k = 0; k < header->convolution_count; k++) {
            const HistoryConvolution *layer = header->convolutions + k;

            fprintf(file, "%s{\"channels\":%d,\"filters\":%d,\"size\":%d",
                    k ? "," : "", layer->channels, layer->filters,
                    layer->size);
            if (layer->dilation > 0)
                fprintf(file, ",\"dilation\":%d", layer->dilation);
            fputc('}', file);
        }
        fputc(']', file);
    }
    if (header->recurrent > 0)
        fprintf(file, ",\"recurrent\":%d", header->recurrent);
    if (header->gates) {
        fputs(",\"gates\":[", file);
        for (int g = 0; g < header->gate_count; g++)
            fprintf(file, g ? ",\"%s\"" : "\"%s\"", header->gates[g]);
        fputc(']', file);
    }

    if (header->rows) {
        const HistoryRows *rows = header->rows;

        fputs(",\"inputs\":", file);
        history_write_matrix(file, rows->inputs, rows->count, LOGIC_INPUTS,
                             LOGIC_INPUTS);
        fputs(",\"targets\":", file);
        history_write_row_values(file, rows->targets, rows->count,
                                 rows->outputs);
    }
    fputs("}\n", file);
}

/*
 * Start a snapshot line.
 *
 * Purpose: write the fields every snapshot has, up to the opening bracket of
 * the weights. The network then writes the weights, closes that list and
 * writes the biases, as described in ../AGENTS.md. An image network, which
 * has no weights list, calls history_begin_fields instead.
 *
 * Parameters:
 *   history  - open history
 *   epoch    - number of epochs trained so far
 *   loss     - loss on the training data, NaN or infinite becomes null
 *   accuracy - fraction of training samples classified correctly, or NaN
 *              for a network that does not classify (the field is left out)
 */
void history_begin_snapshot(const History *history, int epoch, double loss,
                            double accuracy)
{
    history_begin_fields(history, epoch, loss, accuracy);
    fputs(",\"weights\":[", history->file);
}

/*
 * Start a snapshot line and write the fields every snapshot has.
 *
 * Purpose: the part of history_begin_snapshot that does not depend on the
 * kind of network. The line stays open; the caller writes the remaining
 * fields, each starting with a comma, and the closing brace.
 *
 * Parameters:
 *   history  - open history
 *   epoch    - number of epochs trained so far
 *   loss     - loss on the training data, NaN or infinite becomes null
 *   accuracy - fraction classified correctly, or NaN to leave the field out
 */
void history_begin_fields(const History *history, int epoch, double loss,
                          double accuracy)
{
    fprintf(history->file, "{\"epoch\":%d,\"loss\":", epoch);
    history_write_number(history->file, loss);
    if (!isnan(accuracy))
        fprintf(history->file, ",\"accuracy\":%.6f", accuracy);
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
 * Write a matrix transposed, as a JSON array of rows.
 *
 * Purpose: the viewer wants weights[i][j] to join neuron i of one layer to
 * neuron j of the next, but some networks store them as [to][from].
 *
 * Parameters:
 *   file    - file to write to
 *   values  - first element; element (r, c) is values[r * stride + c]
 *   rows    - number of rows of the stored matrix
 *   columns - number of columns of the stored matrix
 *   stride  - distance between the starts of consecutive stored rows
 */
void history_write_transpose(FILE *file, const double *values, int rows,
                             int columns, int stride)
{
    fputc('[', file);
    for (int c = 0; c < columns; c++) {
        if (c > 0)
            fputc(',', file);
        fputc('[', file);
        for (int r = 0; r < rows; r++) {
            if (r > 0)
                fputc(',', file);
            history_write_number(file, values[r * stride + c]);
        }
        fputc(']', file);
    }
    fputc(']', file);
}

/*
 * Write one entry per truth-table row.
 *
 * Purpose: targets and outputs of a snapshot. A network with one output has a
 * plain number per row; a network with several has a list per row.
 *
 * Parameters:
 *   file    - file to write to
 *   values  - count x outputs numbers, row by row
 *   count   - number of rows
 *   outputs - number of outputs per row
 */
void history_write_row_values(FILE *file, const double *values, int count,
                              int outputs)
{
    if (outputs == 1)
        history_write_numbers(file, values, count);
    else
        history_write_matrix(file, values, count, outputs, outputs);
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
