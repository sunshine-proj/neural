/* Implementation of logic.h. */

#include "logic.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
