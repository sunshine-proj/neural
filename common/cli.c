/* Implementation of cli.h. */

#include "cli.h"

#include <stdio.h>
#include <stdlib.h>

/*
 * Parse the numeric value of a command-line option.
 *
 * Purpose: reject malformed or out-of-range arguments with a clear message.
 * The program exits if the value is not acceptable.
 *
 * Parameters:
 *   option - option name, used in the error message
 *   text   - argument to parse
 *   min    - smallest accepted value
 *   max    - largest accepted value
 *
 * Returns: the parsed number.
 */
double cli_number(const char *option, const char *text,
                  double min, double max)
{
    char *end;
    double value = strtod(text, &end);

    if (end == text || *end != '\0' || !(value >= min && value <= max)) {
        fprintf(stderr, "Invalid value for %s: %s (allowed: %g to %g)\n",
                option, text, min, max);
        exit(EXIT_FAILURE);
    }
    return value;
}
