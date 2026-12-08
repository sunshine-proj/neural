/*
 * Truth tables of two-input logic gates, shared by the C networks.
 *
 * File format: CSV with an optional header line and one row "x1,x2,target"
 * per line, every field 0 or 1. Blank lines are ignored.
 */

#ifndef LOGIC_H
#define LOGIC_H

#define LOGIC_INPUTS 2
#define LOGIC_MAX_ROWS 64

typedef struct {
    int count;                                    /* number of rows */
    double inputs[LOGIC_MAX_ROWS][LOGIC_INPUTS];
    double targets[LOGIC_MAX_ROWS];
} LogicTable;

void logic_load(LogicTable *table, const char *path);

#endif
