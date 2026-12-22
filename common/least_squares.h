/*
 * Linear least squares, shared by the C networks.
 *
 * Finds the coefficients x that minimize the squared error of many linear
 * equations a . x = y, for one or several target columns at once. Each
 * equation is rotated into a triangular factor as it arrives (a QR
 * decomposition by Givens rotations). This stays accurate where the normal
 * equations A^T A x = A^T y lose all precision, because they square the
 * condition number, and it needs memory only for the triangle, however many
 * equations there are.
 *
 * Use:
 *     LeastSquares problem;
 *     least_squares_init(&problem, unknowns, targets);
 *     for each equation: least_squares_add(&problem, equation);
 *     least_squares_solve(&problem, solution);
 *     least_squares_free(&problem);
 */

#ifndef LEAST_SQUARES_H
#define LEAST_SQUARES_H

typedef struct {
    int unknowns;   /* n: coefficients per equation */
    int targets;    /* right-hand sides solved together */
    double *R;      /* n rows of n + targets numbers: triangle, then targets */
} LeastSquares;

void least_squares_init(LeastSquares *problem, int unknowns, int targets);
void least_squares_add(LeastSquares *problem, double *equation);
void least_squares_add_ridge(LeastSquares *problem, int count,
                             double ridge, int samples);
void least_squares_solve(const LeastSquares *problem, double *solution);
void least_squares_free(LeastSquares *problem);

#endif
