/* Implementation of least_squares.h. */

#include "least_squares.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* A diagonal element of R this much smaller than the largest one means the
 * coefficients are linearly dependent; that unknown is set to 0 (as NumPy's
 * lstsq drops such directions). */
#define RANK_TOLERANCE 1e-12

/*
 * Prepare an empty least-squares problem.
 *
 * Purpose: allocate the triangle before the equations are added.
 *
 * Parameters:
 *   problem  - problem to set up; release with least_squares_free
 *   unknowns - coefficients per equation, at least 1
 *   targets  - right-hand sides per equation, at least 1
 */
void least_squares_init(LeastSquares *problem, int unknowns, int targets)
{
    problem->unknowns = unknowns;
    problem->targets = targets;
    problem->R = calloc((size_t)unknowns * (unknowns + targets),
                        sizeof(double));
    if (!problem->R) {
        fprintf(stderr, "Out of memory\n");
        exit(EXIT_FAILURE);
    }
}

/*
 * Rotate one equation into the triangle.
 *
 * Purpose: build the QR decomposition one equation at a time. Each Givens
 * rotation mixes row i of the triangle with the equation so that element i
 * of the equation becomes 0. Rotations keep lengths, so the squared error of
 * any solution stays the same, and at the end only the triangle is left to
 * solve.
 *
 * Parameters:
 *   problem  - the problem
 *   equation - `unknowns` coefficients followed by `targets` right-hand
 *              sides; overwritten
 */
void least_squares_add(LeastSquares *problem, double *equation)
{
    int n = problem->unknowns, width = n + problem->targets;

    for (int i = 0; i < n; i++) {
        double *row = problem->R + i * width;

        if (equation[i] == 0.0)
            continue;

        double length = hypot(row[i], equation[i]);
        double c = row[i] / length, s = equation[i] / length;
        for (int k = i; k < width; k++) {
            double top = row[k], bottom = equation[k];

            row[k] = c * top + s * bottom;
            equation[k] = -s * top + c * bottom;
        }
    }
}

/*
 * Add a penalty on the size of the first unknowns (ridge regression).
 *
 * Purpose: keep the weights small. An exact fit can need huge weights that
 * cancel each other and amplify any error in the inputs. With this penalty
 * the quantity minimized is the mean squared error over `samples`
 * equations plus ridge times the sum of the squared unknowns 0 .. count - 1.
 * It is added as one extra equation per unknown,
 * sqrt(ridge * samples) * unknown = 0.
 *
 * Parameters:
 *   problem - the problem
 *   count   - number of penalized unknowns, from the first; a bias placed
 *             after them stays free
 *   ridge   - penalty, at least 0; 0 adds nothing
 *   samples - number of data equations, which sets the scale of the penalty
 */
void least_squares_add_ridge(LeastSquares *problem, int count,
                             double ridge, int samples)
{
    int width = problem->unknowns + problem->targets;
    double *equation;

    if (ridge <= 0.0)
        return;

    equation = malloc((size_t)width * sizeof(double));
    if (!equation) {
        fprintf(stderr, "Out of memory\n");
        exit(EXIT_FAILURE);
    }
    for (int i = 0; i < count; i++) {
        for (int k = 0; k < width; k++)
            equation[k] = 0.0;
        equation[i] = sqrt(ridge * samples);
        least_squares_add(problem, equation);
    }
    free(equation);
}

/*
 * Solve the triangle by back substitution.
 *
 * Purpose: last step of least squares. Unknowns whose diagonal element is
 * negligible are set to 0, so a constant series or more unknowns than the
 * data can determine still give a usable solution.
 *
 * Parameters:
 *   problem  - the problem, after all equations were added
 *   solution - receives unknowns x targets numbers: row i holds unknown i,
 *              column j belongs to target j
 */
void least_squares_solve(const LeastSquares *problem, double *solution)
{
    int n = problem->unknowns, targets = problem->targets;
    int width = n + targets;
    double largest = 0.0;

    for (int i = 0; i < n; i++)
        if (fabs(problem->R[i * width + i]) > largest)
            largest = fabs(problem->R[i * width + i]);

    for (int j = 0; j < targets; j++) {
        for (int i = n - 1; i >= 0; i--) {
            const double *row = problem->R + i * width;
            double sum = row[n + j];

            for (int k = i + 1; k < n; k++)
                sum -= row[k] * solution[k * targets + j];
            solution[i * targets + j] =
                fabs(row[i]) > RANK_TOLERANCE * largest ? sum / row[i] : 0.0;
        }
    }
}

/*
 * Release a problem's memory.
 *
 * Purpose: pair with least_squares_init.
 *
 * Parameters:
 *   problem - the problem
 */
void least_squares_free(LeastSquares *problem)
{
    free(problem->R);
    problem->R = NULL;
}
