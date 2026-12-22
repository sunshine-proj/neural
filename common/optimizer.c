/* Implementation of optimizer.h. */

#include "optimizer.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define ADAM_BETA1 0.9
#define ADAM_BETA2 0.999
#define ADAM_EPSILON 1e-8

/*
 * Prepare Adam for a number of parameters.
 *
 * Purpose: allocate the running averages before training.
 *
 * Parameters:
 *   adam  - optimizer to set up; release with adam_free
 *   count - number of parameters
 */
void adam_init(Adam *adam, int count)
{
    adam->count = count;
    adam->step = 0;
    adam->m = calloc(count, sizeof(double));
    adam->v = calloc(count, sizeof(double));
    if (!adam->m || !adam->v) {
        fprintf(stderr, "Out of memory\n");
        exit(EXIT_FAILURE);
    }
}

/*
 * Apply one Adam step.
 *
 * Purpose: move every parameter against its gradient, scaled by the running
 * size of that gradient, so all parameters learn at a similar pace.
 *
 * Parameters:
 *   adam          - the optimizer
 *   params        - adam->count parameters, updated in place
 *   grads         - their gradients
 *   learning_rate - step size
 */
void adam_update(Adam *adam, double *params, const double *grads,
                 double learning_rate)
{
    adam->step++;
    double correction1 = 1.0 - pow(ADAM_BETA1, (double)adam->step);
    double correction2 = 1.0 - pow(ADAM_BETA2, (double)adam->step);

    for (int p = 0; p < adam->count; p++) {
        double g = grads[p];

        adam->m[p] = ADAM_BETA1 * adam->m[p] + (1.0 - ADAM_BETA1) * g;
        adam->v[p] = ADAM_BETA2 * adam->v[p] + (1.0 - ADAM_BETA2) * g * g;
        params[p] -= learning_rate * (adam->m[p] / correction1)
                     / (sqrt(adam->v[p] / correction2) + ADAM_EPSILON);
    }
}

/*
 * Release the optimizer's memory.
 *
 * Purpose: pair with adam_init.
 *
 * Parameters:
 *   adam - the optimizer
 */
void adam_free(Adam *adam)
{
    free(adam->m);
    free(adam->v);
}

/*
 * Limit the overall gradient norm.
 *
 * Purpose: prevent a rare huge gradient from wrecking the weights.
 *
 * Parameters:
 *   grads    - gradients, scaled in place
 *   count    - number of gradients
 *   max_norm - largest allowed L2 norm
 */
void clip_gradients(double *grads, int count, double max_norm)
{
    double sum = 0.0;

    for (int p = 0; p < count; p++)
        sum += grads[p] * grads[p];

    double scale = max_norm / (sqrt(sum) + 1e-6);
    if (scale < 1.0)
        for (int p = 0; p < count; p++)
            grads[p] *= scale;
}
