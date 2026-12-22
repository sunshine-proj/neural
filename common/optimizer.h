/*
 * Adam optimizer and gradient clipping, shared by the C networks.
 *
 * A network keeps all its parameters in one array and its gradients in a
 * second array of the same length, so these work for any network.
 */

#ifndef OPTIMIZER_H
#define OPTIMIZER_H

typedef struct {
    int count;       /* number of parameters */
    double *m, *v;   /* running averages of the gradient and its square */
    long step;       /* updates made so far */
} Adam;

void adam_init(Adam *adam, int count);
void adam_update(Adam *adam, double *params, const double *grads,
                 double learning_rate);
void adam_free(Adam *adam);
void clip_gradients(double *grads, int count, double max_norm);

#endif
