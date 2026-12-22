/*
 * LSTM and GRU time-series example in plain C
 * ===========================================
 *
 * C counterpart of lstm_gru.py: train an LSTM or a GRU to predict the next
 * value of a time series from the previous N values. Backpropagation
 * Through Time, gradient clipping and Adam are written out by hand.
 *
 * The series is read from a CSV file (default ../data/timeseries.csv, see
 * ../common/timeseries.h for the format). The first part is used for training
 * and the rest for testing (--train-ratio, default 0.9). Values are
 * normalized with the training mean and standard deviation, so the MSE shown
 * is in normalized units and predictions are in the file's units.
 *
 * The learned parameters and test predictions are saved in ../results (see
 * ../common/results.h). --predict runs the models on a new series, and --load
 * uses saved parameters instead of training. --forecast N continues the
 * series by N values, each predicted from the ones before. --rollout K trains
 * for that use: every training window predicts K values in a row, each fed
 * back as input, and the loss is the squared error averaged over the K steps
 * (default 1, plain next-value training). The parameter files differ from
 * those of lstm_gru.py, because PyTorch arranges its weights differently.
 * With --history FILE, training of one model (--model lstm or --model gru)
 * is also recorded for the viewer in ../viewer (see ../common/history.h);
 * --history-every N sets the interval in epochs.
 *
 * Build (from this folder):
 *     gcc -std=c99 -O2 -Wall -Wextra lstm_gru.c ../common/timeseries.c \
 *         ../common/results.c ../common/cli.c ../common/history.c \
 *         -o lstm_gru -lm
 *
 * Run:
 *     ./lstm_gru                  (trains both, one after the other)
 *     ./lstm_gru --model lstm
 *     ./lstm_gru --model gru
 *     ./lstm_gru --model gru --history ../results/gru_history.jsonl
 *     ./lstm_gru --model both --hidden-size 32 --sequence-length 50 --epochs 100
 *     ./lstm_gru --grad-check          (compare BPTT with numerical gradients)
 *     ./lstm_gru --data other.csv --train-ratio 0.8
 *     ./lstm_gru --model gru --forecast 50
 *     ./lstm_gru --model gru --rollout 10 --forecast 50
 *     ./lstm_gru --rollout 3 --grad-check
 *     ./lstm_gru --load ../results/gru_c_timeseries_params.txt \
 *         --predict ../data/timeseries.csv
 *
 * LSTM, with v_t = [x_t, h_{t-1}]:
 *     f_t = sigmoid(W_f v_t + b_f)          forget gate
 *     i_t = sigmoid(W_i v_t + b_i)          input gate
 *     g_t = tanh   (W_g v_t + b_g)          candidate cell state
 *     o_t = sigmoid(W_o v_t + b_o)          output gate
 *     c_t = f_t * c_{t-1} + i_t * g_t
 *     h_t = o_t * tanh(c_t)
 *
 * GRU (reset gate applied after the matrix product, as in PyTorch):
 *     r_t = sigmoid(W_r v_t + b_r)          reset gate
 *     z_t = sigmoid(W_z v_t + b_z)          update gate
 *     n_t = tanh(W_nx x_t + r_t * (W_nh h_{t-1}) + b_n)    candidate state
 *     h_t = (1 - z_t) * n_t + z_t * h_{t-1}
 *
 * Both:
 *     y = W_y h_T + b_y
 *
 * Rollout over K steps, with window w_0 = [x_1 .. x_T]:
 *     p_k = network(w_k),   w_{k+1} = [w_k without its first value, p_k]
 *     L = (1/K) sum_k (p_k - target_k)^2
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/cli.h"
#include "../common/history.h"
#include "../common/results.h"
#include "../common/timeseries.h"

#define DEFAULT_TRAIN_RATIO 0.9
#define MAX_HIDDEN 1024
/* Largest number of predicted steps one training window may roll out. */
#define MAX_ROLLOUT 1000
/* Every epoch is recorded: a run has few epochs. */
#define DEFAULT_HISTORY_EVERY 1

/* Order of the weight blocks inside each cell type. */
enum { LSTM_F, LSTM_I, LSTM_G, LSTM_O, LSTM_GATES };
enum { GRU_R, GRU_Z, GRU_N, GRU_GATES };

typedef enum { MODEL_LSTM, MODEL_GRU } ModelType;

/* Gate names for the history header, in the order of the enums above. */
static const char *const LSTM_GATE_NAMES[] = {
    "forget", "input", "candidate", "output"
};
static const char *const GRU_GATE_NAMES[] = {"reset", "update", "candidate"};

typedef struct {
    ModelType type;
    int gates;           /* G: 4 for LSTM, 3 for GRU */
    int hidden;          /* H */
    int v_size;          /* V: 1 input feature + H */
    int seq_len;         /* T */
    int rollout;         /* K: values predicted in a row per window */
    int param_count;

    /* All parameters live in one array so Adam and clipping are simple loops.
     * Layout: W[G][H][V], b[G][H], W_y[H], b_y */
    double *params, *grads, *adam_m, *adam_v;
    long adam_step;

    /* Per-time-step values saved by the forward pass for BPTT. */
    double *v;           /* T x V */
    double *gate;        /* T x G x H */
    double *h;           /* (T + 1) x H; row 0 is the zero initial state */
    double *c;           /* LSTM only: (T + 1) x H cell states */
    double *q;           /* GRU only: T x H, q_t = W_nh h_{t-1} */

    /* BPTT scratch space. */
    double *dh, *dc, *dv;

    /* Rollout: the input window followed by the K predictions made from it,
     * so step k reads chain[k .. k + T - 1], and the loss gradient for each
     * element of chain. */
    double *chain;       /* T + K */
    double *d_chain;     /* T + K */
} Network;

/*
 * Allocate zeroed memory or exit.
 *
 * Purpose: keep allocation error handling in one place.
 *
 * Parameters:
 *   count - number of elements
 *   size  - bytes per element
 *
 * Returns: the new block, which the caller frees.
 */
static void *xcalloc(size_t count, size_t size)
{
    void *p = calloc(count, size);
    if (!p) {
        fprintf(stderr, "Out of memory\n");
        exit(EXIT_FAILURE);
    }
    return p;
}

/*
 * Logistic sigmoid.
 *
 * Purpose: activation of the gates.
 *
 * Parameters:
 *   x - pre-activation value
 *
 * Returns: a value between 0 and 1.
 */
static double sigmoid(double x)
{
    return 1.0 / (1.0 + exp(-x));
}

/*
 * Draw a uniform random number.
 *
 * Purpose: initialize parameters.
 *
 * Parameters:
 *   low  - lower bound
 *   high - upper bound
 *
 * Returns: a value between low and high.
 */
static double uniform(double low, double high)
{
    return low + (high - low) * (rand() / (double)RAND_MAX);
}

/*
 * Locate a gate's weight matrix.
 *
 * Purpose: index into the flat parameter and gradient arrays.
 *
 * Parameters:
 *   m    - the network
 *   gate - gate index (LSTM_* or GRU_*)
 *
 * Returns: offset of the first weight of that gate.
 */
static int w_offset(const Network *m, int gate)
{
    return gate * m->hidden * m->v_size;
}

/*
 * Locate a gate's bias vector.
 *
 * Purpose: index into the flat parameter and gradient arrays.
 *
 * Parameters:
 *   m    - the network
 *   gate - gate index (LSTM_* or GRU_*)
 *
 * Returns: offset of the first bias of that gate.
 */
static int b_offset(const Network *m, int gate)
{
    return m->gates * m->hidden * m->v_size + gate * m->hidden;
}

/*
 * Locate the output weights.
 *
 * Purpose: index into the flat parameter and gradient arrays.
 *
 * Parameters:
 *   m - the network
 *
 * Returns: offset of W_y.
 */
static int wy_offset(const Network *m)
{
    return b_offset(m, m->gates);
}

/*
 * Locate the output bias.
 *
 * Purpose: index into the flat parameter and gradient arrays.
 *
 * Parameters:
 *   m - the network
 *
 * Returns: offset of b_y.
 */
static int by_offset(const Network *m)
{
    return wy_offset(m) + m->hidden;
}

/*
 * Allocate and randomly initialize a network.
 *
 * Purpose: prepare an LSTM or GRU before training.
 *
 * Parameters:
 *   m       - network to set up
 *   type    - MODEL_LSTM or MODEL_GRU
 *   hidden  - number of hidden units
 *   seq_len - number of time steps per input
 *   rollout - values predicted in a row per training window, 1 for plain
 *             next-value training
 */
static void network_init(Network *m, ModelType type, int hidden, int seq_len,
                         int rollout)
{
    int H = hidden, V = hidden + 1, T = seq_len;
    int G = (type == MODEL_LSTM) ? LSTM_GATES : GRU_GATES;

    m->type = type;
    m->gates = G;
    m->hidden = H;
    m->v_size = V;
    m->seq_len = T;
    m->rollout = rollout;
    m->param_count = G * H * (V + 1) + H + 1;
    m->adam_step = 0;

    m->params = xcalloc(m->param_count, sizeof(double));
    m->grads = xcalloc(m->param_count, sizeof(double));
    m->adam_m = xcalloc(m->param_count, sizeof(double));
    m->adam_v = xcalloc(m->param_count, sizeof(double));

    m->v = xcalloc((size_t)T * V, sizeof(double));
    m->gate = xcalloc((size_t)T * G * H, sizeof(double));
    m->h = xcalloc((size_t)(T + 1) * H, sizeof(double));
    m->c = xcalloc((size_t)(T + 1) * H, sizeof(double));
    m->q = xcalloc((size_t)T * H, sizeof(double));

    m->dh = xcalloc(H, sizeof(double));
    m->dc = xcalloc(H, sizeof(double));
    m->dv = xcalloc(V, sizeof(double));

    m->chain = xcalloc((size_t)T + rollout, sizeof(double));
    m->d_chain = xcalloc((size_t)T + rollout, sizeof(double));

    /* Same uniform(-1/sqrt(H), 1/sqrt(H)) initialization range as PyTorch. */
    double limit = 1.0 / sqrt((double)H);
    for (int p = 0; p < m->param_count; p++)
        m->params[p] = uniform(-limit, limit);
}

/*
 * Release a network's memory.
 *
 * Purpose: pair with network_init.
 *
 * Parameters:
 *   m - the network
 */
static void network_free(Network *m)
{
    free(m->params);
    free(m->grads);
    free(m->adam_m);
    free(m->adam_v);
    free(m->v);
    free(m->gate);
    free(m->h);
    free(m->c);
    free(m->q);
    free(m->dh);
    free(m->dc);
    free(m->dv);
    free(m->chain);
    free(m->d_chain);
}

/*
 * Compute b[j] + W[j] . v for one unit of one gate.
 *
 * Purpose: shared pre-activation of all gates.
 *
 * Parameters:
 *   m    - the network
 *   gate - gate index
 *   j    - hidden unit
 *   v    - input vector [x_t, h_{t-1}]
 *
 * Returns: the pre-activation value.
 */
static double affine(const Network *m, int gate, int j, const double *v)
{
    const double *W = m->params + w_offset(m, gate) + j * m->v_size;
    double sum = m->params[b_offset(m, gate) + j];

    for (int n = 0; n < m->v_size; n++)
        sum += W[n] * v[n];
    return sum;
}

/*
 * Run one LSTM time step.
 *
 * Purpose: compute gates, cell state and hidden state at time t.
 *
 * Parameters:
 *   m - the network, with v filled for step t
 *   t - time step
 */
static void lstm_step(Network *m, int t)
{
    int H = m->hidden;
    const double *v = m->v + t * m->v_size;
    double *gate = m->gate + t * m->gates * H;
    const double *c_prev = m->c + t * H;
    double *c = m->c + (t + 1) * H;
    double *h = m->h + (t + 1) * H;

    for (int j = 0; j < H; j++) {
        double f = sigmoid(affine(m, LSTM_F, j, v));
        double i = sigmoid(affine(m, LSTM_I, j, v));
        double g = tanh(affine(m, LSTM_G, j, v));
        double o = sigmoid(affine(m, LSTM_O, j, v));

        gate[LSTM_F * H + j] = f;
        gate[LSTM_I * H + j] = i;
        gate[LSTM_G * H + j] = g;
        gate[LSTM_O * H + j] = o;

        c[j] = f * c_prev[j] + i * g;
        h[j] = o * tanh(c[j]);
    }
}

/*
 * Run one GRU time step.
 *
 * Purpose: compute gates and hidden state at time t.
 *
 * Parameters:
 *   m - the network, with v filled for step t
 *   t - time step
 */
static void gru_step(Network *m, int t)
{
    int H = m->hidden, V = m->v_size;
    const double *v = m->v + t * V;
    double *gate = m->gate + t * m->gates * H;
    double *q = m->q + t * H;
    const double *h_prev = m->h + t * H;
    double *h = m->h + (t + 1) * H;

    for (int j = 0; j < H; j++) {
        double r = sigmoid(affine(m, GRU_R, j, v));
        double z = sigmoid(affine(m, GRU_Z, j, v));

        /* The candidate resets only the recurrent part of its input. */
        const double *Wn = m->params + w_offset(m, GRU_N) + j * V;
        q[j] = 0.0;
        for (int k = 0; k < H; k++)
            q[j] += Wn[1 + k] * h_prev[k];

        double n = tanh(Wn[0] * v[0] + r * q[j]
                        + m->params[b_offset(m, GRU_N) + j]);

        gate[GRU_R * H + j] = r;
        gate[GRU_Z * H + j] = z;
        gate[GRU_N * H + j] = n;

        h[j] = (1.0 - z) * n + z * h_prev[j];
    }
}

/*
 * Process one input window.
 *
 * Purpose: predict the next value of the series.
 *
 * Parameters:
 *   m - the network
 *   x - seq_len consecutive values
 *
 * Returns: the predicted next value.
 */
static double network_forward(Network *m, const double *x)
{
    int H = m->hidden;

    for (int t = 0; t < m->seq_len; t++) {
        double *v = m->v + t * m->v_size;

        v[0] = x[t];
        memcpy(v + 1, m->h + t * H, H * sizeof(double));

        if (m->type == MODEL_LSTM)
            lstm_step(m, t);
        else
            gru_step(m, t);
    }

    const double *h_last = m->h + m->seq_len * H;
    const double *Wy = m->params + wy_offset(m);
    double y = m->params[by_offset(m)];
    for (int j = 0; j < H; j++)
        y += Wy[j] * h_last[j];
    return y;
}

/*
 * Backpropagate through one unit of one gate.
 *
 * Purpose: accumulate its weight and bias gradients and pass the gradient
 * back to the input v.
 *
 * Parameters:
 *   m     - the network
 *   gate  - gate index
 *   j     - hidden unit
 *   delta - gradient at the pre-activation
 *   v     - input vector of the step
 */
static void backprop_affine(Network *m, int gate, int j, double delta,
                            const double *v)
{
    const double *W = m->params + w_offset(m, gate) + j * m->v_size;
    double *dW = m->grads + w_offset(m, gate) + j * m->v_size;

    m->grads[b_offset(m, gate) + j] += delta;
    for (int n = 0; n < m->v_size; n++) {
        dW[n] += delta * v[n];
        m->dv[n] += W[n] * delta;
    }
}

/*
 * Backpropagate one LSTM time step.
 *
 * Purpose: part of BPTT. On entry m->dh and m->dc hold the gradients for h_t
 * and c_t; on exit those for t - 1.
 *
 * Parameters:
 *   m - the network
 *   t - time step
 */
static void lstm_step_backward(Network *m, int t)
{
    int H = m->hidden;
    const double *v = m->v + t * m->v_size;
    const double *gate = m->gate + t * m->gates * H;
    const double *c_prev = m->c + t * H;
    const double *c = m->c + (t + 1) * H;

    memset(m->dv, 0, m->v_size * sizeof(double));

    for (int j = 0; j < H; j++) {
        double f = gate[LSTM_F * H + j];
        double i = gate[LSTM_I * H + j];
        double g = gate[LSTM_G * H + j];
        double o = gate[LSTM_O * H + j];
        double tanh_c = tanh(c[j]);

        double dc = m->dc[j] + m->dh[j] * o * (1.0 - tanh_c * tanh_c);
        double d_o = m->dh[j] * tanh_c * o * (1.0 - o);

        backprop_affine(m, LSTM_F, j, dc * c_prev[j] * f * (1.0 - f), v);
        backprop_affine(m, LSTM_I, j, dc * g * i * (1.0 - i), v);
        backprop_affine(m, LSTM_G, j, dc * i * (1.0 - g * g), v);
        backprop_affine(m, LSTM_O, j, d_o, v);

        m->dc[j] = dc * f;   /* flows to c_{t-1} */
    }

    /* v = [x_t, h_{t-1}], so the tail of dv flows to h_{t-1}. */
    memcpy(m->dh, m->dv + 1, H * sizeof(double));
}

/*
 * Backpropagate one GRU time step.
 *
 * Purpose: part of BPTT. On entry m->dh holds the gradient for h_t; on exit
 * that for h_{t-1}.
 *
 * Parameters:
 *   m - the network
 *   t - time step
 */
static void gru_step_backward(Network *m, int t)
{
    int H = m->hidden, V = m->v_size;
    const double *v = m->v + t * V;
    const double *gate = m->gate + t * m->gates * H;
    const double *q = m->q + t * H;
    const double *h_prev = m->h + t * H;

    memset(m->dv, 0, V * sizeof(double));

    for (int j = 0; j < H; j++) {
        double r = gate[GRU_R * H + j];
        double z = gate[GRU_Z * H + j];
        double n = gate[GRU_N * H + j];

        double d_n = m->dh[j] * (1.0 - z) * (1.0 - n * n);
        double d_z = m->dh[j] * (h_prev[j] - n) * z * (1.0 - z);
        double d_r = d_n * q[j] * r * (1.0 - r);

        backprop_affine(m, GRU_R, j, d_r, v);
        backprop_affine(m, GRU_Z, j, d_z, v);

        /* Candidate weights: input column first, then recurrent columns. */
        const double *Wn = m->params + w_offset(m, GRU_N) + j * V;
        double *dWn = m->grads + w_offset(m, GRU_N) + j * V;

        m->grads[b_offset(m, GRU_N) + j] += d_n;
        dWn[0] += d_n * v[0];
        m->dv[0] += Wn[0] * d_n;
        for (int k = 0; k < H; k++) {
            dWn[1 + k] += d_n * r * h_prev[k];
            m->dv[1 + k] += Wn[1 + k] * d_n * r;
        }

        /* Direct path from h_t to h_{t-1} through the update gate. */
        m->dv[1 + j] += m->dh[j] * z;
    }

    memcpy(m->dh, m->dv + 1, H * sizeof(double));
}

/*
 * Backpropagation Through Time.
 *
 * Purpose: add the gradients of the most recent forward pass to m->grads,
 * and the gradients of its input values to dx, which rollout training needs
 * because those inputs can be earlier predictions.
 *
 * Parameters:
 *   m  - the network
 *   dy - derivative of the loss with respect to the prediction
 *   dx - seq_len values; the derivative for input x_t is added to dx[t]
 */
static void network_backward(Network *m, double dy, double *dx)
{
    int H = m->hidden, T = m->seq_len;
    const double *h_last = m->h + T * H;
    const double *Wy = m->params + wy_offset(m);
    double *dWy = m->grads + wy_offset(m);

    m->grads[by_offset(m)] += dy;
    for (int j = 0; j < H; j++) {
        dWy[j] += dy * h_last[j];
        m->dh[j] = dy * Wy[j];
        m->dc[j] = 0.0;
    }

    for (int t = T - 1; t >= 0; t--) {
        if (m->type == MODEL_LSTM)
            lstm_step_backward(m, t);
        else
            gru_step_backward(m, t);

        /* v = [x_t, h_{t-1}], so the head of dv belongs to x_t. */
        dx[t] += m->dv[0];
    }
}

/*
 * Predict rollout values in a row after one window.
 *
 * Purpose: rollout training and evaluation. Each prediction joins the input
 * of the next step, as in --forecast, so the network learns to cope with its
 * own errors. On return m->chain holds the window followed by the
 * predictions, and the forward values of the last step are still saved.
 *
 * Parameters:
 *   m      - the network
 *   window - seq_len consecutive values
 */
static void rollout_forward(Network *m, const double *window)
{
    int T = m->seq_len;

    memcpy(m->chain, window, T * sizeof(double));
    for (int k = 0; k < m->rollout; k++)
        m->chain[T + k] = network_forward(m, m->chain + k);
}

/*
 * Mean squared error of the predictions of the last rollout_forward.
 *
 * Purpose: the loss of one training window.
 *
 * Parameters:
 *   m       - the network, after rollout_forward
 *   targets - rollout real values that follow the window
 *
 * Returns: the squared error averaged over the rollout steps.
 */
static double rollout_error(const Network *m, const double *targets)
{
    double total = 0.0;

    for (int k = 0; k < m->rollout; k++) {
        double error = m->chain[m->seq_len + k] - targets[k];
        total += error * error;
    }
    return total / m->rollout;
}

/*
 * Backpropagate the loss of the last rollout_forward through every step.
 *
 * Purpose: add the gradients of rollout_error, multiplied by weight, to
 * m->grads. Prediction k gets its gradient from its own error and from every
 * later step whose input it was, so the steps are visited last to first.
 * Only the last step's forward values are saved, so the others are computed
 * again just before their backward pass.
 *
 * Parameters:
 *   m       - the network, after rollout_forward
 *   targets - rollout real values that follow the window
 *   weight  - factor of this window's loss, 1 / batch size for a batch mean
 */
static void rollout_backward(Network *m, const double *targets, double weight)
{
    int T = m->seq_len, K = m->rollout;

    memset(m->d_chain, 0, (T + K) * sizeof(double));
    for (int k = K - 1; k >= 0; k--) {
        if (k < K - 1)
            network_forward(m, m->chain + k);

        double error = m->chain[T + k] - targets[k];
        double dy = m->d_chain[T + k] + weight * 2.0 * error / K;
        network_backward(m, dy, m->d_chain + k);
    }
}

/*
 * Limit the overall gradient norm.
 *
 * Purpose: prevent exploding gradients.
 *
 * Parameters:
 *   m        - the network
 *   max_norm - largest allowed L2 norm
 */
static void clip_gradients(Network *m, double max_norm)
{
    double sum = 0.0;
    for (int p = 0; p < m->param_count; p++)
        sum += m->grads[p] * m->grads[p];

    double scale = max_norm / (sqrt(sum) + 1e-6);
    if (scale < 1.0)
        for (int p = 0; p < m->param_count; p++)
            m->grads[p] *= scale;
}

/*
 * Apply one Adam optimizer step.
 *
 * Purpose: update all parameters from m->grads.
 *
 * Parameters:
 *   m             - the network
 *   learning_rate - step size
 */
static void adam_update(Network *m, double learning_rate)
{
    const double beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8;

    m->adam_step++;
    double correction1 = 1.0 - pow(beta1, (double)m->adam_step);
    double correction2 = 1.0 - pow(beta2, (double)m->adam_step);

    for (int p = 0; p < m->param_count; p++) {
        double g = m->grads[p];
        m->adam_m[p] = beta1 * m->adam_m[p] + (1.0 - beta1) * g;
        m->adam_v[p] = beta2 * m->adam_v[p] + (1.0 - beta2) * g * g;
        m->params[p] -= learning_rate * (m->adam_m[p] / correction1)
                      / (sqrt(m->adam_v[p] / correction2) + epsilon);
    }
}

/*
 * Mean squared error over a range of the series.
 *
 * Purpose: measure prediction quality with the training loss: every window
 * predicts rollout values in a row, and the error is averaged over them.
 *
 * Parameters:
 *   m      - the network
 *   series - normalized series
 *   start  - first predicted index, at least seq_len
 *   stop   - one past the last index a prediction may reach; at least
 *            start + rollout
 *
 * Returns: the mean squared error.
 */
static double evaluate(Network *m, const double *series, int start, int stop)
{
    int window_count = stop - start - m->rollout + 1;
    double total = 0.0;

    for (int t = start; t < start + window_count; t++) {
        rollout_forward(m, series + t - m->seq_len);
        total += rollout_error(m, series + t);
    }
    return total / window_count;
}

/*
 * Shuffle an array in place (Fisher-Yates).
 *
 * Purpose: visit training windows in a new order every epoch.
 *
 * Parameters:
 *   values - array to shuffle
 *   count  - number of elements
 */
static void shuffle(int *values, int count)
{
    for (int i = count - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        int tmp = values[i];
        values[i] = values[j];
        values[j] = tmp;
    }
}

/*
 * Write a snapshot of the network to the history file, if one is due.
 *
 * Purpose: let the viewer replay training. The loss is the mean squared
 * error over all training windows with the weights being saved. There is no
 * accuracy, because the task is regression. Each gate is written as its
 * weights from the input, from the previous hidden state, and its bias.
 *
 * Parameters:
 *   history - history to write to, possibly disabled
 *   m       - network to record
 *   epoch   - number of epochs trained so far
 *   epochs  - number of epochs the run will train
 *   series  - normalized series
 *   split   - index of the first test value
 */
static void record_history(const History *history, Network *m, int epoch,
                           int epochs, const double *series, int split)
{
    FILE *file = history->file;
    int H = m->hidden, V = m->v_size;

    if (!history_wanted(history, epoch, epochs))
        return;

    history_begin_snapshot(history, epoch,
                           evaluate(m, series, m->seq_len, split), NAN);
    /* The link into the gated layer is described by the gates; the output
     * layer is an ordinary one. */
    fputs("[],", file);
    history_write_transpose(file, m->params + wy_offset(m), 1, H, H);
    fputs("],\"biases\":[[],", file);
    history_write_numbers(file, m->params + by_offset(m), 1);
    fputs("],\"gates\":[", file);
    for (int g = 0; g < m->gates; g++) {
        const double *W = m->params + w_offset(m, g);

        /* Row j of W holds the weights into unit j: column 0 from the input,
         * the other columns from the previous hidden state. The viewer wants
         * them from source to unit, so both are written transposed. */
        fputs(g ? ",{\"input\":" : "{\"input\":", file);
        history_write_transpose(file, W, H, 1, V);
        fputs(",\"recurrent\":", file);
        history_write_transpose(file, W + 1, H, H, V);
        fputs(",\"bias\":", file);
        history_write_numbers(file, m->params + b_offset(m, g), H);
        fputc('}', file);
    }
    fputs("]}\n", file);
}

/*
 * Train with mini-batches and print progress.
 *
 * Purpose: fit the network to the training part of the series.
 *
 * Parameters:
 *   m             - the network
 *   series        - normalized series
 *   split         - index of the first test value
 *   count         - length of the series
 *   epochs        - passes over the training windows
 *   batch_size    - windows per update
 *   learning_rate - Adam step size
 *   history       - where to record training, possibly disabled
 */
static void train(Network *m, const double *series, int split, int count,
                  int epochs, int batch_size, double learning_rate,
                  History *history)
{
    /* A window's predictions must all lie in the training part. */
    int train_count = split - m->seq_len - m->rollout + 1;
    int *order = xcalloc(train_count, sizeof(int));
    int layers[] = {1, m->hidden, 1};
    int lstm = m->type == MODEL_LSTM;

    history_write_header(history, &(HistoryHeader){
        .network = lstm ? "lstm" : "gru", .task = "series",
        .activation = "sigmoid and tanh", .epochs = epochs,
        .layers = layers, .layer_count = 3, .recurrent = 1,
        .gates = lstm ? LSTM_GATE_NAMES : GRU_GATE_NAMES,
        .gate_count = m->gates});
    record_history(history, m, 0, epochs, series, split);

    for (int i = 0; i < train_count; i++)
        order[i] = m->seq_len + i;       /* target indices */

    for (int epoch = 1; epoch <= epochs; epoch++) {
        double total_loss = 0.0;
        shuffle(order, train_count);

        for (int first = 0; first < train_count; ) {
            int remaining = train_count - first;
            int n = remaining < batch_size ? remaining : batch_size;

            memset(m->grads, 0, m->param_count * sizeof(double));
            for (int s = first; s < first + n; s++) {
                int target = order[s];

                rollout_forward(m, series + target - m->seq_len);
                total_loss += rollout_error(m, series + target);
                rollout_backward(m, series + target, 1.0 / n);
            }

            clip_gradients(m, 1.0);
            adam_update(m, learning_rate);
            first += n;
        }

        if (epoch == 1 || epoch % 5 == 0 || epoch == epochs)
            printf("Epoch %3d/%d | train MSE: %.6f | test MSE: %.6f\n",
                   epoch, epochs, total_loss / train_count,
                   evaluate(m, series, split, count));
        record_history(history, m, epoch, epochs, series, split);
    }

    history_close(history);
    free(order);
}

/*
 * Compare BPTT gradients with finite differences.
 *
 * Purpose: verify the hand-written backward pass, including the gradient that
 * flows back through fed-back predictions when rollout is above 1.
 *
 * Parameters:
 *   m      - freshly initialized network
 *   series - normalized series with at least seq_len + rollout values
 *
 * Returns: 1 if the check passes, else 0.
 */
static int gradient_check(Network *m, const double *series)
{
    const double eps = 1e-5;
    const double *window = series, *targets = series + m->seq_len;
    double worst = 0.0;

    memset(m->grads, 0, m->param_count * sizeof(double));
    rollout_forward(m, window);
    rollout_backward(m, targets, 1.0);

    for (int p = 0; p < m->param_count; p++) {
        double saved = m->params[p];

        m->params[p] = saved + eps;
        rollout_forward(m, window);
        double plus = rollout_error(m, targets);
        m->params[p] = saved - eps;
        rollout_forward(m, window);
        double minus = rollout_error(m, targets);
        m->params[p] = saved;

        double numeric = (plus - minus) / (2.0 * eps);
        double scale = fabs(numeric) + fabs(m->grads[p]);
        double diff = fabs(numeric - m->grads[p]) / (scale > 1e-4 ? scale : 1e-4);
        if (diff > worst)
            worst = diff;
    }

    int passed = worst < 1e-5;
    printf("Gradient check over %d parameters: max relative error %.3e (%s)\n",
           m->param_count, worst, passed ? "PASS" : "FAIL");
    return passed;
}

/*
 * Predict a range of positions and save the results.
 *
 * Purpose: used for the test part and for --predict data. Each value is
 * predicted from the seq_len values before it.
 *
 * Parameters:
 *   m      - trained network
 *   series - normalized series
 *   count  - length of the series
 *   first  - first position to predict, at least seq_len
 *   stop   - one past the last position, at most count + 1
 *   scaler - restores the original scale
 *   path   - CSV file to write
 */
static void save_predictions(Network *m, const double *series, int count,
                             int first, int stop, const Scaler *scaler,
                             const char *path)
{
    double *predictions = xcalloc(stop - first, sizeof(double));

    for (int t = first; t < stop; t++)
        predictions[t - first] =
            network_forward(m, series + t - m->seq_len);

    timeseries_save_predictions(path, series, count, first, predictions,
                                stop - first, scaler);
    free(predictions);
}

/*
 * Predict the value after one window.
 *
 * Purpose: the step timeseries_save_forecast repeats for --forecast.
 *
 * Parameters:
 *   model  - the Network
 *   window - seq_len normalized values
 *
 * Returns: the normalized next value.
 */
static double predict_next(void *model, const double *window)
{
    return network_forward(model, window);
}

/*
 * Forecast values after the end of a series and save them.
 *
 * Purpose: the --forecast option.
 *
 * Parameters:
 *   m      - trained network
 *   series - normalized series, at least seq_len values
 *   count  - length of the series
 *   steps  - number of values to forecast
 *   scaler - restores the original scale
 *   run    - name of the run
 *   data   - the --predict file, or NULL for the training data
 */
static void run_forecast(Network *m, const double *series, int count,
                         int steps, const Scaler *scaler, const char *run,
                         const char *data)
{
    char path[RESULTS_PATH_SIZE];

    results_forecast_path(path, run, data);
    timeseries_save_forecast(path, predict_next, m, series, count, m->seq_len,
                             steps, scaler);
}

/*
 * Save the sizes, normalization, weights and biases.
 *
 * Purpose: let a later run use the model with --load.
 *
 * Parameters:
 *   m      - trained network
 *   scaler - normalization of the training data
 *   run    - name of the run
 */
static void save_params(const Network *m, const Scaler *scaler,
                        const char *run)
{
    int H = m->hidden;
    double hidden = H, seq_len = m->seq_len;
    char path[RESULTS_PATH_SIZE];

    results_params_path(path, run);

    FILE *file = results_create(path);
    params_write_text(file, "network",
                      m->type == MODEL_LSTM ? "lstm_c" : "gru_c");
    params_write_matrix(file, "hidden_size", &hidden, 1, 1, 0);
    params_write_matrix(file, "sequence_length", &seq_len, 1, 1, 0);
    params_write_matrix(file, "mean", &scaler->mean, 1, 1, 0);
    params_write_matrix(file, "std", &scaler->std, 1, 1, 0);
    params_write_matrix(file, "gate_weights", m->params + w_offset(m, 0),
                        m->gates * H, m->v_size, m->v_size);
    params_write_matrix(file, "gate_biases", m->params + b_offset(m, 0),
                        m->gates, H, H);
    params_write_matrix(file, "output_weights", m->params + wy_offset(m),
                        1, H, 0);
    params_write_matrix(file, "output_bias", m->params + by_offset(m),
                        1, 1, 0);
    results_close(file, path);
}

/*
 * Load a model saved by save_params.
 *
 * Purpose: the --load option.
 *
 * Parameters:
 *   m      - receives the network; release with network_free
 *   scaler - receives the normalization
 *   path   - parameter file
 */
static void load_params(Network *m, Scaler *scaler, const char *path)
{
    ParamsReader reader;
    char network[16];

    params_open(&reader, path);
    params_read_text(&reader, "network", network, sizeof(network));

    int is_lstm = strcmp(network, "lstm_c") == 0;
    if (!is_lstm && strcmp(network, "gru_c") != 0)
        params_fail(&reader, "not a C LSTM or GRU, but", network);

    int H = (int)params_read_number(&reader, "hidden_size", 1, MAX_HIDDEN);
    int seq_len = (int)params_read_number(&reader, "sequence_length", 1,
                                          TIMESERIES_MAX_VALUES);
    scaler->mean = params_read_number(&reader, "mean", -1e300, 1e300);
    scaler->std = params_read_number(&reader, "std", 1e-300, 1e300);

    /* Rollout only matters for training. */
    network_init(m, is_lstm ? MODEL_LSTM : MODEL_GRU, H, seq_len, 1);
    params_read_matrix(&reader, "gate_weights", m->params + w_offset(m, 0),
                       m->gates * H, m->v_size, m->v_size);
    params_read_matrix(&reader, "gate_biases", m->params + b_offset(m, 0),
                       m->gates, H, H);
    params_read_matrix(&reader, "output_weights", m->params + wy_offset(m),
                       1, H, 0);
    params_read_matrix(&reader, "output_bias", m->params + by_offset(m),
                       1, 1, 0);
    params_close(&reader);
}

/*
 * Run a trained network on a new series.
 *
 * Purpose: the --predict option.
 *
 * Parameters:
 *   m      - trained network
 *   scaler - normalization of the training data
 *   data   - CSV time series
 *   run    - name of the run
 *   forecast_steps - values to forecast after the series, or 0 for none
 */
static void run_prediction(Network *m, const Scaler *scaler, const char *data,
                           const char *run, int forecast_steps)
{
    int count;
    double *series = timeseries_load_new(data, m->seq_len, scaler, &count);
    char path[RESULTS_PATH_SIZE];

    results_predictions_path(path, run, data);
    save_predictions(m, series, count, m->seq_len, count + 1, scaler, path);
    if (forecast_steps)
        run_forecast(m, series, count, forecast_steps, scaler, run, data);
    free(series);
}

/*
 * Print the command-line help.
 *
 * Purpose: explain the options after bad arguments.
 *
 * Parameters:
 *   program - name the program was started with
 */
static void usage(const char *program)
{
    fprintf(stderr,
            "Usage: %s [--model lstm|gru|both]\n"
            "          [--epochs N] [--batch-size N] [--learning-rate X]\n"
            "          [--hidden-size N] [--sequence-length N] [--rollout K]\n"
            "          [--grad-check]\n"
            "          [--data FILE.csv] [--train-ratio X]\n"
            "          [--history FILE.jsonl [--history-every N]]\n"
            "          [--predict FILE.csv] [--forecast N]\n"
            "       %s --load PARAMS --predict FILE.csv [--forecast N]\n",
            program, program);
}

/*
 * Parse options, load the series, then train or check.
 *
 * Purpose: program entry point.
 *
 * Parameters:
 *   argc - number of arguments
 *   argv - the arguments
 *
 * Returns: EXIT_SUCCESS, or EXIT_FAILURE on any error.
 */
int main(int argc, char **argv)
{
    int epochs = 30, batch_size = 32, hidden = 8, seq_len = 20, rollout = 1;
    int check_only = 0;
    int run_lstm = 1, run_gru = 1;
    double learning_rate = 0.001;
    double train_ratio = DEFAULT_TRAIN_RATIO;
    const char *data_file = TIMESERIES_DEFAULT_FILE;
    const char *load_path = NULL;
    const char *predict_path = NULL;
    int forecast_steps = 0;
    int training_option = 0;
    const char *history_path = NULL;
    int history_every = 0;

    for (int a = 1; a < argc; a++) {
        const char *name = argv[a];

        if (strcmp(name, "--load") != 0 && strcmp(name, "--predict") != 0
            && strcmp(name, "--forecast") != 0)
            training_option = 1;
        if (strcmp(name, "--grad-check") == 0) {
            check_only = 1;
            continue;
        }
        if (a + 1 >= argc) {
            usage(argv[0]);
            return EXIT_FAILURE;
        }

        const char *value = argv[++a];
        if (strcmp(name, "--load") == 0)
            load_path = value;
        else if (strcmp(name, "--predict") == 0)
            predict_path = value;
        else if (strcmp(name, "--forecast") == 0)
            forecast_steps = (int)cli_number(name, value, 1,
                                             TIMESERIES_MAX_FORECAST);
        else if (strcmp(name, "--model") == 0) {
            int both = strcmp(value, "both") == 0;
            run_lstm = both || strcmp(value, "lstm") == 0;
            run_gru = both || strcmp(value, "gru") == 0;
            if (!run_lstm && !run_gru) {
                fprintf(stderr, "Invalid model: %s\n", value);
                usage(argv[0]);
                return EXIT_FAILURE;
            }
        }
        else if (strcmp(name, "--history") == 0)
            history_path = value;
        else if (strcmp(name, "--history-every") == 0)
            history_every = (int)cli_number(name, value, 1, 1000000);
        else if (strcmp(name, "--epochs") == 0)
            epochs = (int)cli_number(name, value, 1, 1000000);
        else if (strcmp(name, "--batch-size") == 0)
            batch_size = (int)cli_number(name, value, 1, TIMESERIES_MAX_VALUES);
        else if (strcmp(name, "--data") == 0)
            data_file = value;
        else if (strcmp(name, "--train-ratio") == 0)
            train_ratio = cli_number(name, value, 0.01, 0.99);
        else if (strcmp(name, "--learning-rate") == 0)
            learning_rate = cli_number(name, value, 1e-12, 10.0);
        else if (strcmp(name, "--hidden-size") == 0)
            hidden = (int)cli_number(name, value, 1, MAX_HIDDEN);
        else if (strcmp(name, "--sequence-length") == 0)
            seq_len = (int)cli_number(name, value, 1, TIMESERIES_MAX_VALUES);
        else if (strcmp(name, "--rollout") == 0)
            rollout = (int)cli_number(name, value, 1, MAX_ROLLOUT);
        else {
            usage(argv[0]);
            return EXIT_FAILURE;
        }
    }

    if (load_path && (training_option || !predict_path)) {
        fprintf(stderr, "Use --load together with --predict only\n");
        return EXIT_FAILURE;
    }
    if (history_every && !history_path) {
        fprintf(stderr, "--history-every needs --history\n");
        return EXIT_FAILURE;
    }
    if (history_path && (check_only || (run_lstm && run_gru))) {
        fprintf(stderr, "--history records one trained model: use --model "
                "lstm or --model gru, without --grad-check\n");
        return EXIT_FAILURE;
    }
    if (check_only && (predict_path || forecast_steps)) {
        fprintf(stderr, "--grad-check does not train a model to predict\n");
        return EXIT_FAILURE;
    }

    if (load_path) {
        Network model;
        Scaler scaler;
        char run[RESULTS_PATH_SIZE];

        load_params(&model, &scaler, load_path);
        results_loaded_run_name(run, load_path);
        run_prediction(&model, &scaler, predict_path, run, forecast_steps);
        network_free(&model);
        return EXIT_SUCCESS;
    }

    int count;
    double *series = timeseries_load(data_file, &count);
    int split = timeseries_split(count, train_ratio);

    /* Training and test part each need a window of predictions. */
    if (split < seq_len + rollout || count - split < rollout) {
        fprintf(stderr,
                "%s: %d values is too few for sequence length %d, rollout %d "
                "and train ratio %g\n", data_file, count, seq_len, rollout,
                train_ratio);
        free(series);
        return EXIT_FAILURE;
    }

    printf("Data: %s | %d values | %d training, %d test\n",
           data_file, count, split, count - split);

    Scaler scaler = scaler_fit(series, split);
    scaler_apply(&scaler, series, count);

    int status = EXIT_SUCCESS;
    for (int type = MODEL_LSTM; type <= MODEL_GRU; type++) {
        if ((type == MODEL_LSTM && !run_lstm) ||
            (type == MODEL_GRU && !run_gru))
            continue;

        const char *label = (type == MODEL_LSTM) ? "LSTM" : "GRU";

        /* Reseed so a model gets the same result alone or with "both". */
        srand(42);

        Network model;
        network_init(&model, (ModelType)type, hidden, seq_len, rollout);

        if (check_only) {
            printf("%s: ", label);
            if (!gradient_check(&model, series))
                status = EXIT_FAILURE;
        } else {
            printf("\nTraining %s on cpu\n", label);
            printf("Trainable parameters: %d\n", model.param_count);
            if (rollout > 1)
                printf("MSE averaged over %d predicted steps per window\n",
                       rollout);
            History history = {0};

            if (history_path)
                history_open(&history, history_path,
                             history_every ? history_every
                                           : DEFAULT_HISTORY_EVERY);
            train(&model, series, split, count, epochs, batch_size,
                  learning_rate, &history);

            printf("\nExample predictions:\n");
            for (int t = split; t < split + 5 && t < count; t++) {
                double y = network_forward(&model, series + t - seq_len);

                printf("  target = % .4f | prediction = % .4f\n",
                       scaler_restore(&scaler, series[t]),
                       scaler_restore(&scaler, y));
            }

            char run[RESULTS_PATH_SIZE], path[RESULTS_PATH_SIZE];

            results_run_name(run, type == MODEL_LSTM ? "lstm" : "gru",
                             data_file);
            printf("\n");
            save_params(&model, &scaler, run);
            results_predictions_path(path, run, NULL);
            save_predictions(&model, series, count, split, count, &scaler,
                             path);
            if (forecast_steps)
                run_forecast(&model, series, count, forecast_steps, &scaler,
                             run, NULL);
            if (predict_path)
                run_prediction(&model, &scaler, predict_path, run,
                               forecast_steps);
        }

        network_free(&model);
    }

    free(series);
    return status;
}
