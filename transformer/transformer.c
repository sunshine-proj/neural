/*
 * Transformer for time-series forecasting, in C
 * =============================================
 *
 * C counterpart of transformer.py. Predicts the next H values of a series
 * (--horizon, default 10) at once from the previous N values (--window,
 * default 64). The window is cut into T = N / P patches of P values
 * (--patch, default 4). Every patch becomes a token, a vector of D numbers
 * (--width, default 32), and attention lets each token collect information
 * from all the others:
 *
 *     u          = (x - x_N) / s                 (relative and scaled window)
 *     z_0[t]     = W_in u_patch[t] + b_in + pos[t]      (D numbers per token)
 *     n          = norm(z_l)
 *     Q, K, V    = n W_q, n W_k, n W_v           (query, key and value)
 *     A          = softmax(Q K^T / sqrt(D / h))  (attention weights)
 *     z'         = z_l + (A V) W_o
 *     z_{l+1}    = z' + W_2 relu(W_1 norm(z') + b_1) + b_2     (feed-forward)
 *     prediction = x_N + s (W_out norm(z_L[T]) + b_out)
 *
 * Attention runs in h heads (--heads, default 4), each on its own D / h of
 * the numbers, and the two steps repeat in L layers (--layers, default 2).
 * There is no causal mask: every token lies in the past of the values to
 * predict, so none of them can leak the answer. Choices that make it a
 * better forecaster:
 *
 * - A single value says little, so a token is a patch of values. Fewer
 *   tokens also make attention, whose cost grows with T^2, much cheaper.
 * - s is the root mean square of the window relative to its last value. With
 *   it the network sees the shape of a window, not its level or its size, so
 *   calm and wild periods look alike.
 * - The output layer starts at zero: training starts from the forecast
 *   "repeat the last value" and learns how to improve on it.
 * - All H values come out at once, so a forecast feeds predictions back as
 *   input only once per H values.
 *
 * The series is read from a CSV file (default ../data/timeseries.csv, see
 * ../common/timeseries.h), split into a training and a test part
 * (--train-ratio) and normalized with the training mean and standard
 * deviation. After training the program prints the error of forecasts 1, 10
 * and 50 steps ahead next to that of repeating the last value. --predict,
 * --load and --forecast work as for the other next-value predictors; the
 * predictions file holds the first value of each predicted block. The
 * parameter files are the same as those of transformer.py, so each program
 * can load the other's. There is no --history, because the viewer has no
 * drawing for attention. --grad-check verifies the backward pass.
 *
 * Build (from this folder):
 *     gcc -std=c99 -O2 -Wall -Wextra transformer.c ../common/timeseries.c \
 *         ../common/results.c ../common/cli.c ../common/optimizer.c \
 *         ../common/block_training.c ../common/history.c \
 *         -o transformer -lm
 *
 * Run:
 *     ./transformer
 *     ./transformer --width 64 --layers 3 --forecast 200
 *     ./transformer --grad-check
 *     ./transformer --load ../results/transformer_c_timeseries_params.txt \
 *         --predict ../data/timeseries.csv
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/block_training.h"
#include "../common/cli.h"
#include "../common/results.h"
#include "../common/timeseries.h"

#define NETWORK_NAME "transformer"
#define DEFAULT_WINDOW 64
#define MAX_WINDOW 1000
#define DEFAULT_HORIZON 10
#define MAX_HORIZON 1000
#define DEFAULT_PATCH 4
#define DEFAULT_WIDTH 32
#define MAX_WIDTH 256
#define DEFAULT_HEADS 4
#define DEFAULT_LAYERS 2
#define MAX_LAYERS 8
/* Hidden units of the feed-forward step per number in a token. */
#define FEED_FORWARD_FACTOR 2
/* Keeps layer normalization finite for a token of equal numbers. */
#define NORM_EPSILON 1e-5

/* Sizes of a network. */
typedef struct {
    int window;    /* N, a multiple of patch */
    int horizon;   /* H */
    int patch;     /* P */
    int width;     /* D, a multiple of heads */
    int heads;     /* h */
    int layers;    /* L */
} Sizes;

/* Where the weights of one layer lie inside one flat array. Matrices are
 * stored one unit per row. */
typedef struct {
    double *attention_gain, *attention_bias;  /* D, D */
    double *query, *key, *value, *mix;        /* D x D each */
    double *feed_gain, *feed_bias;            /* D, D */
    double *hidden_weights, *hidden_biases;   /* F x D, F */
    double *feed_weights, *feed_biases;       /* D x F, D */
} LayerWeights;

typedef struct {
    double *input_weights, *input_biases;     /* D x P, D */
    double *positions;                        /* T x D */
    LayerWeights layers[MAX_LAYERS];
    double *output_gain, *output_bias;        /* D, D */
    double *output_weights, *output_biases;   /* H x D, H */
} TransformerWeights;

/* What layer normalization of all tokens computed. */
typedef struct {
    double *normalized;    /* T x D: before gain and bias */
    double *deviation;     /* T */
    double *output;        /* T x D */
} NormValues;

/* Values of one layer in the last forward pass. */
typedef struct {
    NormValues attention_norm;
    double *q, *k, *v;     /* T x D each */
    double *attention;     /* heads x T x T: softmax weights */
    double *collected;     /* T x D: values collected by attention */
    NormValues feed_norm;
    double *hidden;        /* T x F */
} LayerValues;

typedef struct {
    Sizes size;
    int tokens;            /* T */
    int hidden;            /* F: units of the feed-forward step */

    /* Parameters and gradients in two flat arrays, so the shared training
     * code can treat them as one vector. */
    int param_count;
    double *params, *grads;
    TransformerWeights p, g;

    /* Values of the last forward pass, needed by the backward pass. */
    double scale;          /* s */
    double *patches;       /* N: scaled window, one patch after another */
    double *z;             /* T x D: tokens, updated layer by layer */
    LayerValues layers[MAX_LAYERS];
    double *features_normalized, *features;   /* D each: last token */
    double features_deviation;

    /* Scratch space of the backward pass. */
    double *d_z;                    /* T x D: gradient for the tokens */
    double *d_x;                    /* T x D: for a normalized input */
    double *d_q, *d_k, *d_v;        /* T x D each */
    double *d_collected;            /* T x D */
    double *d_hidden;               /* F */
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
 * Fill an array with uniform random numbers.
 *
 * Purpose: initialize weights in the usual range
 * -1/sqrt(fan_in) to 1/sqrt(fan_in).
 *
 * Parameters:
 *   values - array to fill
 *   count  - number of elements
 *   fan_in - inputs of each unit
 */
static void fill_uniform(double *values, int count, int fan_in)
{
    double limit = 1.0 / sqrt(fan_in);

    for (int i = 0; i < count; i++)
        values[i] = limit * (2.0 * rand() / (double)RAND_MAX - 1.0);
}

/*
 * Set all elements of an array to one value.
 *
 * Purpose: initialize the gains of layer normalization.
 *
 * Parameters:
 *   values - array to fill
 *   count  - number of elements
 *   value  - the value
 */
static void fill(double *values, int count, double value)
{
    for (int i = 0; i < count; i++)
        values[i] = value;
}

/*
 * Take the next part of a flat array.
 *
 * Purpose: lay out weights one after another.
 *
 * Parameters:
 *   next  - start of the free part; moved past the part taken
 *   count - numbers to take
 *
 * Returns: the start of the part taken.
 */
static double *take(double **next, int count)
{
    double *part = *next;

    *next += count;
    return part;
}

/*
 * Point the weight names into a flat array.
 *
 * Purpose: give the parameters and their gradients the same layout, in the
 * order of the parameter file.
 *
 * Parameters:
 *   w    - receives the pointers
 *   base - flat array of the network's param_count numbers
 *   m    - the network, with its sizes set
 */
static void point_weights(TransformerWeights *w, double *base,
                          const Network *m)
{
    int D = m->size.width, F = m->hidden, H = m->size.horizon;
    double *next = base;

    w->input_weights = take(&next, D * m->size.patch);
    w->input_biases = take(&next, D);
    w->positions = take(&next, m->tokens * D);
    for (int l = 0; l < m->size.layers; l++) {
        LayerWeights *layer = &w->layers[l];

        layer->attention_gain = take(&next, D);
        layer->attention_bias = take(&next, D);
        layer->query = take(&next, D * D);
        layer->key = take(&next, D * D);
        layer->value = take(&next, D * D);
        layer->mix = take(&next, D * D);
        layer->feed_gain = take(&next, D);
        layer->feed_bias = take(&next, D);
        layer->hidden_weights = take(&next, F * D);
        layer->hidden_biases = take(&next, F);
        layer->feed_weights = take(&next, D * F);
        layer->feed_biases = take(&next, D);
    }
    w->output_gain = take(&next, D);
    w->output_bias = take(&next, D);
    w->output_weights = take(&next, H * D);
    w->output_biases = take(&next, H);
}

/*
 * Count the parameters of a network.
 *
 * Purpose: size of the flat arrays; the same sum as in point_weights.
 *
 * Parameters:
 *   m - the network, with its sizes set
 *
 * Returns: the number of parameters.
 */
static int count_params(const Network *m)
{
    int D = m->size.width, F = m->hidden, H = m->size.horizon;
    int input = D * m->size.patch + D + m->tokens * D;
    int layer = 4 * D + 4 * D * D + 2 * D * F + F + D;
    int output = 2 * D + H * D + H;

    return input + m->size.layers * layer + output;
}

/*
 * Give the weights their starting values.
 *
 * Purpose: random weights, normalization that changes nothing, and a zero
 * output layer.
 *
 * Parameters:
 *   m - the network, with zeroed parameters
 */
static void init_weights(Network *m)
{
    int D = m->size.width, F = m->hidden, P = m->size.patch;

    fill_uniform(m->p.input_weights, D * P, P);
    fill_uniform(m->p.input_biases, D, P);
    fill_uniform(m->p.positions, m->tokens * D, D);
    for (int l = 0; l < m->size.layers; l++) {
        LayerWeights *w = &m->p.layers[l];

        fill(w->attention_gain, D, 1.0);
        fill_uniform(w->query, D * D, D);
        fill_uniform(w->key, D * D, D);
        fill_uniform(w->value, D * D, D);
        fill_uniform(w->mix, D * D, D);
        fill(w->feed_gain, D, 1.0);
        fill_uniform(w->hidden_weights, F * D, D);
        fill_uniform(w->hidden_biases, F, D);
        fill_uniform(w->feed_weights, D * F, F);
    }
    fill(m->p.output_gain, D, 1.0);
}

/*
 * Allocate the values of one normalization.
 *
 * Purpose: part of network_init.
 *
 * Parameters:
 *   norm   - receives the arrays; release with norm_free
 *   tokens - T
 *   width  - D
 */
static void norm_init(NormValues *norm, int tokens, int width)
{
    norm->normalized = xcalloc((size_t)tokens * width, sizeof(double));
    norm->deviation = xcalloc(tokens, sizeof(double));
    norm->output = xcalloc((size_t)tokens * width, sizeof(double));
}

/*
 * Release the values of one normalization.
 *
 * Purpose: pair with norm_init.
 *
 * Parameters:
 *   norm - the values
 */
static void norm_free(NormValues *norm)
{
    free(norm->normalized);
    free(norm->deviation);
    free(norm->output);
}

/*
 * Allocate a network with random weights and a zero output layer.
 *
 * Purpose: the starting point of training, and the shape of the parameters
 * for --load.
 *
 * Parameters:
 *   m    - network to set up; release with network_free
 *   size - its sizes, accepted by size_error
 */
static void network_init(Network *m, const Sizes *size)
{
    int T = size->window / size->patch, D = size->width;
    size_t token_values = (size_t)T * D;

    m->size = *size;
    m->tokens = T;
    m->hidden = FEED_FORWARD_FACTOR * D;
    m->param_count = count_params(m);
    m->params = xcalloc(m->param_count, sizeof(double));
    m->grads = xcalloc(m->param_count, sizeof(double));
    point_weights(&m->p, m->params, m);
    point_weights(&m->g, m->grads, m);
    init_weights(m);

    m->patches = xcalloc(size->window, sizeof(double));
    m->z = xcalloc(token_values, sizeof(double));
    for (int l = 0; l < size->layers; l++) {
        LayerValues *values = &m->layers[l];

        norm_init(&values->attention_norm, T, D);
        values->q = xcalloc(token_values, sizeof(double));
        values->k = xcalloc(token_values, sizeof(double));
        values->v = xcalloc(token_values, sizeof(double));
        values->attention = xcalloc((size_t)size->heads * T * T,
                                    sizeof(double));
        values->collected = xcalloc(token_values, sizeof(double));
        norm_init(&values->feed_norm, T, D);
        values->hidden = xcalloc((size_t)T * m->hidden, sizeof(double));
    }
    m->features_normalized = xcalloc(D, sizeof(double));
    m->features = xcalloc(D, sizeof(double));

    m->d_z = xcalloc(token_values, sizeof(double));
    m->d_x = xcalloc(token_values, sizeof(double));
    m->d_q = xcalloc(token_values, sizeof(double));
    m->d_k = xcalloc(token_values, sizeof(double));
    m->d_v = xcalloc(token_values, sizeof(double));
    m->d_collected = xcalloc(token_values, sizeof(double));
    m->d_hidden = xcalloc(m->hidden, sizeof(double));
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
    free(m->patches);
    free(m->z);
    for (int l = 0; l < m->size.layers; l++) {
        LayerValues *values = &m->layers[l];

        norm_free(&values->attention_norm);
        free(values->q);
        free(values->k);
        free(values->v);
        free(values->attention);
        free(values->collected);
        norm_free(&values->feed_norm);
        free(values->hidden);
    }
    free(m->features_normalized);
    free(m->features);
    free(m->d_z);
    free(m->d_x);
    free(m->d_q);
    free(m->d_k);
    free(m->d_v);
    free(m->d_collected);
    free(m->d_hidden);
}

/*
 * Multiply a matrix by a vector and add the result.
 *
 * Purpose: the linear steps of the forward pass, output += W input.
 *
 * Parameters:
 *   W      - units x inputs matrix, one unit per row
 *   units  - length of output
 *   inputs - length of input
 *   input  - the vector
 *   output - changed in place
 */
static void add_product(const double *W, int units, int inputs,
                        const double *input, double *output)
{
    for (int i = 0; i < units; i++) {
        double sum = 0.0;

        for (int j = 0; j < inputs; j++)
            sum += W[i * inputs + j] * input[j];
        output[i] += sum;
    }
}

/*
 * Backpropagate through add_product.
 *
 * Purpose: the linear steps of the backward pass: the gradient of W is the
 * outer product of the output gradient and the input, and the gradient of
 * the input is W^T times the output gradient.
 *
 * Parameters:
 *   W        - units x inputs matrix, one unit per row
 *   units    - length of d_output
 *   inputs   - length of input
 *   input    - the vector of the forward pass
 *   d_output - gradient for the output
 *   dW       - gradient of W, added to
 *   d_input  - gradient for the input, added to; NULL if not needed
 */
static void add_product_gradient(const double *W, int units, int inputs,
                                 const double *input, const double *d_output,
                                 double *dW, double *d_input)
{
    for (int i = 0; i < units; i++) {
        double d = d_output[i];

        if (d == 0.0)
            continue;
        for (int j = 0; j < inputs; j++)
            dW[i * inputs + j] += d * input[j];
        if (d_input)
            for (int j = 0; j < inputs; j++)
                d_input[j] += W[i * inputs + j] * d;
    }
}

/*
 * Layer normalization of one token: rescale it to mean 0 and variance 1.
 *
 * Purpose: keep the size of the numbers steady from layer to layer. A
 * learned gain and bias per number follow.
 *
 * Parameters:
 *   width      - D, numbers in the token
 *   x          - the token
 *   gain, bias - D learned numbers each
 *   normalized - receives the token before gain and bias
 *   output     - receives the result
 *
 * Returns: the standard deviation the token was divided by.
 */
static double normalize_token(int width, const double *x, const double *gain,
                              const double *bias, double *normalized,
                              double *output)
{
    double mean = 0.0, variance = 0.0;

    for (int i = 0; i < width; i++)
        mean += x[i] / width;
    for (int i = 0; i < width; i++)
        variance += (x[i] - mean) * (x[i] - mean) / width;

    double deviation = sqrt(variance + NORM_EPSILON);
    for (int i = 0; i < width; i++) {
        normalized[i] = (x[i] - mean) / deviation;
        output[i] = normalized[i] * gain[i] + bias[i];
    }
    return deviation;
}

/*
 * Backpropagate through normalize_token.
 *
 * Purpose: part of the backward pass. Moving a token along (1, 1, ...) or
 * along itself does not change its normalized form, so those two parts of
 * the gradient are removed.
 *
 * Parameters:
 *   width          - D, numbers in the token
 *   d_output       - gradient for the output
 *   gain           - the gain of the forward pass
 *   normalized     - as written by normalize_token
 *   deviation      - as returned by normalize_token
 *   d_gain, d_bias - gradients of gain and bias, added to
 *   d_x            - gradient for the token, added to
 */
static void normalize_token_gradient(int width, const double *d_output,
                                     const double *gain,
                                     const double *normalized,
                                     double deviation, double *d_gain,
                                     double *d_bias, double *d_x)
{
    double mean = 0.0, along_itself = 0.0;

    for (int i = 0; i < width; i++) {
        double d = d_output[i] * gain[i];

        d_gain[i] += d_output[i] * normalized[i];
        d_bias[i] += d_output[i];
        mean += d / width;
        along_itself += d * normalized[i] / width;
    }
    for (int i = 0; i < width; i++)
        d_x[i] += (d_output[i] * gain[i] - mean
                   - normalized[i] * along_itself) / deviation;
}

/*
 * Normalize all tokens.
 *
 * Purpose: the first operation of both steps of a layer.
 *
 * Parameters:
 *   m          - the network; its tokens z are read
 *   gain, bias - D learned numbers each
 *   norm       - receives the result
 */
static void normalize_tokens(const Network *m, const double *gain,
                             const double *bias, NormValues *norm)
{
    int D = m->size.width;

    for (int t = 0; t < m->tokens; t++)
        norm->deviation[t] = normalize_token(
            D, m->z + t * D, gain, bias, norm->normalized + t * D,
            norm->output + t * D);
}

/*
 * Backpropagate through normalize_tokens and the residual connection.
 *
 * Purpose: the last operation of both steps of a layer going back. m->d_x
 * holds the gradient for the normalized tokens; the gradient for the tokens
 * is added to m->d_z, which already holds what came through the residual
 * connection.
 *
 * Parameters:
 *   m              - the network
 *   gain           - the gain of the forward pass
 *   norm           - from normalize_tokens
 *   d_gain, d_bias - gradients of gain and bias, added to
 */
static void normalize_tokens_gradient(Network *m, const double *gain,
                                      const NormValues *norm, double *d_gain,
                                      double *d_bias)
{
    int D = m->size.width;

    for (int t = 0; t < m->tokens; t++)
        normalize_token_gradient(D, m->d_x + t * D, gain,
                                 norm->normalized + t * D,
                                 norm->deviation[t], d_gain, d_bias,
                                 m->d_z + t * D);
}

/*
 * Turn scores into weights that are positive and sum to 1.
 *
 * Purpose: how much attention a token pays to each other token.
 *
 * Parameters:
 *   values - the scores, replaced by the weights
 *   count  - number of scores
 */
static void softmax(double *values, int count)
{
    double max = values[0], sum = 0.0;

    for (int i = 1; i < count; i++)
        if (values[i] > max)
            max = values[i];
    for (int i = 0; i < count; i++) {
        /* Subtracting the maximum avoids overflow. */
        values[i] = exp(values[i] - max);
        sum += values[i];
    }
    for (int i = 0; i < count; i++)
        values[i] /= sum;
}

/*
 * Run one attention head.
 *
 * Purpose: a token's query is compared with the keys of all tokens; the
 * softmax of these scores says how much of each token's value it receives.
 * A head works on its own part of the numbers of every token.
 *
 * Parameters:
 *   m      - the network
 *   values - the layer, with q, k and v filled and collected zeroed
 *   head   - 0 to heads - 1
 */
static void head_forward(const Network *m, LayerValues *values, int head)
{
    int T = m->tokens, D = m->size.width, part = D / m->size.heads;
    int offset = head * part;

    for (int t = 0; t < T; t++) {
        const double *query = values->q + t * D + offset;
        double *collected = values->collected + t * D + offset;
        double *attention = values->attention + (head * T + t) * T;

        for (int from = 0; from < T; from++) {
            const double *key = values->k + from * D + offset;
            double score = 0.0;

            for (int i = 0; i < part; i++)
                score += query[i] * key[i];
            /* Without the division the scores grow with the size of a head
             * and the softmax would pick a single token. */
            attention[from] = score / sqrt(part);
        }
        softmax(attention, T);

        for (int from = 0; from < T; from++) {
            const double *value = values->v + from * D + offset;

            for (int i = 0; i < part; i++)
                collected[i] += attention[from] * value[i];
        }
    }
}

/*
 * Let every token collect information from all tokens.
 *
 * Purpose: the first step of a layer; adds the result to the tokens z.
 *
 * Parameters:
 *   m - the network
 *   l - layer
 */
static void attention_forward(Network *m, int l)
{
    const LayerWeights *w = &m->p.layers[l];
    LayerValues *values = &m->layers[l];
    int T = m->tokens, D = m->size.width;
    size_t bytes = (size_t)T * D * sizeof(double);

    normalize_tokens(m, w->attention_gain, w->attention_bias,
                     &values->attention_norm);
    memset(values->q, 0, bytes);
    memset(values->k, 0, bytes);
    memset(values->v, 0, bytes);
    memset(values->collected, 0, bytes);

    for (int t = 0; t < T; t++) {
        const double *x = values->attention_norm.output + t * D;

        add_product(w->query, D, D, x, values->q + t * D);
        add_product(w->key, D, D, x, values->k + t * D);
        add_product(w->value, D, D, x, values->v + t * D);
    }
    for (int head = 0; head < m->size.heads; head++)
        head_forward(m, values, head);
    for (int t = 0; t < T; t++)
        add_product(w->mix, D, D, values->collected + t * D, m->z + t * D);
}

/*
 * Backpropagate through one attention head.
 *
 * Purpose: part of attention_backward. m->d_collected holds the gradient
 * for the collected values; the gradients for the queries, keys and values
 * are added to m->d_q, m->d_k and m->d_v.
 *
 * Parameters:
 *   m      - the network
 *   values - the layer
 *   head   - 0 to heads - 1
 */
static void head_backward(Network *m, const LayerValues *values, int head)
{
    int T = m->tokens, D = m->size.width, part = D / m->size.heads;
    int offset = head * part;

    for (int t = 0; t < T; t++) {
        const double *query = values->q + t * D + offset;
        const double *attention = values->attention + (head * T + t) * T;
        const double *d_collected = m->d_collected + t * D + offset;
        double *d_query = m->d_q + t * D + offset;
        double average = 0.0;

        /* Softmax: a score matters by how far its token's gradient lies
         * above the average gradient, which is the gradient along the
         * collected value itself. */
        for (int i = 0; i < part; i++)
            average += d_collected[i] * values->collected[t * D + offset + i];

        for (int from = 0; from < T; from++) {
            const double *key = values->k + from * D + offset;
            const double *value = values->v + from * D + offset;
            double *d_key = m->d_k + from * D + offset;
            double *d_value = m->d_v + from * D + offset;
            double d_attention = 0.0;

            for (int i = 0; i < part; i++)
                d_attention += d_collected[i] * value[i];
            double d_score = attention[from] * (d_attention - average)
                             / sqrt(part);

            for (int i = 0; i < part; i++) {
                d_value[i] += attention[from] * d_collected[i];
                d_query[i] += d_score * key[i];
                d_key[i] += d_score * query[i];
            }
        }
    }
}

/*
 * Backpropagate through attention_forward.
 *
 * Purpose: part of the backward pass. On entry m->d_z holds the gradient
 * for the output of the step, on exit that for its input.
 *
 * Parameters:
 *   m - the network, after predict
 *   l - layer
 */
static void attention_backward(Network *m, int l)
{
    const LayerWeights *w = &m->p.layers[l];
    LayerWeights *g = &m->g.layers[l];
    const LayerValues *values = &m->layers[l];
    int T = m->tokens, D = m->size.width;
    size_t bytes = (size_t)T * D * sizeof(double);

    memset(m->d_collected, 0, bytes);
    memset(m->d_q, 0, bytes);
    memset(m->d_k, 0, bytes);
    memset(m->d_v, 0, bytes);
    memset(m->d_x, 0, bytes);

    for (int t = 0; t < T; t++)
        add_product_gradient(w->mix, D, D, values->collected + t * D,
                             m->d_z + t * D, g->mix, m->d_collected + t * D);
    for (int head = 0; head < m->size.heads; head++)
        head_backward(m, values, head);
    for (int t = 0; t < T; t++) {
        const double *x = values->attention_norm.output + t * D;
        double *d_x = m->d_x + t * D;

        add_product_gradient(w->query, D, D, x, m->d_q + t * D, g->query,
                             d_x);
        add_product_gradient(w->key, D, D, x, m->d_k + t * D, g->key, d_x);
        add_product_gradient(w->value, D, D, x, m->d_v + t * D, g->value,
                             d_x);
    }
    normalize_tokens_gradient(m, w->attention_gain, &values->attention_norm,
                              g->attention_gain, g->attention_bias);
}

/*
 * Transform every token on its own with a small MLP.
 *
 * Purpose: the second step of a layer, which works on what attention
 * collected; adds the result to the tokens z.
 *
 * Parameters:
 *   m - the network
 *   l - layer
 */
static void feed_forward(Network *m, int l)
{
    const LayerWeights *w = &m->p.layers[l];
    LayerValues *values = &m->layers[l];
    int D = m->size.width, F = m->hidden;

    normalize_tokens(m, w->feed_gain, w->feed_bias, &values->feed_norm);
    for (int t = 0; t < m->tokens; t++) {
        double *hidden = values->hidden + t * F, *z = m->z + t * D;

        memcpy(hidden, w->hidden_biases, F * sizeof(double));
        add_product(w->hidden_weights, F, D, values->feed_norm.output + t * D,
                    hidden);
        for (int i = 0; i < F; i++)
            if (hidden[i] < 0.0)
                hidden[i] = 0.0;

        add_product(w->feed_weights, D, F, hidden, z);
        for (int i = 0; i < D; i++)
            z[i] += w->feed_biases[i];
    }
}

/*
 * Backpropagate through feed_forward.
 *
 * Purpose: part of the backward pass. On entry m->d_z holds the gradient
 * for the output of the step, on exit that for its input.
 *
 * Parameters:
 *   m - the network, after predict
 *   l - layer
 */
static void feed_backward(Network *m, int l)
{
    const LayerWeights *w = &m->p.layers[l];
    LayerWeights *g = &m->g.layers[l];
    const LayerValues *values = &m->layers[l];
    int T = m->tokens, D = m->size.width, F = m->hidden;

    memset(m->d_x, 0, (size_t)T * D * sizeof(double));
    for (int t = 0; t < T; t++) {
        const double *hidden = values->hidden + t * F, *d_z = m->d_z + t * D;

        memset(m->d_hidden, 0, F * sizeof(double));
        add_product_gradient(w->feed_weights, D, F, hidden, d_z,
                             g->feed_weights, m->d_hidden);
        for (int i = 0; i < D; i++)
            g->feed_biases[i] += d_z[i];

        for (int i = 0; i < F; i++) {
            if (hidden[i] <= 0.0)
                m->d_hidden[i] = 0.0;
            g->hidden_biases[i] += m->d_hidden[i];
        }
        add_product_gradient(w->hidden_weights, F, D,
                             values->feed_norm.output + t * D, m->d_hidden,
                             g->hidden_weights, m->d_x + t * D);
    }
    normalize_tokens_gradient(m, w->feed_gain, &values->feed_norm,
                              g->feed_gain, g->feed_bias);
}

/*
 * Turn a window into tokens.
 *
 * Purpose: the start of the forward pass: take the window relative to its
 * last value, divide it by its size, and embed every patch.
 *
 * Parameters:
 *   m      - the network; receives scale, patches and z
 *   window - N normalized values
 */
static void embed_window(Network *m, const double *window)
{
    int N = m->size.window, P = m->size.patch, D = m->size.width;
    double last = window[N - 1], sum = 0.0;

    for (int i = 0; i < N; i++)
        sum += (window[i] - last) * (window[i] - last);
    /* A constant window has no size. */
    m->scale = sum > 0.0 ? sqrt(sum / N) : 1.0;
    for (int i = 0; i < N; i++)
        m->patches[i] = (window[i] - last) / m->scale;

    for (int t = 0; t < m->tokens; t++) {
        double *z = m->z + t * D;

        for (int i = 0; i < D; i++)
            z[i] = m->p.input_biases[i] + m->p.positions[t * D + i];
        add_product(m->p.input_weights, D, P, m->patches + t * P, z);
    }
}

/*
 * Predict the block after one window.
 *
 * Purpose: the forward pass of training, predictions and forecasts. The
 * values of every step stay saved for the backward pass.
 *
 * Parameters:
 *   model        - the Network
 *   window       - N normalized values
 *   block_values - receives H predictions
 */
static void predict(void *model, const double *window, double *block_values)
{
    Network *m = model;
    int D = m->size.width, H = m->size.horizon;
    double last = window[m->size.window - 1];

    embed_window(m, window);
    for (int l = 0; l < m->size.layers; l++) {
        attention_forward(m, l);
        feed_forward(m, l);
    }

    /* The newest token has attended to all others; it alone is read. */
    m->features_deviation = normalize_token(
        D, m->z + (m->tokens - 1) * D, m->p.output_gain, m->p.output_bias,
        m->features_normalized, m->features);

    memcpy(block_values, m->p.output_biases, H * sizeof(double));
    add_product(m->p.output_weights, H, D, m->features, block_values);
    for (int h = 0; h < H; h++)
        block_values[h] = last + m->scale * block_values[h];
}

/*
 * Learn from one sample.
 *
 * Purpose: the backward pass, used by the shared training code. The
 * gradient enters at the last token only; attention spreads it to the
 * others.
 *
 * Parameters:
 *   model   - the Network
 *   window  - N normalized values
 *   targets - the H real values that follow them
 *   weight  - factor of this sample's gradient, 1 / batch size
 *
 * Returns: the mean squared error over the block.
 */
static double learn(void *model, const double *window, const double *targets,
                    double weight)
{
    Network *m = model;
    int T = m->tokens, D = m->size.width, P = m->size.patch;
    int H = m->size.horizon;
    double predictions[MAX_HORIZON], d_change[MAX_HORIZON];
    double d_features[MAX_WIDTH] = {0.0};
    double squared_error = 0.0;

    predict(m, window, predictions);
    for (int h = 0; h < H; h++) {
        double error = predictions[h] - targets[h];

        squared_error += error * error;
        d_change[h] = weight * 2.0 * error / H * m->scale;
        m->g.output_biases[h] += d_change[h];
    }
    add_product_gradient(m->p.output_weights, H, D, m->features, d_change,
                         m->g.output_weights, d_features);

    memset(m->d_z, 0, (size_t)T * D * sizeof(double));
    normalize_token_gradient(D, d_features, m->p.output_gain,
                             m->features_normalized, m->features_deviation,
                             m->g.output_gain, m->g.output_bias,
                             m->d_z + (T - 1) * D);
    for (int l = m->size.layers - 1; l >= 0; l--) {
        feed_backward(m, l);
        attention_backward(m, l);
    }

    for (int t = 0; t < T; t++) {
        const double *d_z = m->d_z + t * D;

        for (int i = 0; i < D; i++) {
            m->g.positions[t * D + i] += d_z[i];
            m->g.input_biases[i] += d_z[i];
        }
        add_product_gradient(m->p.input_weights, D, P, m->patches + t * P,
                             d_z, m->g.input_weights, NULL);
    }
    return squared_error / H;
}

/*
 * Describe the network to the shared training code.
 *
 * Purpose: connect the network with block_train and block_gradient_check.
 *
 * Parameters:
 *   m - the network
 *
 * Returns: the learner, without a history writer.
 */
static BlockLearner make_learner(Network *m)
{
    BlockLearner learner = {m, m->size.window, m->size.horizon,
                            m->param_count, m->params, m->grads, predict,
                            learn, NULL};
    return learner;
}

/*
 * Write or read one weight entry of a parameter file.
 *
 * Purpose: let save_params and load_params share the list of entries.
 *
 * Parameters:
 *   file   - file to write, or NULL to read
 *   reader - file to read, used when file is NULL
 *   name   - entry name
 *   layer  - layer number appended to the name, or -1 for none
 *   values - numbers to write or fill
 *   count  - how many
 */
static void weight_entry(FILE *file, ParamsReader *reader, const char *name,
                         int layer, double *values, int count)
{
    char full_name[32];

    if (layer >= 0)
        snprintf(full_name, sizeof(full_name), "%s%d", name, layer);
    else
        snprintf(full_name, sizeof(full_name), "%s", name);

    if (file)
        params_write_matrix(file, full_name, values, 1, count, 0);
    else
        params_read_matrix(reader, full_name, values, 1, count, 0);
}

/*
 * Write or read every weight entry of a parameter file.
 *
 * Purpose: keep the order and names of save_params and load_params in one
 * place, the same as in transformer.py.
 *
 * Parameters:
 *   m      - the network, with its weights allocated
 *   file   - file to write, or NULL to read
 *   reader - file to read, used when file is NULL
 */
static void weight_entries(Network *m, FILE *file, ParamsReader *reader)
{
    int D = m->size.width, F = m->hidden, H = m->size.horizon;
    TransformerWeights *p = &m->p;

    weight_entry(file, reader, "input_weights", -1, p->input_weights,
                 D * m->size.patch);
    weight_entry(file, reader, "input_biases", -1, p->input_biases, D);
    weight_entry(file, reader, "positions", -1, p->positions, m->tokens * D);
    for (int l = 0; l < m->size.layers; l++) {
        LayerWeights *w = &p->layers[l];

        weight_entry(file, reader, "attention_gain", l, w->attention_gain, D);
        weight_entry(file, reader, "attention_bias", l, w->attention_bias, D);
        weight_entry(file, reader, "query", l, w->query, D * D);
        weight_entry(file, reader, "key", l, w->key, D * D);
        weight_entry(file, reader, "value", l, w->value, D * D);
        weight_entry(file, reader, "mix", l, w->mix, D * D);
        weight_entry(file, reader, "feed_gain", l, w->feed_gain, D);
        weight_entry(file, reader, "feed_bias", l, w->feed_bias, D);
        weight_entry(file, reader, "hidden_weights", l, w->hidden_weights,
                     F * D);
        weight_entry(file, reader, "hidden_biases", l, w->hidden_biases, F);
        weight_entry(file, reader, "feed_weights", l, w->feed_weights, D * F);
        weight_entry(file, reader, "feed_biases", l, w->feed_biases, D);
    }
    weight_entry(file, reader, "output_gain", -1, p->output_gain, D);
    weight_entry(file, reader, "output_bias", -1, p->output_bias, D);
    weight_entry(file, reader, "output_weights", -1, p->output_weights,
                 H * D);
    weight_entry(file, reader, "output_biases", -1, p->output_biases, H);
}

/*
 * Save the sizes, normalization and all parameters.
 *
 * Purpose: let a later run use the model with --load.
 *
 * Parameters:
 *   m      - trained network
 *   scaler - normalization of the training data
 *   run    - name of the run
 */
static void save_params(Network *m, const Scaler *scaler, const char *run)
{
    const Sizes *size = &m->size;
    const struct { const char *name; double value; } settings[] = {
        {"window", size->window}, {"horizon", size->horizon},
        {"patch", size->patch}, {"width", size->width},
        {"heads", size->heads}, {"layers", size->layers},
        {"mean", scaler->mean}, {"std", scaler->std}};
    char path[RESULTS_PATH_SIZE];

    results_params_path(path, run);

    FILE *file = results_create(path);
    params_write_text(file, "network", NETWORK_NAME);
    for (size_t i = 0; i < sizeof(settings) / sizeof(settings[0]); i++)
        params_write_matrix(file, settings[i].name, &settings[i].value, 1, 1,
                            0);
    weight_entries(m, file, NULL);
    results_close(file, path);
}

/*
 * Check that the sizes of a network fit together.
 *
 * Purpose: shared by the command line and --load.
 *
 * Parameters:
 *   size - the sizes, each at least 1
 *
 * Returns: a message saying what is wrong, or NULL.
 */
static const char *size_error(const Sizes *size)
{
    if (size->window % size->patch)
        return "the window is not a multiple of the patch";
    if (size->width % size->heads)
        return "the width is not a multiple of the heads";
    return NULL;
}

/*
 * Load a model saved by save_params, in C or Python.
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
    Sizes size;

    params_open(&reader, path);
    params_expect(&reader, "network", NETWORK_NAME);
    size.window = (int)params_read_number(&reader, "window", 1, MAX_WINDOW);
    size.horizon = (int)params_read_number(&reader, "horizon", 1,
                                           MAX_HORIZON);
    size.patch = (int)params_read_number(&reader, "patch", 1, MAX_WINDOW);
    size.width = (int)params_read_number(&reader, "width", 1, MAX_WIDTH);
    size.heads = (int)params_read_number(&reader, "heads", 1, MAX_WIDTH);
    size.layers = (int)params_read_number(&reader, "layers", 1, MAX_LAYERS);
    scaler->mean = params_read_number(&reader, "mean", -1e300, 1e300);
    scaler->std = params_read_number(&reader, "std", 1e-300, 1e300);
    if (size_error(&size)) {
        fprintf(stderr, "%s: %s\n", path, size_error(&size));
        exit(EXIT_FAILURE);
    }

    network_init(m, &size);
    weight_entries(m, NULL, &reader);
    params_close(&reader);
}

/*
 * Predict a range of positions and save the results.
 *
 * Purpose: used for the test part and for --predict data. Each value is the
 * first of the block predicted from the window before it.
 *
 * Parameters:
 *   m      - trained network
 *   series - normalized series
 *   count  - length of the series
 *   first  - first position to predict, at least the window length
 *   stop   - one past the last position, at most count + 1
 *   scaler - restores the original scale
 *   path   - CSV file to write
 */
static void save_predictions(Network *m, const double *series, int count,
                             int first, int stop, const Scaler *scaler,
                             const char *path)
{
    double *predictions = xcalloc(stop - first, sizeof(double));
    double block_values[MAX_HORIZON];

    for (int t = first; t < stop; t++) {
        predict(m, series + t - m->size.window, block_values);
        predictions[t - first] = block_values[0];
    }
    timeseries_save_predictions(path, series, count, first, predictions,
                                stop - first, scaler);
    free(predictions);
}

/*
 * Forecast values after the end of a series and save them.
 *
 * Purpose: the --forecast option.
 *
 * Parameters:
 *   m      - trained network
 *   series - normalized series, at least one window long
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
    timeseries_save_block_forecast(path, predict, m, series, count,
                                   m->size.window, m->size.horizon, steps,
                                   scaler);
}

/*
 * Run a trained network on a new series.
 *
 * Purpose: the --predict option.
 *
 * Parameters:
 *   m              - trained network
 *   scaler         - normalization of the training data
 *   data           - CSV time series
 *   run            - name of the run
 *   forecast_steps - values to forecast after the series, or 0 for none
 */
static void run_prediction(Network *m, const Scaler *scaler, const char *data,
                           const char *run, int forecast_steps)
{
    int count, window = m->size.window;
    double *series = timeseries_load_new(data, window, scaler, &count);
    char path[RESULTS_PATH_SIZE];

    results_predictions_path(path, run, data);
    save_predictions(m, series, count, window, count + 1, scaler, path);
    if (forecast_steps)
        run_forecast(m, series, count, forecast_steps, scaler, run, data);
    free(series);
}

/* Settings of a run, from the command line. */
typedef struct {
    const char *data_file;
    double train_ratio;
    Sizes size;
    int epochs, batch_size;
    double learning_rate;
    unsigned seed;
    int check_only;
    const char *load_path;
    const char *predict_path;
    int forecast_steps;
} Settings;

/*
 * Verify the backward pass of a new network.
 *
 * Purpose: the --grad-check option.
 *
 * Parameters:
 *   m      - untrained network
 *   series - normalized series
 *
 * Returns: EXIT_SUCCESS, or EXIT_FAILURE if a gradient is wrong.
 */
static int check_gradients(Network *m, const double *series)
{
    BlockLearner learner = make_learner(m);

    /* With a zero output layer most gradients would be zero. */
    fill_uniform(m->p.output_weights, m->size.horizon * m->size.width, 1);
    return block_gradient_check(&learner, series) ? EXIT_SUCCESS
                                                  : EXIT_FAILURE;
}

/*
 * Load the data, train the network, report and save the results.
 *
 * Purpose: the training run of the program, or the gradient check.
 *
 * Parameters:
 *   s - settings from the command line
 *
 * Returns: EXIT_SUCCESS, or EXIT_FAILURE if a gradient check failed.
 */
static int train_and_report(const Settings *s)
{
    int count, window = s->size.window, horizon = s->size.horizon;
    double *series = timeseries_load(s->data_file, &count);
    int split = timeseries_block_split(s->data_file, count, s->train_ratio,
                                       window, horizon, 1);

    printf("Data: %s | %d values | %d training, %d test\n",
           s->data_file, count, split, count - split);
    Scaler scaler = scaler_fit(series, split);
    scaler_apply(&scaler, series, count);

    srand(s->seed);
    Network m;
    network_init(&m, &s->size);

    if (s->check_only) {
        int status = check_gradients(&m, series);

        network_free(&m);
        free(series);
        return status;
    }

    printf("%d tokens of %d numbers, %d layers, %d heads, %d parameters\n",
           m.tokens, s->size.width, s->size.layers, s->size.heads,
           m.param_count);
    BlockLearner learner = make_learner(&m);
    History no_history = {0};
    block_train(&learner, series, split, count, s->epochs, s->batch_size,
                s->learning_rate, &no_history);
    timeseries_print_forecast_errors(predict, &m, series, count, split,
                                     window, horizon);

    char run[RESULTS_PATH_SIZE], path[RESULTS_PATH_SIZE];
    results_run_name(run, NETWORK_NAME, s->data_file);
    printf("\n");
    save_params(&m, &scaler, run);
    results_predictions_path(path, run, NULL);
    save_predictions(&m, series, count, split, count, &scaler, path);
    if (s->forecast_steps)
        run_forecast(&m, series, count, s->forecast_steps, &scaler, run,
                     NULL);
    if (s->predict_path)
        run_prediction(&m, &scaler, s->predict_path, run, s->forecast_steps);

    network_free(&m);
    free(series);
    return EXIT_SUCCESS;
}

/*
 * Load a trained network and run it on new data.
 *
 * Purpose: the --load option.
 *
 * Parameters:
 *   s - settings from the command line, with load_path and predict_path
 */
static void load_and_predict(const Settings *s)
{
    Network m;
    Scaler scaler;
    char run[RESULTS_PATH_SIZE];

    load_params(&m, &scaler, s->load_path);
    results_loaded_run_name(run, s->load_path);
    run_prediction(&m, &scaler, s->predict_path, run, s->forecast_steps);
    network_free(&m);
}

/*
 * Print the command-line help and exit.
 *
 * Purpose: explain the options after bad arguments.
 *
 * Parameters:
 *   program - name the program was started with
 */
static void usage(const char *program)
{
    fprintf(stderr,
            "Usage: %s [--data FILE.csv] [--train-ratio X] [--window N]\n"
            "          [--horizon H] [--patch P] [--width D] [--heads N]\n"
            "          [--layers N] [--epochs N] [--batch-size N]\n"
            "          [--learning-rate X] [--seed N] [--grad-check]\n"
            "          [--predict FILE.csv] [--forecast N]\n"
            "       %s --load PARAMS --predict FILE.csv [--forecast N]\n",
            program, program);
    exit(EXIT_FAILURE);
}

/*
 * Store the value of one training option.
 *
 * Purpose: part of parse_options.
 *
 * Parameters:
 *   s     - settings to change
 *   name  - option name
 *   value - its value as typed
 *
 * Returns: 1, or 0 if there is no such option.
 */
static int set_training_option(Settings *s, const char *name,
                               const char *value)
{
    if (strcmp(name, "--data") == 0)
        s->data_file = value;
    else if (strcmp(name, "--train-ratio") == 0)
        s->train_ratio = cli_number(name, value, 0.01, 0.99);
    else if (strcmp(name, "--window") == 0)
        s->size.window = (int)cli_number(name, value, 1, MAX_WINDOW);
    else if (strcmp(name, "--horizon") == 0)
        s->size.horizon = (int)cli_number(name, value, 1, MAX_HORIZON);
    else if (strcmp(name, "--patch") == 0)
        s->size.patch = (int)cli_number(name, value, 1, MAX_WINDOW);
    else if (strcmp(name, "--width") == 0)
        s->size.width = (int)cli_number(name, value, 1, MAX_WIDTH);
    else if (strcmp(name, "--heads") == 0)
        s->size.heads = (int)cli_number(name, value, 1, MAX_WIDTH);
    else if (strcmp(name, "--layers") == 0)
        s->size.layers = (int)cli_number(name, value, 1, MAX_LAYERS);
    else if (strcmp(name, "--epochs") == 0)
        s->epochs = (int)cli_number(name, value, 1, 1000000);
    else if (strcmp(name, "--batch-size") == 0)
        s->batch_size = (int)cli_number(name, value, 1,
                                        TIMESERIES_MAX_VALUES);
    else if (strcmp(name, "--learning-rate") == 0)
        s->learning_rate = cli_number(name, value, 1e-12, 10.0);
    else if (strcmp(name, "--seed") == 0)
        s->seed = (unsigned)cli_number(name, value, 0, 4294967295.0);
    else
        return 0;
    return 1;
}

/*
 * Parse the command line and check that the options fit together.
 *
 * Purpose: the first step of main; exits with a message on bad arguments.
 *
 * Parameters:
 *   s    - settings, holding the defaults; receives the options
 *   argc - number of arguments
 *   argv - the arguments
 */
static void parse_options(Settings *s, int argc, char **argv)
{
    int training_option = 0;

    for (int a = 1; a < argc; a++) {
        const char *name = argv[a];

        if (strcmp(name, "--grad-check") == 0) {
            s->check_only = 1;
            training_option = 1;
            continue;
        }
        if (a + 1 >= argc)
            usage(argv[0]);
        const char *value = argv[++a];

        if (strcmp(name, "--load") == 0)
            s->load_path = value;
        else if (strcmp(name, "--predict") == 0)
            s->predict_path = value;
        else if (strcmp(name, "--forecast") == 0)
            s->forecast_steps = (int)cli_number(name, value, 1,
                                                TIMESERIES_MAX_FORECAST);
        else if (set_training_option(s, name, value))
            training_option = 1;
        else
            usage(argv[0]);
    }

    const char *problem = size_error(&s->size);
    if (s->check_only && (s->predict_path || s->forecast_steps))
        problem = "--grad-check does not train a model to predict";
    if (s->load_path && (training_option || !s->predict_path))
        problem = "use --load together with --predict only";
    if (problem) {
        fprintf(stderr, "%s: %s\n", argv[0], problem);
        exit(EXIT_FAILURE);
    }
}

/*
 * Parse options, then train, check or load the network.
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
    Settings s = {
        .data_file = TIMESERIES_DEFAULT_FILE, .train_ratio = 0.9,
        .size = {DEFAULT_WINDOW, DEFAULT_HORIZON, DEFAULT_PATCH,
                 DEFAULT_WIDTH, DEFAULT_HEADS, DEFAULT_LAYERS},
        .epochs = 30, .batch_size = 32, .learning_rate = 0.001, .seed = 42};

    parse_options(&s, argc, argv);
    if (!s.load_path)
        return train_and_report(&s);
    load_and_predict(&s);
    return EXIT_SUCCESS;
}
