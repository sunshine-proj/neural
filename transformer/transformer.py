"""
Transformer for time-series forecasting
=======================================

Predicts the next H values of a series (--horizon, default 10) at once from
the previous N values (--window, default 64). The window is cut into T = N / P
patches of P values (--patch, default 4). Every patch becomes a token, a
vector of D numbers (--width, default 32), and attention lets each token
collect information from all the others:

    u          = (x - x_N) / s                 (relative and scaled window)
    z_0[t]     = W_in u_patch[t] + b_in + pos[t]      (D numbers per token)
    n          = norm(z_l)
    Q, K, V    = n W_q, n W_k, n W_v           (query, key and value)
    A          = softmax(Q K^T / sqrt(D / h))  (attention weights)
    z'         = z_l + (A V) W_o
    z_{l+1}    = z' + W_2 relu(W_1 norm(z') + b_1) + b_2     (feed-forward)
    prediction = x_N + s (W_out norm(z_L[T]) + b_out)

Attention runs in h heads (--heads, default 4), each on its own D / h of the
numbers, and the two steps repeat in L layers (--layers, default 2). There is
no causal mask: every token lies in the past of the values to predict, so
none of them can leak the answer. Choices that make it a better forecaster:

- A single value says little, so a token is a patch of values. Fewer tokens
  also make attention, whose cost grows with T^2, much cheaper.
- s is the root mean square of the window relative to its last value. With it
  the network sees the shape of a window, not its level or its size, so calm
  and wild periods look alike.
- The output layer starts at zero: training starts from the forecast
  "repeat the last value" and learns how to improve on it.
- All H values come out at once, so a forecast feeds predictions back as
  input only once per H values.

The series is read from a CSV file (default data/timeseries.csv, see
common/timeseries.py), split into a training and a test part (--train-ratio)
and normalized with the training mean and standard deviation. After training
the program prints the error of forecasts 1, 10 and 50 steps ahead next to
that of repeating the last value. --predict, --load and --forecast work as
for the other next-value predictors; the predictions file holds the first
value of each predicted block. The parameter files are the same as those of
transformer.c, so each program can load the other's. There is no --history,
because the viewer has no drawing for attention. Gradients are written out by
hand, as in the C version; --grad-check verifies them.

Requirements:
    pip install numpy

Examples:
    python transformer.py
    python transformer.py --width 64 --layers 3 --forecast 200
    python transformer.py --grad-check
    python transformer.py --load \\
        ../results/transformer_py_timeseries_params.txt \\
        --predict ../data/timeseries.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import block_training, results  # noqa: E402
from common.cli import (  # noqa: E402
    MAX_BLOCK_WINDOW,
    MAX_HORIZON,
    add_block_options,
    check_block_options,
    int_up_to,
)
from common.timeseries import (  # noqa: E402
    DEFAULT_DATA_FILE,
    block_samples,
    load_new_series,
    load_series,
    normalize_block_series,
    print_forecast_errors,
    save_block_forecast,
    save_series_predictions,
    windows_before,
)

NETWORK_NAME = "transformer"
DEFAULT_WINDOW = 64
DEFAULT_PATCH = 4
DEFAULT_WIDTH = 32
DEFAULT_HEADS = 4
DEFAULT_LAYERS = 2
MAX_WIDTH = 256
MAX_LAYERS = 8
# Hidden units of the feed-forward step per number in a token.
FEED_FORWARD_FACTOR = 2
# Keeps layer normalization finite for a token of equal numbers.
NORM_EPSILON = 1e-5


def softmax(scores):
    """
    Turn scores into weights that are positive and sum to 1.

    Purpose: how much attention a token pays to each other token.

    Args:
        scores: array; the softmax runs over its last axis.

    Returns:
        Array of the same shape.
    """
    # Subtracting the maximum avoids overflow and changes nothing else.
    powers = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return powers / powers.sum(axis=-1, keepdims=True)


def norm_forward(x, gain, bias):
    """
    Layer normalization: rescale every token to mean 0 and variance 1.

    Purpose: keep the size of the numbers steady from layer to layer. A
    learned gain and bias per number follow.

    Args:
        x: shape (..., D).
        gain: shape (D,).
        bias: shape (D,).

    Returns:
        (output, cache): output shaped like x, and what norm_backward needs.
    """
    centred = x - x.mean(axis=-1, keepdims=True)
    deviation = np.sqrt(np.mean(centred ** 2, axis=-1, keepdims=True)
                        + NORM_EPSILON)
    normalized = centred / deviation
    return normalized * gain + bias, (normalized, deviation)


def norm_backward(d_output, gain, cache):
    """
    Backpropagate through norm_forward.

    Purpose: part of the backward pass. Moving a token along (1, 1, ...) or
    along itself does not change its normalized form, so those two parts of
    the gradient are removed.

    Args:
        d_output: gradient of the loss for the output, shape (..., D).
        gain: the gain used in the forward pass.
        cache: from norm_forward.

    Returns:
        (d_x, d_gain, d_bias): gradients for the input, gain and bias.
    """
    normalized, deviation = cache
    batch_axes = tuple(range(d_output.ndim - 1))
    d_gain = np.sum(d_output * normalized, axis=batch_axes)
    d_bias = np.sum(d_output, axis=batch_axes)

    d_normalized = d_output * gain
    along_itself = np.mean(d_normalized * normalized, axis=-1, keepdims=True)
    d_x = (d_normalized - d_normalized.mean(axis=-1, keepdims=True)
           - normalized * along_itself) / deviation
    return d_x, d_gain, d_bias


def weight_gradient(d_output, inputs):
    """
    Gradient of a weight matrix applied to every token.

    Purpose: for output = inputs @ W.T, sum the outer products over all
    samples and tokens.

    Args:
        d_output: shape (samples, tokens, units).
        inputs: shape (samples, tokens, values).

    Returns:
        Gradient for W, shape (units, values).
    """
    return (d_output.reshape(-1, d_output.shape[-1]).T
            @ inputs.reshape(-1, inputs.shape[-1]))


class Transformer:
    """Transformer encoder over patches of a window."""

    def __init__(self, window, horizon, patch, width, heads, layers, rng):
        """
        Create a network with random weights and a zero output layer.

        Purpose: the starting point of training, and the shape of the
        parameters for --load.

        Args:
            window: N, past values per prediction, a multiple of patch.
            horizon: H, values predicted at once.
            patch: P, values per token.
            width: D, numbers per token inside the network, a multiple of
                heads.
            heads: h, attention heads.
            layers: L, attention and feed-forward steps.
            rng: NumPy random generator.
        """
        def uniform(fan_in, shape):
            """
            Draw initial weights.

            Purpose: the usual uniform(-1/sqrt(fan_in), 1/sqrt(fan_in))
            range.

            Args:
                fan_in: inputs of each unit.
                shape: shape of the array.

            Returns:
                The random array.
            """
            limit = 1.0 / np.sqrt(fan_in)
            return rng.uniform(-limit, limit, shape)

        self.window = window
        self.horizon = horizon
        self.patch = patch
        self.width = width
        self.heads = heads
        self.layers = layers

        tokens = window // patch
        hidden = FEED_FORWARD_FACTOR * width
        self.params = {
            "input_weights": uniform(patch, (width, patch)),
            "input_biases": uniform(patch, width),
            "positions": uniform(width, (tokens, width)),
        }
        for l in range(layers):
            self.params[f"attention_gain{l}"] = np.ones(width)
            self.params[f"attention_bias{l}"] = np.zeros(width)
            for name in ("query", "key", "value", "mix"):
                self.params[f"{name}{l}"] = uniform(width, (width, width))
            self.params[f"feed_gain{l}"] = np.ones(width)
            self.params[f"feed_bias{l}"] = np.zeros(width)
            self.params[f"hidden_weights{l}"] = uniform(width,
                                                        (hidden, width))
            self.params[f"hidden_biases{l}"] = uniform(width, hidden)
            self.params[f"feed_weights{l}"] = uniform(hidden,
                                                      (width, hidden))
            self.params[f"feed_biases{l}"] = np.zeros(width)
        self.params["output_gain"] = np.ones(width)
        self.params["output_bias"] = np.zeros(width)
        self.params["output_weights"] = np.zeros((horizon, width))
        self.params["output_biases"] = np.zeros(horizon)
        self.trainable = tuple(self.params)

    def split_heads(self, x):
        """
        Give every head its own part of the numbers of each token.

        Purpose: let the heads attend independently.

        Args:
            x: shape (samples, tokens, D).

        Returns:
            Array of shape (samples, heads, tokens, D / heads).
        """
        samples, tokens, _ = x.shape
        return x.reshape(samples, tokens, self.heads, -1).swapaxes(1, 2)

    @staticmethod
    def join_heads(x):
        """
        Put the parts of the heads side by side again.

        Purpose: the reverse of split_heads.

        Args:
            x: shape (samples, heads, tokens, D / heads).

        Returns:
            Array of shape (samples, tokens, D).
        """
        samples, _, tokens, _ = x.shape
        return x.swapaxes(1, 2).reshape(samples, tokens, -1)

    def attention_forward(self, z, l):
        """
        Let every token collect information from all tokens.

        Purpose: the first step of a layer. A token's query is compared with
        the keys of all tokens; the softmax of these scores says how much of
        each token's value it receives.

        Args:
            z: tokens, shape (samples, T, D).
            l: layer.

        Returns:
            (output, cache): z plus what attention adds, and what
            attention_backward needs.
        """
        p = self.params
        x, norm = norm_forward(z, p[f"attention_gain{l}"],
                               p[f"attention_bias{l}"])
        q = self.split_heads(x @ p[f"query{l}"].T)
        k = self.split_heads(x @ p[f"key{l}"].T)
        v = self.split_heads(x @ p[f"value{l}"].T)

        # Without the division the scores grow with the size of a head and
        # the softmax would pick a single token.
        weights = softmax(q @ k.swapaxes(2, 3) / np.sqrt(q.shape[3]))
        collected = self.join_heads(weights @ v)
        output = z + collected @ p[f"mix{l}"].T
        return output, (norm, x, q, k, v, weights, collected)

    def attention_backward(self, d_output, l, cache, grads):
        """
        Backpropagate through attention_forward.

        Purpose: part of the backward pass.

        Args:
            d_output: gradient for the output, shape (samples, T, D).
            l: layer.
            cache: from attention_forward.
            grads: dict that receives the gradients of the layer.

        Returns:
            The gradient for z, shaped like d_output.
        """
        p = self.params
        norm, x, q, k, v, weights, collected = cache

        grads[f"mix{l}"] = weight_gradient(d_output, collected)
        d_collected = self.split_heads(d_output @ p[f"mix{l}"])
        d_v = weights.swapaxes(2, 3) @ d_collected
        d_weights = d_collected @ v.swapaxes(2, 3)

        # Softmax: a score matters by how far its token's gradient lies
        # above the average gradient under the attention weights.
        average = np.sum(weights * d_weights, axis=-1, keepdims=True)
        d_scores = weights * (d_weights - average) / np.sqrt(q.shape[3])
        d_q = d_scores @ k
        d_k = d_scores.swapaxes(2, 3) @ q

        d_x = np.zeros_like(x)
        for name, d_part in (("query", d_q), ("key", d_k), ("value", d_v)):
            d_part = self.join_heads(d_part)
            grads[f"{name}{l}"] = weight_gradient(d_part, x)
            d_x += d_part @ p[f"{name}{l}"]

        d_z, grads[f"attention_gain{l}"], grads[f"attention_bias{l}"] = (
            norm_backward(d_x, p[f"attention_gain{l}"], norm))
        return d_output + d_z

    def feed_forward(self, z, l):
        """
        Transform every token on its own with a small MLP.

        Purpose: the second step of a layer, which works on what attention
        collected.

        Args:
            z: tokens, shape (samples, T, D).
            l: layer.

        Returns:
            (output, cache): z plus what the MLP adds, and what
            feed_backward needs.
        """
        p = self.params
        x, norm = norm_forward(z, p[f"feed_gain{l}"], p[f"feed_bias{l}"])
        hidden = np.maximum(x @ p[f"hidden_weights{l}"].T
                            + p[f"hidden_biases{l}"], 0.0)
        output = z + hidden @ p[f"feed_weights{l}"].T + p[f"feed_biases{l}"]
        return output, (norm, x, hidden)

    def feed_backward(self, d_output, l, cache, grads):
        """
        Backpropagate through feed_forward.

        Purpose: part of the backward pass.

        Args:
            d_output: gradient for the output, shape (samples, T, D).
            l: layer.
            cache: from feed_forward.
            grads: dict that receives the gradients of the layer.

        Returns:
            The gradient for z, shaped like d_output.
        """
        p = self.params
        norm, x, hidden = cache

        grads[f"feed_weights{l}"] = weight_gradient(d_output, hidden)
        grads[f"feed_biases{l}"] = d_output.sum(axis=(0, 1))
        d_hidden = (d_output @ p[f"feed_weights{l}"]) * (hidden > 0.0)
        grads[f"hidden_weights{l}"] = weight_gradient(d_hidden, x)
        grads[f"hidden_biases{l}"] = d_hidden.sum(axis=(0, 1))

        d_z, grads[f"feed_gain{l}"], grads[f"feed_bias{l}"] = norm_backward(
            d_hidden @ p[f"hidden_weights{l}"], p[f"feed_gain{l}"], norm)
        return d_output + d_z

    def forward(self, windows):
        """
        Predict the block after each window, keeping what backward needs.

        Purpose: the forward pass of training and prediction.

        Args:
            windows: shape (samples, N), normalized values.

        Returns:
            (predictions, cache): predictions of shape (samples, H), and the
            values of every step.
        """
        p = self.params
        last = windows[:, -1:]
        shape = windows - last
        scale = np.sqrt(np.mean(shape ** 2, axis=1, keepdims=True))
        scale[scale == 0.0] = 1.0    # a constant window has no size
        patches = (shape / scale).reshape(len(windows), -1, self.patch)

        z = (patches @ p["input_weights"].T + p["input_biases"]
             + p["positions"])
        steps = []
        for l in range(self.layers):
            z, attention = self.attention_forward(z, l)
            z, feed = self.feed_forward(z, l)
            steps.append((attention, feed))

        # The newest token has attended to all others; it alone is read.
        features, norm = norm_forward(z[:, -1], p["output_gain"],
                                      p["output_bias"])
        change = features @ p["output_weights"].T + p["output_biases"]
        return last + scale * change, (scale, patches, steps, features, norm)

    def predict(self, windows):
        """
        Predict the block after each window.

        Purpose: predictions, forecasts and errors. Works through the
        windows in parts, so that a long test series fits in memory.

        Args:
            windows: shape (samples, N), normalized values.

        Returns:
            Predictions, shape (samples, H).
        """
        part = 1024
        return np.concatenate([
            self.forward(windows[first:first + part])[0]
            for first in range(0, len(windows), part)
        ])

    def gradients(self, windows, blocks):
        """
        Mean squared error and its gradient for every parameter.

        Purpose: the backward pass, used by common/block_training.py. The
        gradient enters at the last token only; attention spreads it to the
        others.

        Args:
            windows: shape (samples, N), normalized values.
            blocks: the real values after each window, shape (samples, H).

        Returns:
            (loss, grads): the mean squared error over all values, and a
            dict with the gradient of every parameter.
        """
        p = self.params
        predictions, cache = self.forward(windows)
        scale, patches, steps, features, norm = cache
        error = predictions - blocks
        d_change = scale * 2.0 * error / error.size
        grads = {
            "output_weights": d_change.T @ features,
            "output_biases": d_change.sum(axis=0),
        }

        d_z = np.zeros((*patches.shape[:2], self.width))
        d_z[:, -1], grads["output_gain"], grads["output_bias"] = (
            norm_backward(d_change @ p["output_weights"], p["output_gain"],
                          norm))
        for l in reversed(range(self.layers)):
            attention, feed = steps[l]
            d_z = self.feed_backward(d_z, l, feed, grads)
            d_z = self.attention_backward(d_z, l, attention, grads)

        grads["positions"] = d_z.sum(axis=0)
        grads["input_weights"] = weight_gradient(d_z, patches)
        grads["input_biases"] = d_z.sum(axis=(0, 1))
        return np.mean(error ** 2), grads


def save_params(model, mean, std, run):
    """
    Save the sizes, normalization and all parameters.

    Purpose: let a later run use the model with --load.

    Args:
        model: trained Transformer.
        mean: mean of the training data.
        std: standard deviation of the training data.
        run: name of the run.
    """
    entries = {
        "network": NETWORK_NAME,
        "window": model.window,
        "horizon": model.horizon,
        "patch": model.patch,
        "width": model.width,
        "heads": model.heads,
        "layers": model.layers,
        "mean": mean,
        "std": std,
    }
    entries.update(model.params)
    results.save_params(run, entries)


def size_error(window, patch, width, heads):
    """
    Check that the sizes of a network fit together.

    Purpose: shared by the command line and --load.

    Args:
        window: N, values per window.
        patch: P, values per token.
        width: D, numbers per token.
        heads: h, attention heads.

    Returns:
        A message saying what is wrong, or None.
    """
    if window % patch:
        return f"window {window} is not a multiple of patch {patch}"
    if width % heads:
        return f"width {width} is not a multiple of heads {heads}"
    return None


def load_params(path):
    """
    Load a model saved by save_params, in C or Python.

    Purpose: the --load option.

    Args:
        path: parameter file.

    Returns:
        (model, mean, std).
    """
    params = results.Params(path)
    params.text("network", [NETWORK_NAME])
    window = int(params.number("window", 1, MAX_BLOCK_WINDOW))
    horizon = int(params.number("horizon", 1, MAX_HORIZON))
    patch = int(params.number("patch", 1, MAX_BLOCK_WINDOW))
    width = int(params.number("width", 1, MAX_WIDTH))
    heads = int(params.number("heads", 1, MAX_WIDTH))
    layers = int(params.number("layers", 1, MAX_LAYERS))
    problem = size_error(window, patch, width, heads)
    if problem:
        raise SystemExit(f"{path}: {problem}")

    model = Transformer(window, horizon, patch, width, heads, layers,
                        np.random.default_rng())
    for name, value in model.params.items():
        value[:] = params.array(name, value.shape)
    return model, params.number("mean"), params.number("std", 1e-300)


def save_predictions(model, series, first, stop, mean, std, path):
    """
    Predict a range of positions and save the results.

    Purpose: used for the test part and for --predict data. Each value is
    the first of the block predicted from the window before it.

    Args:
        model: trained Transformer.
        series: normalized 1-D series.
        first: first position to predict, at least model.window.
        stop: one past the last position, at most len(series) + 1.
        mean: restores the original scale.
        std: restores the original scale.
        path: CSV file to write.
    """
    windows = windows_before(series, model.window, first, stop)
    save_series_predictions(path, series, first, model.predict(windows)[:, 0],
                            mean, std)


def run_prediction(model, mean, std, data, run, forecast_steps=None):
    """
    Run a trained model on a new series.

    Purpose: the --predict option.

    Args:
        model: trained Transformer.
        mean: mean of the training data.
        std: standard deviation of the training data.
        data: CSV time series.
        run: name of the run.
        forecast_steps: values to forecast after the series, or None.
    """
    series = load_new_series(data, model.window, mean, std)
    save_predictions(model, series, model.window, len(series) + 1, mean, std,
                     results.predictions_path(run, data))
    if forecast_steps:
        save_block_forecast(results.forecast_path(run, data), model.predict,
                            series, model.window, forecast_steps, mean, std)


def train_and_report(args):
    """
    Load the data, train the network, report and save the results.

    Purpose: the training run of the program, or the gradient check.

    Args:
        args: parsed command-line options.

    Returns:
        False if a gradient check failed, else True.
    """
    data = args.data or DEFAULT_DATA_FILE
    values = load_series(data)
    series, split, mean, std = normalize_block_series(
        data, values, args.train_ratio, args.window, args.horizon)
    train_samples = block_samples(series, args.window, args.horizon,
                                  args.window, split)
    test_samples = block_samples(series, args.window, args.horizon, split,
                                 len(series))
    print(f"Data: {data} | {len(series)} values | "
          f"{split} training, {len(series) - split} test")

    rng = np.random.default_rng(args.seed)
    model = Transformer(args.window, args.horizon, args.patch, args.width,
                        args.heads, args.layers, rng)

    if args.grad_check:
        # With a zero output layer most gradients would be zero.
        model.params["output_weights"][:] = rng.uniform(
            -1.0, 1.0, (args.horizon, args.width))
        return block_training.gradient_check(model, train_samples)

    parameter_count = sum(value.size for value in model.params.values())
    print(f"{args.window // args.patch} tokens of {args.width} numbers, "
          f"{args.layers} layers, {args.heads} heads, "
          f"{parameter_count} parameters")
    block_training.train(model, train_samples, test_samples, args.epochs,
                         args.batch_size, args.learning_rate, rng)
    print_forecast_errors(model.predict, series, args.window, split)

    run = results.run_name(NETWORK_NAME, data)
    print()
    save_params(model, mean, std, run)
    save_predictions(model, series, split, len(series), mean, std,
                     results.predictions_path(run))
    if args.forecast:
        save_block_forecast(results.forecast_path(run), model.predict, series,
                            args.window, args.forecast, mean, std)
    if args.predict:
        run_prediction(model, mean, std, args.predict, run, args.forecast)
    return True


def main():
    """
    Parse options, then train, check or load the network.

    Purpose: program entry point.
    """
    parser = argparse.ArgumentParser(
        description="Train a transformer to forecast a block of time-series "
                    "values."
    )
    add_block_options(parser, DEFAULT_WINDOW, with_history=False)
    parser.add_argument(
        "--patch", type=int_up_to(MAX_BLOCK_WINDOW), default=DEFAULT_PATCH,
        help="values per token; must divide the window "
             f"(default: {DEFAULT_PATCH})")
    parser.add_argument(
        "--width", type=int_up_to(MAX_WIDTH), default=DEFAULT_WIDTH,
        help=f"numbers per token inside the network, 1 to {MAX_WIDTH} "
             f"(default: {DEFAULT_WIDTH})")
    parser.add_argument(
        "--heads", type=int_up_to(MAX_WIDTH), default=DEFAULT_HEADS,
        help="attention heads; must divide the width "
             f"(default: {DEFAULT_HEADS})")
    parser.add_argument(
        "--layers", type=int_up_to(MAX_LAYERS), default=DEFAULT_LAYERS,
        help="attention and feed-forward layers, 1 to "
             f"{MAX_LAYERS} (default: {DEFAULT_LAYERS})")
    args = parser.parse_args()
    check_block_options(parser, args)
    problem = size_error(args.window, args.patch, args.width, args.heads)
    if problem:
        parser.error(problem)

    if args.load:
        model, mean, std = load_params(args.load)
        run_prediction(model, mean, std, args.predict,
                       results.loaded_run_name(args.load), args.forecast)
        return

    if not train_and_report(args):
        sys.exit(1)


if __name__ == "__main__":
    main()
