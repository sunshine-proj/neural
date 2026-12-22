"""
Temporal convolutional network (TCN) for time-series forecasting
================================================================

Predicts the next H values of a series (--horizon, default 10) at once from
the previous N values (--window, default 64) with causal, dilated
convolutions instead of a recurrent state:

    z_0[t]     = w_in u_t + b_in                    (C channels per step)
    a_l[t]     = E_l z_l[t - d_l] + K_l z_l[t] + c_l (kernel of two taps)
    z_{l+1}[t] = z_l[t] + relu(a_l[t])               (residual connection)
    prediction = x_N + W_out z_L[N] + b_out

where u_t = x_t - x_N is the window relative to its last value, d_l = 2^l is
the dilation of level l, and z_l[t - d] counts as 0 before the window starts
(causal padding). Doubling the dilation at every level makes the receptive
field 2^L, so L = ceil(log2 N) levels see the whole window with only L
weight matrices per tap; an RNN would need N steps in sequence. Every
position of a level is computed independently, which is why TCNs train
fast. Choices that make it a better forecaster:

- It sees the window relative to its last value and predicts the change
  from it, so the same weights serve at any level of the series.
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
value of each predicted block. With --history FILE, training is recorded for
the viewer (see common/history.py) as convolutions along time: the input
layer (1 tap), the levels (2 taps, dilation 2^l) and the output layer (1 tap,
read at the last position), with the training loss and the test loss as
validation loss, every --history-every epochs. The parameter files are the
same as those of tcn_optimized.c, so each program can load the other's.
Gradients are written out by hand, as in the C version; --grad-check
verifies them.

Requirements:
    pip install numpy

Examples:
    python tcn_optimized.py
    python tcn_optimized.py --channels 32 --epochs 50 --forecast 200
    python tcn_optimized.py --grad-check
    python tcn_optimized.py --history ../results/tcn_optimized_history.jsonl
    python tcn_optimized.py --load \\
        ../results/tcn_optimized_py_timeseries_params.txt \\
        --predict ../data/timeseries.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import block_training, results  # noqa: E402
from common.history import History  # noqa: E402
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

NETWORK_NAME = "tcn_optimized"
DEFAULT_WINDOW = 64
DEFAULT_CHANNELS = 16
MAX_CHANNELS = 256
# Every epoch is recorded: a run has few epochs.
DEFAULT_HISTORY_EVERY = 1


def level_count(window):
    """
    Number of convolution levels needed to see a whole window.

    Purpose: level l has dilation 2^l, so L levels see 2^L values; the
    smallest L with 2^L >= window is used.

    Args:
        window: N, values per input, at least 1.

    Returns:
        L, at least 1.
    """
    levels = 1
    while 2 ** levels < window:
        levels += 1
    return levels


def shift_right(z, steps):
    """
    Delay every channel by a number of time steps.

    Purpose: give each position the value `steps` earlier, with zeros before
    the window starts (causal padding).

    Args:
        z: shape (samples, N, channels).
        steps: delay, from 1 to N - 1.

    Returns:
        Array of the same shape, out[:, t] = z[:, t - steps].
    """
    shifted = np.zeros_like(z)
    shifted[:, steps:] = z[:, :-steps]
    return shifted


class TemporalConvNet:
    """Dilated causal convolutions with residual connections."""

    def __init__(self, window, horizon, channels, rng):
        """
        Create a network with random convolutions and a zero output.

        Purpose: the starting point of training, and the shape of the
        parameters for --load.

        Args:
            window: N, past values per prediction.
            horizon: H, values predicted at once.
            channels: C, values per time step inside the network.
            rng: NumPy random generator.
        """
        # The usual uniform(-1/sqrt(fan_in), 1/sqrt(fan_in)) range; a
        # convolution unit reads two taps of C channels.
        limit = 1.0 / np.sqrt(2 * channels)
        self.window = window
        self.params = {
            "input_weights": rng.uniform(-1.0, 1.0, channels),
            "input_biases": rng.uniform(-1.0, 1.0, channels),
        }
        for level in range(level_count(window)):
            self.params[f"earlier{level}"] = rng.uniform(
                -limit, limit, (channels, channels))
            self.params[f"current{level}"] = rng.uniform(
                -limit, limit, (channels, channels))
            self.params[f"biases{level}"] = rng.uniform(-limit, limit,
                                                        channels)
        self.params["output_weights"] = np.zeros((horizon, channels))
        self.params["output_biases"] = np.zeros(horizon)
        self.trainable = tuple(self.params)

    @property
    def levels(self):
        """
        Number of convolution levels.

        Purpose: loops over the levels.

        Returns:
            L.
        """
        return level_count(self.window)

    @property
    def horizon(self):
        """
        Number of values predicted at once.

        Purpose: the block length every caller needs.

        Returns:
            H.
        """
        return len(self.params["output_biases"])

    @property
    def channels(self):
        """
        Number of values per time step inside the network.

        Purpose: saving the sizes.

        Returns:
            C.
        """
        return len(self.params["input_weights"])

    def forward(self, windows):
        """
        Predict the block after each window, keeping what backward needs.

        Purpose: the forward pass of training and prediction.

        Args:
            windows: shape (samples, N), normalized values.

        Returns:
            (predictions, cache): predictions of shape (samples, H), and the
            input, the per-level values and the final features.
        """
        p = self.params
        last = windows[:, -1:]
        shape = windows - last
        z = (shape[:, :, None] * p["input_weights"] + p["input_biases"])

        levels = []
        for level in range(self.levels):
            earlier = shift_right(z, 2 ** level)
            a = (earlier @ p[f"earlier{level}"].T
                 + z @ p[f"current{level}"].T + p[f"biases{level}"])
            levels.append((z, earlier, a))
            z = z + np.maximum(a, 0.0)

        features = z[:, -1, :]
        predictions = (last + features @ p["output_weights"].T
                       + p["output_biases"])
        return predictions, (shape, levels, features)

    def predict(self, windows):
        """
        Predict the block after each window.

        Purpose: predictions, forecasts and errors.

        Args:
            windows: shape (samples, N), normalized values.

        Returns:
            Predictions, shape (samples, H).
        """
        return self.forward(windows)[0]

    def gradients(self, windows, blocks):
        """
        Mean squared error and its gradient for every parameter.

        Purpose: the backward pass, used by common/block_training.py. The
        gradient enters at the last position only and spreads back through
        the levels: through the residual connection unchanged, through the
        current tap to the same position, and through the earlier tap to the
        position d_l steps before.

        Args:
            windows: shape (samples, N), normalized values.
            blocks: the real values after each window, shape (samples, H).

        Returns:
            (loss, grads): the mean squared error over all values, and a
            dict with the gradient of every parameter.
        """
        p = self.params
        predictions, (shape, levels, features) = self.forward(windows)
        error = predictions - blocks
        d_output = 2.0 * error / error.size
        grads = {
            "output_weights": d_output.T @ features,
            "output_biases": d_output.sum(axis=0),
        }

        # d_z[:, t] is the gradient of the loss for z_l at position t.
        d_z = np.zeros_like(levels[-1][0])
        d_z[:, -1, :] = d_output @ p["output_weights"]

        for level in reversed(range(self.levels)):
            z, earlier, a = levels[level]
            d_a = d_z * (a > 0.0)
            flat_d_a = d_a.reshape(-1, d_a.shape[2])
            grads[f"earlier{level}"] = (
                flat_d_a.T @ earlier.reshape(-1, earlier.shape[2]))
            grads[f"current{level}"] = flat_d_a.T @ z.reshape(-1, z.shape[2])
            grads[f"biases{level}"] = flat_d_a.sum(axis=0)

            # Residual path, current tap, and the earlier tap, which moves
            # the gradient back by the dilation.
            d_earlier = d_a @ p[f"earlier{level}"]
            d_z = d_z + d_a @ p[f"current{level}"]
            dilation = 2 ** level
            d_z[:, :-dilation] += d_earlier[:, dilation:]

        grads["input_weights"] = np.einsum("stc,st->c", d_z, shape)
        grads["input_biases"] = d_z.sum(axis=(0, 1))
        return np.mean(error ** 2), grads

    def history_convolutions(self):
        """
        The convolution layers for the header of a history file.

        Purpose: describe the network to the viewer as convolutions along
        time: the input layer and the output layer are convolutions of one
        tap (the output one is read at the last position only).

        Returns:
            List of {"channels", "filters", "size"} and, for the levels,
            "dilation".
        """
        C = self.channels
        levels = [{"channels": C, "filters": C, "size": 2,
                   "dilation": 2 ** level} for level in range(self.levels)]
        return ([{"channels": 1, "filters": C, "size": 1}] + levels
                + [{"channels": C, "filters": self.horizon, "size": 1}])

    def history_fields(self):
        """
        The weights of every layer for a history snapshot.

        Purpose: the viewer wants weights[i][j] from value i a filter reads
        to filter j, the values channel by channel and, within a channel,
        the earlier tap first: so row 2c holds E[:, c] and row 2c + 1 holds
        K[:, c].

        Returns:
            Dict with "convolutions", one {"weights", "biases"} per layer.
        """
        p = self.params
        layers = [{"weights": p["input_weights"][None, :],
                   "biases": p["input_biases"]}]
        for level in range(self.levels):
            earlier, current = p[f"earlier{level}"], p[f"current{level}"]
            rows = np.empty((2 * self.channels, self.channels))
            rows[0::2] = earlier.T
            rows[1::2] = current.T
            layers.append({"weights": rows, "biases": p[f"biases{level}"]})
        layers.append({"weights": p["output_weights"].T,
                       "biases": p["output_biases"]})
        return {"convolutions": layers}


def open_history(args, model):
    """
    Open the history file and write its header, if --history was given.

    Purpose: describe the network for the viewer before the first snapshot.

    Args:
        args: parsed command-line options.
        model: the TemporalConvNet to be trained.

    Returns:
        The History, disabled without --history.
    """
    history = History(args.history,
                      args.history_every or DEFAULT_HISTORY_EVERY)
    history.write_header(
        network=NETWORK_NAME, language="py", task="series",
        activation="relu", epochs=args.epochs,
        convolutions=model.history_convolutions(),
    )
    return history


def save_params(model, mean, std, run):
    """
    Save the sizes, normalization and all parameters.

    Purpose: let a later run use the model with --load.

    Args:
        model: trained TemporalConvNet.
        mean: mean of the training data.
        std: standard deviation of the training data.
        run: name of the run.
    """
    entries = {
        "network": NETWORK_NAME,
        "window": model.window,
        "horizon": model.horizon,
        "channels": model.channels,
        "mean": mean,
        "std": std,
    }
    entries.update(model.params)
    results.save_params(run, entries)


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
    model = TemporalConvNet(
        int(params.number("window", 1, MAX_BLOCK_WINDOW)),
        int(params.number("horizon", 1, MAX_HORIZON)),
        int(params.number("channels", 1, MAX_CHANNELS)),
        np.random.default_rng(),
    )
    for name, value in model.params.items():
        value[:] = params.array(name, value.shape)
    return model, params.number("mean"), params.number("std", 1e-300)


def save_predictions(model, series, first, stop, mean, std, path):
    """
    Predict a range of positions and save the results.

    Purpose: used for the test part and for --predict data. Each value is
    the first of the block predicted from the window before it.

    Args:
        model: trained TemporalConvNet.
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
        model: trained TemporalConvNet.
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
    model = TemporalConvNet(args.window, args.horizon, args.channels, rng)

    if args.grad_check:
        # With a zero output layer most gradients would be zero.
        model.params["output_weights"][:] = rng.uniform(
            -1.0, 1.0, (args.horizon, args.channels))
        return block_training.gradient_check(model, train_samples)

    parameter_count = sum(value.size for value in model.params.values())
    print(f"{model.levels} levels of {args.channels} channels, receptive "
          f"field {2 ** model.levels}, {parameter_count} parameters")
    block_training.train(model, train_samples, test_samples, args.epochs,
                         args.batch_size, args.learning_rate, rng,
                         open_history(args, model))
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
        description="Train a temporal convolutional network to forecast a "
                    "block of time-series values."
    )
    add_block_options(parser, DEFAULT_WINDOW)
    parser.add_argument(
        "--channels", type=int_up_to(MAX_CHANNELS), default=DEFAULT_CHANNELS,
        help=f"values per time step inside the network, 1 to {MAX_CHANNELS} "
             f"(default: {DEFAULT_CHANNELS})"
    )
    args = parser.parse_args()
    check_block_options(parser, args)

    if args.load:
        model, mean, std = load_params(args.load)
        run_prediction(model, mean, std, args.predict,
                       results.loaded_run_name(args.load), args.forecast)
        return

    if not train_and_report(args):
        sys.exit(1)


if __name__ == "__main__":
    main()
