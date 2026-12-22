"""
Multilayer perceptron optimized for time-series forecasting
===========================================================

Predicts the next H values of a series (--horizon, default 10) at once from
the previous N values (--window, default 50). Three choices make it a good
forecaster, where a plain MLP that predicts one value is not:

1. A linear part, fitted by least squares before training:
       linear = L x + c
   Smooth periodic series follow a linear rule (see linear_ar_optimized), so
   this part alone can be nearly perfect; gradient descent would find it only
   approximately. A small ridge penalty (--ridge, default 0.001) keeps the
   weights of L small: an exact fit of a nonlinear series can need weights
   of tens of thousands that cancel each other, and they would amplify the
   MLP's corrections each time a forecast is fed back, until it explodes.

2. An MLP that learns what the linear part misses, from the shape of the
   window relative to its last value, u_i = x_i - x_N (i < N):
       h1 = tanh(W1 u + b1),   h2 = tanh(W2 h1 + b2),   r = W3 h2 + b3
       prediction = linear + r
   W3 and b3 start at zero, so training starts from the linear forecast and
   can only improve on it. The linear part stays fixed during training.

3. All H values come out at once. A forecast feeds predictions back as input
   only once per H values, so errors build up much less often.

The series is read from a CSV file (default data/timeseries.csv, see
common/timeseries.py), split into a training and a test part (--train-ratio)
and normalized with the training mean and standard deviation. After
training the program prints the test error of the linear part alone and of
the whole network, and the error of forecasts 1, 10 and 50 steps ahead next
to that of repeating the last value. --predict, --load and --forecast work
as for the other next-value predictors; the predictions file holds the first
value of each predicted block. With --history FILE, training is recorded for
the viewer (see common/history.py): the weights of the MLP, the training
loss and the test loss as validation loss, every --history-every epochs. The
fixed linear part is not drawn. The parameter files are the same as those of
mlp_optimized.c, so each program can load the other's. Gradients are
written out by hand, as in the C version; --grad-check verifies them.

Requirements:
    pip install numpy

Examples:
    python mlp_optimized.py
    python mlp_optimized.py --horizon 20 --forecast 200
    python mlp_optimized.py --grad-check
    python mlp_optimized.py --history ../results/mlp_optimized_history.jsonl
    python mlp_optimized.py --data other.csv --hidden-size 64 --epochs 100
    python mlp_optimized.py --load \\
        ../results/mlp_optimized_py_timeseries_params.txt \\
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
from common.least_squares import fit_linear  # noqa: E402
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

NETWORK_NAME = "mlp_optimized"
DEFAULT_WINDOW = 50
# The MLP sees the window relative to its last value, so it needs two.
MIN_WINDOW = 2
DEFAULT_HIDDEN_SIZE = 32
MAX_HIDDEN_SIZE = 1024
DEFAULT_RIDGE = 0.001
# Every epoch is recorded: a run has few epochs.
DEFAULT_HISTORY_EVERY = 1


class MlpForecaster:
    """Linear part plus an MLP correction, predicting a block of values."""

    # The linear part is fitted by least squares and then stays fixed.
    trainable = ("weights1", "biases1", "weights2", "biases2",
                 "weights3", "biases3")

    def __init__(self, window, horizon, hidden_size, rng):
        """
        Create a network with random hidden layers and a zero output.

        Purpose: the starting point of training, and the shape of the
        parameters for --load.

        Args:
            window: N, past values per prediction, at least MIN_WINDOW.
            horizon: H, values predicted at once.
            hidden_size: units in each of the two hidden layers.
            rng: NumPy random generator.
        """
        def uniform(fan_in, shape):
            """
            Draw initial weights.

            Purpose: the usual uniform(-1/sqrt(fan_in), 1/sqrt(fan_in))
            range, which keeps tanh away from saturation at the start.

            Args:
                fan_in: inputs of each unit.
                shape: shape of the array.

            Returns:
                The random array.
            """
            limit = 1.0 / np.sqrt(fan_in)
            return rng.uniform(-limit, limit, shape)

        inputs = window - 1
        self.params = {
            "linear_weights": np.zeros((horizon, window)),
            "linear_biases": np.zeros(horizon),
            "weights1": uniform(inputs, (hidden_size, inputs)),
            "biases1": uniform(inputs, hidden_size),
            "weights2": uniform(hidden_size, (hidden_size, hidden_size)),
            "biases2": uniform(hidden_size, hidden_size),
            "weights3": np.zeros((horizon, hidden_size)),
            "biases3": np.zeros(horizon),
        }

    @property
    def window(self):
        """
        Number of past values per prediction.

        Purpose: the input length every caller needs.

        Returns:
            N.
        """
        return self.params["linear_weights"].shape[1]

    @property
    def horizon(self):
        """
        Number of values predicted at once.

        Purpose: the block length every caller needs.

        Returns:
            H.
        """
        return self.params["linear_weights"].shape[0]

    def predict_linear(self, windows):
        """
        Predict with the linear part alone.

        Purpose: half of the forward pass, and the comparison the program
        prints after training.

        Args:
            windows: shape (samples, N), normalized values.

        Returns:
            Predictions, shape (samples, H).
        """
        p = self.params
        return windows @ p["linear_weights"].T + p["linear_biases"]

    def forward(self, windows):
        """
        Predict the block after each window, keeping what backward needs.

        Purpose: the forward pass of training and prediction.

        Args:
            windows: shape (samples, N), normalized values.

        Returns:
            (predictions, cache): predictions of shape (samples, H), and the
            MLP input and hidden activations.
        """
        p = self.params
        shape = windows[:, :-1] - windows[:, -1:]
        h1 = np.tanh(shape @ p["weights1"].T + p["biases1"])
        h2 = np.tanh(h1 @ p["weights2"].T + p["biases2"])
        correction = h2 @ p["weights3"].T + p["biases3"]
        return self.predict_linear(windows) + correction, (shape, h1, h2)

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
        Mean squared error and its gradient for the trainable parameters.

        Purpose: the backward pass, used by common/block_training.py.

        Args:
            windows: shape (samples, N), normalized values.
            blocks: the real values after each window, shape (samples, H).

        Returns:
            (loss, grads): the mean squared error over all values, and a
            dict with the gradient of every trainable parameter.
        """
        p = self.params
        predictions, (shape, h1, h2) = self.forward(windows)
        error = predictions - blocks
        d_output = 2.0 * error / error.size

        # The linear part adds a constant, so the output gradient flows only
        # into the MLP.
        d_layer2 = (d_output @ p["weights3"]) * (1.0 - h2 ** 2)
        d_layer1 = (d_layer2 @ p["weights2"]) * (1.0 - h1 ** 2)
        grads = {
            "weights3": d_output.T @ h2,
            "biases3": d_output.sum(axis=0),
            "weights2": d_layer2.T @ h1,
            "biases2": d_layer2.sum(axis=0),
            "weights1": d_layer1.T @ shape,
            "biases1": d_layer1.sum(axis=0),
        }
        return np.mean(error ** 2), grads

    def history_fields(self):
        """
        The weights of the MLP for a history snapshot.

        Purpose: the viewer draws the MLP as layers of N - 1, M, M and H
        neurons; it wants weights[l][i][j] from neuron i to neuron j, the
        transpose of the stored (unit, input) matrices. The fixed linear part
        has no place in that drawing.

        Returns:
            Dict with the "weights" and "biases" of the three layers.
        """
        p = self.params
        return {
            "weights": [p["weights1"].T, p["weights2"].T, p["weights3"].T],
            "biases": [p["biases1"], p["biases2"], p["biases3"]],
        }


def open_history(args):
    """
    Open the history file and write its header, if --history was given.

    Purpose: describe the network for the viewer before the first snapshot.

    Args:
        args: parsed command-line options.

    Returns:
        The History, disabled without --history.
    """
    history = History(args.history,
                      args.history_every or DEFAULT_HISTORY_EVERY)
    history.write_header(
        network=NETWORK_NAME, language="py", task="series",
        activation="tanh", epochs=args.epochs,
        layers=[args.window - 1, args.hidden_size, args.hidden_size,
                args.horizon],
    )
    return history


def fit_linear_part(model, train_samples, ridge):
    """
    Fit the linear part by least squares.

    Purpose: give the network the best linear forecast before the MLP starts
    learning what it misses.

    Args:
        model: MlpForecaster to update.
        train_samples: (windows, blocks) of the training part.
        ridge: penalty on the squared linear weights, at least 0.
    """
    weights, biases = fit_linear(*train_samples, ridge=ridge)
    model.params["linear_weights"][:] = weights.T
    model.params["linear_biases"][:] = biases


def save_params(model, mean, std, run):
    """
    Save the sizes, normalization and all parameters.

    Purpose: let a later run use the model with --load.

    Args:
        model: trained MlpForecaster.
        mean: mean of the training data.
        std: standard deviation of the training data.
        run: name of the run.
    """
    entries = {
        "network": NETWORK_NAME,
        "window": model.window,
        "horizon": model.horizon,
        "hidden_size": len(model.params["biases1"]),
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
    model = MlpForecaster(
        int(params.number("window", MIN_WINDOW, MAX_BLOCK_WINDOW)),
        int(params.number("horizon", 1, MAX_HORIZON)),
        int(params.number("hidden_size", 1, MAX_HIDDEN_SIZE)),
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
        model: trained MlpForecaster.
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
        model: trained MlpForecaster.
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
    # The least-squares fit needs more training samples than unknowns.
    series, split, mean, std = normalize_block_series(
        data, values, args.train_ratio, args.window, args.horizon,
        args.window + 1)
    train_samples = block_samples(series, args.window, args.horizon,
                                  args.window, split)
    test_samples = block_samples(series, args.window, args.horizon, split,
                                 len(series))
    print(f"Data: {data} | {len(series)} values | "
          f"{split} training, {len(series) - split} test")

    rng = np.random.default_rng(args.seed)
    model = MlpForecaster(args.window, args.horizon, args.hidden_size, rng)
    fit_linear_part(model, train_samples, args.ridge)

    if args.grad_check:
        # With a zero output layer most gradients would be zero.
        model.params["weights3"][:] = rng.uniform(-1, 1, (args.horizon,
                                                          args.hidden_size))
        return block_training.gradient_check(model, train_samples)

    print(f"Linear part fitted by least squares on {len(train_samples[0])} "
          f"windows; training {args.hidden_size}-unit hidden layers")
    block_training.train(model, train_samples, test_samples, args.epochs,
                         args.batch_size, args.learning_rate, rng,
                         open_history(args))

    linear_error = np.mean(
        (model.predict_linear(test_samples[0]) - test_samples[1]) ** 2)
    print(f"Test MSE over all {args.horizon} outputs: linear part alone "
          f"{linear_error:.3e} | whole network "
          f"{block_training.mean_error(model, *test_samples):.3e}")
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
        description="Train an MLP with a linear part to forecast a block of "
                    "time-series values."
    )
    add_block_options(parser, DEFAULT_WINDOW, MIN_WINDOW)
    parser.add_argument(
        "--hidden-size", type=int_up_to(MAX_HIDDEN_SIZE),
        default=DEFAULT_HIDDEN_SIZE,
        help=f"units in each hidden layer, 1 to {MAX_HIDDEN_SIZE} "
             f"(default: {DEFAULT_HIDDEN_SIZE})"
    )
    parser.add_argument(
        "--ridge", type=float, default=DEFAULT_RIDGE,
        help="penalty on the squared weights of the linear part, 0 to 1 "
             f"(default: {DEFAULT_RIDGE})"
    )
    args = parser.parse_args()
    check_block_options(parser, args)
    if not 0.0 <= args.ridge <= 1.0:
        parser.error("--ridge must be between 0 and 1")

    if args.load:
        model, mean, std = load_params(args.load)
        run_prediction(model, mean, std, args.predict,
                       results.loaded_run_name(args.load), args.forecast)
        return

    if not train_and_report(args):
        sys.exit(1)


if __name__ == "__main__":
    main()
