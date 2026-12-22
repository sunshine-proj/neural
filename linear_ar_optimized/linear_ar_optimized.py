"""
Linear autoregression
=====================

The simplest network that can predict a time series: one linear neuron,
with no hidden layer and no activation, that predicts the next value from
the previous N values (--window, default 50):

    x_t = w_1 x_{t-N} + w_2 x_{t-N+1} + ... + w_N x_{t-1} + b

For data/timeseries.csv it beats the LSTM and GRU by far: that series is a
sum of a few sine waves, and every sine wave obeys the exact recurrence
    x_t = 2 cos(omega) x_{t-1} - x_{t-2},
so a sum of k of them is predicted exactly from its last 2k values. A linear
model can learn that recurrence exactly; a nonlinear network only
approximates it, and in a forecast its small errors grow with every step.

Because the output is linear in the weights, the best weights are found in
one step, without epochs: they minimize the squared error over all training
windows (least squares). NumPy's lstsq solves that problem with a stable
matrix decomposition; linear_ar_optimized.c does the same by hand with Givens
rotations. The simpler normal equations would square the condition number,
which for a smooth series is too much for double precision.

The series is read from a CSV file (default data/timeseries.csv, see
common/timeseries.py), split into a training and a test part (--train-ratio,
default 0.9) and normalized with the training mean and standard deviation.
The program prints the errors next to those of repeating the last value, and
the error of forecasts 1, 10 and 50 steps ahead, each step predicted from the
ones before, started from every test position. It saves the parameters and
test predictions in the results folder (see common/results.py); --predict
runs the model on a new series, --load uses saved parameters instead of
training, and --forecast N continues the series by N values. The parameter
files are the same as those of linear_ar_optimized.c, so each program can
load the other's.

Requirements:
    pip install numpy

Examples:
    python linear_ar_optimized.py
    python linear_ar_optimized.py --window 10 --forecast 200
    python linear_ar_optimized.py --data other.csv --train-ratio 0.8
    python linear_ar_optimized.py --load \\
        ../results/linear_ar_optimized_py_timeseries_params.txt \\
        --predict ../data/timeseries.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import results  # noqa: E402
from common.cli import (  # noqa: E402
    add_forecast_option,
    add_model_options,
    check_load_options,
    positive_int,
)
from common.timeseries import (  # noqa: E402
    DEFAULT_DATA_FILE,
    load_new_series,
    load_series,
    save_forecast,
    save_series_predictions,
    split_index,
)

NETWORK_NAME = "linear_ar_optimized"
DEFAULT_WINDOW = 50
MAX_WINDOW = 1000
DEFAULT_TRAIN_RATIO = 0.9

# Forecast lengths whose test error is reported.
REPORTED_HORIZONS = (1, 10, 50)


class LinearAutoregression:
    """One linear neuron that predicts the next value from a window."""

    def __init__(self, weights, bias):
        """
        Build the model from its parameters.

        Purpose: shared by training and --load.

        Args:
            weights: 1-D array of N weights, the oldest value first.
            bias: the bias.
        """
        self.weights = np.asarray(weights, dtype=float)
        self.bias = float(bias)

    @property
    def window(self):
        """
        Number of past values per prediction.

        Purpose: the input length every caller needs.

        Returns:
            N, the number of weights.
        """
        return len(self.weights)

    def predict(self, windows):
        """
        Predict the value after each window.

        Purpose: the whole network, used for training errors, predictions
        and forecasts.

        Args:
            windows: shape (..., N), normalized values, oldest first.

        Returns:
            The predicted next normalized values, shape (...).
        """
        return windows @ self.weights + self.bias


def windows_of(series, window, first, stop):
    """
    Collect the windows before a range of positions.

    Purpose: inputs for training and for next-value predictions.

    Args:
        series: normalized 1-D series.
        window: values per window.
        first: first position to predict, at least window.
        stop: one past the last position, at most len(series) + 1.

    Returns:
        Array of shape (stop - first, window); row i precedes first + i.
    """
    return np.lib.stride_tricks.sliding_window_view(series, window)[
        first - window:stop - window
    ]


def fit(series, split, window):
    """
    Find the weights and bias with the least squared error.

    Purpose: train the model on every window whose next value lies in the
    training part of the series. Directions in which the inputs are linearly
    dependent get no weight, so a constant series still gives a usable
    model.

    Args:
        series: normalized 1-D series.
        split: index of the first test value, more than 2 * window.
        window: values per window.

    Returns:
        The trained LinearAutoregression.
    """
    inputs = windows_of(series, window, window, split)
    # weights . window + bias * 1 = next value
    equations = np.column_stack([inputs, np.ones(len(inputs))])
    solution = np.linalg.lstsq(equations, series[window:split], rcond=None)[0]
    return LinearAutoregression(solution[:-1], solution[-1])


def next_value_error(model, series, start, stop):
    """
    Mean squared error of next-value predictions over a range of the series.

    Purpose: training and test error of the model.

    Args:
        model: trained LinearAutoregression.
        series: normalized 1-D series.
        start: first predicted index, at least model.window.
        stop: one past the last predicted index.

    Returns:
        The mean squared error, in normalized units.
    """
    predictions = model.predict(windows_of(series, model.window, start, stop))
    return np.mean((predictions - series[start:stop]) ** 2)


def forecast_error(model, series, start, stop, horizon):
    """
    Mean squared error of forecasts a fixed number of steps ahead.

    Purpose: show how far a forecast stays useful. From every start position
    the model forecasts `horizon` values, each from the ones before, as
    --forecast does, and the last one is compared with the real value. All
    start positions are forecast together, one step at a time.

    Args:
        model: trained LinearAutoregression.
        series: normalized 1-D series.
        start: first start position, at least model.window.
        stop: one past the last index a forecast may reach.
        horizon: steps ahead, at least 1 and at most stop - start.

    Returns:
        The mean squared error of the value `horizon` steps ahead.
    """
    origins = stop - start - horizon + 1
    windows = windows_of(series, model.window, start, start + origins)
    for _ in range(horizon):
        next_values = model.predict(windows)
        windows = np.column_stack([windows[:, 1:], next_values])

    actual = series[start + horizon - 1:start + horizon - 1 + origins]
    return np.mean((next_values - actual) ** 2)


def repeat_last_error(series, start, stop, horizon):
    """
    Mean squared error of always repeating the value seen `horizon` steps ago.

    Purpose: the baseline every forecast must beat to be worth anything.

    Args:
        series: normalized 1-D series.
        start: first start position, at least 1.
        stop: one past the last index a forecast may reach.
        horizon: steps ahead, at least 1 and at most stop - start.

    Returns:
        The mean squared error, in normalized units.
    """
    origins = stop - start - horizon + 1
    last_seen = series[start - 1:start - 1 + origins]
    actual = series[start + horizon - 1:start + horizon - 1 + origins]
    return np.mean((last_seen - actual) ** 2)


def report_errors(model, series, split):
    """
    Print training, test and forecast errors next to the baseline.

    Purpose: let the learner judge the model on data it has not seen.

    Args:
        model: trained LinearAutoregression.
        series: normalized 1-D series.
        split: index of the first test value.
    """
    count = len(series)
    print(
        f"MSE (normalized): train "
        f"{next_value_error(model, series, model.window, split):.3e} | "
        f"test {next_value_error(model, series, split, count):.3e} | "
        f"repeat last value on test "
        f"{repeat_last_error(series, split, count, 1):.3e}"
    )

    print("Forecast MSE from every test position (normalized):")
    for horizon in REPORTED_HORIZONS:
        if horizon > count - split:
            break
        print(
            f"  {horizon:3d}-step forecast: model "
            f"{forecast_error(model, series, split, count, horizon):.3e} | "
            f"repeat last value "
            f"{repeat_last_error(series, split, count, horizon):.3e}"
        )


def save_predictions(model, series, first, stop, mean, std, path):
    """
    Predict a range of positions and save the results.

    Purpose: used for the test part and for --predict data. Each value is
    predicted from the window before it.

    Args:
        model: trained LinearAutoregression.
        series: normalized 1-D series.
        first: first position to predict, at least model.window.
        stop: one past the last position, at most len(series) + 1.
        mean: restores the original scale.
        std: restores the original scale.
        path: CSV file to write.
    """
    predictions = model.predict(windows_of(series, model.window, first, stop))
    save_series_predictions(path, series, first, predictions, mean, std)


def run_forecast(model, series, steps, mean, std, path):
    """
    Forecast values after the end of a series and save them.

    Purpose: the --forecast option.

    Args:
        model: trained LinearAutoregression.
        series: normalized series, at least model.window values.
        steps: number of values to forecast.
        mean: restores the original scale.
        std: restores the original scale.
        path: CSV file to write.
    """
    save_forecast(path, model.predict, series, model.window, steps, mean, std)


def save_params(model, mean, std, run):
    """
    Save the window, normalization, weights and bias.

    Purpose: let a later run use the model with --load.

    Args:
        model: trained LinearAutoregression.
        mean: mean of the training data.
        std: standard deviation of the training data.
        run: name of the run.
    """
    results.save_params(run, {
        "network": NETWORK_NAME,
        "window": model.window,
        "mean": mean,
        "std": std,
        "weights": model.weights,
        "bias": model.bias,
    })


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
    window = int(params.number("window", 1, MAX_WINDOW))
    mean = params.number("mean")
    std = params.number("std", 1e-300)
    weights = params.array("weights", (window,))
    model = LinearAutoregression(weights, params.number("bias"))
    return model, mean, std


def run_prediction(model, mean, std, data, run, forecast_steps=None):
    """
    Run a trained model on a new series.

    Purpose: the --predict option.

    Args:
        model: trained LinearAutoregression.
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
        run_forecast(model, series, forecast_steps, mean, std,
                     results.forecast_path(run, data))


def train_and_report(data, train_ratio, window, predict=None,
                     forecast_steps=None):
    """
    Load the data, fit the model, report and save the results.

    Purpose: the training run of the program.

    Args:
        data: CSV time series to learn.
        train_ratio: fraction of the series used for training.
        window: past values per prediction.
        predict: --predict file, or None.
        forecast_steps: values to forecast, or None.
    """
    values = load_series(data)
    split = split_index(len(values), train_ratio)

    # More training equations than unknowns, and at least one test value.
    if split - window < window + 1 or split >= len(values):
        raise SystemExit(
            f"{data}: {len(values)} values is too few for window {window} "
            f"and train ratio {train_ratio}"
        )
    print(f"Data: {data} | {len(values)} values | "
          f"{split} training, {len(values) - split} test")

    mean = values[:split].mean()
    std = values[:split].std() or 1.0
    series = (values - mean) / std

    model = fit(series, split, window)
    print(f"Window {window}: {window + 1} parameters fitted by least squares "
          f"on {split - window} windows")
    report_errors(model, series, split)

    run = results.run_name(NETWORK_NAME, data)
    print()
    save_params(model, mean, std, run)
    save_predictions(model, series, split, len(series), mean, std,
                     results.predictions_path(run))
    if forecast_steps:
        run_forecast(model, series, forecast_steps, mean, std,
                     results.forecast_path(run))
    if predict:
        run_prediction(model, mean, std, predict, run, forecast_steps)


def window_size(text):
    """
    Parse the value of --window.

    Purpose: argparse type that accepts 1 to MAX_WINDOW values.

    Args:
        text: argument as typed by the user.

    Returns:
        The window length.

    Raises:
        argparse.ArgumentTypeError: if the value is out of range.
    """
    window = positive_int(text)
    if window > MAX_WINDOW:
        raise argparse.ArgumentTypeError(f"at most {MAX_WINDOW}: {text}")
    return window


def main():
    """
    Parse options, then train or load the model.

    Purpose: program entry point.
    """
    parser = argparse.ArgumentParser(
        description="Fit a linear autoregression for next-value time-series "
                    "prediction."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_FILE)
    parser.add_argument(
        "--train-ratio", type=float, default=DEFAULT_TRAIN_RATIO,
        help=f"fraction used for training (default: {DEFAULT_TRAIN_RATIO})"
    )
    parser.add_argument(
        "--window", type=window_size, default=DEFAULT_WINDOW, metavar="N",
        help=f"past values per prediction, 1 to {MAX_WINDOW} "
             f"(default: {DEFAULT_WINDOW})"
    )
    add_model_options(parser)
    add_forecast_option(parser)
    args = parser.parse_args()
    check_load_options(parser, args)

    if args.load:
        model, mean, std = load_params(args.load)
        run_prediction(model, mean, std, args.predict,
                       results.loaded_run_name(args.load), args.forecast)
        return

    train_and_report(args.data, args.train_ratio, args.window, args.predict,
                     args.forecast)


if __name__ == "__main__":
    main()
