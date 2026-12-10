"""
Time-series loading and preparation shared by the Python networks.

File format: CSV with one observation per line in time order, the value in
the last column and an optional header line. Blank lines are ignored.
"""

import math
from pathlib import Path

import numpy as np

from common.results import save_csv

DEFAULT_DATA_FILE = (
    Path(__file__).resolve().parent.parent / "data" / "timeseries.csv"
)


def load_series(path):
    """
    Read a time series from a CSV file.

    Purpose: load the observations every network trains and tests on.

    Args:
        path: file to read; see the module docstring for the format.

    Returns:
        1-D float array of the values in file order.

    Raises:
        SystemExit: with the file name and line if the file is unusable.
    """
    values = []
    try:
        with open(path, encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    value = float(line.rsplit(",", 1)[-1])
                    if not math.isfinite(value):
                        raise ValueError
                except ValueError:
                    if line_number == 1:
                        continue  # header
                    raise SystemExit(f"{path}:{line_number}: not a number")
                values.append(value)
    except (OSError, UnicodeError) as error:
        raise SystemExit(f"{path}: {error}")

    return np.asarray(values, dtype=float)


def split_index(count, train_ratio):
    """
    Find where the test part of a series begins.

    Purpose: split a series chronologically into training and test parts.

    Args:
        count: number of values in the series.
        train_ratio: fraction used for training, between 0 and 1.

    Returns:
        Index of the first test value.
    """
    if not 0.0 < train_ratio < 1.0:
        raise SystemExit("train ratio must be between 0 and 1")

    # The small offset stops 0.9 * 10000 rounding down to 8999.
    return int(count * train_ratio + 1e-9)


def normalize_series(values, train_ratio, window):
    """
    Normalize a series with statistics of its training part.

    Purpose: let next-value predictors learn files with any unit or range
    without leaking test information into the normalization.

    Args:
        values: 1-D array with the raw series.
        train_ratio: fraction of the series used for training.
        window: input length of the network; training must exceed it.

    Returns:
        (series, split, mean, std): normalized values, index of the first
        test value, and the numbers needed to restore the original scale.
    """
    split = split_index(len(values), train_ratio)

    if window < 1 or split <= window + 1 or split >= len(values):
        raise SystemExit(
            f"{len(values)} values is too few for window {window} "
            f"and train ratio {train_ratio}"
        )

    mean = values[:split].mean()
    std = values[:split].std() or 1.0
    return (values - mean) / std, split, mean, std


def load_new_series(path, window, mean, std):
    """
    Load new data for a trained next-value predictor.

    Purpose: prepare the file of the --predict option with the normalization
    learned in training.

    Args:
        path: CSV file to read.
        window: values in one input of the model.
        mean: taken from the trained model.
        std: taken from the trained model.

    Returns:
        The normalized series.
    """
    values = load_series(path)
    if len(values) < window:
        raise SystemExit(
            f"{path}: {len(values)} values is too few for window {window}"
        )
    return (values - mean) / std


def save_series_predictions(path, series, first, predictions, mean, std):
    """
    Save next-value predictions as CSV, in the units of the data.

    Purpose: used for the test part and for --predict data. Each row holds a
    value, the real value that followed it and the predicted one; its index is
    the position of the first of them. Predictions that reach past the end of
    the series are forecasts, with no real value; when there is one, the error
    and the forecast are also printed.

    Args:
        path: CSV file to write.
        series: normalized series.
        first: position of the first predicted value.
        predictions: normalized predictions of positions first, first + 1...
        mean: restores the original scale.
        std: restores the original scale.
    """
    actual = series[first:] * std + mean
    predictions = np.asarray(predictions) * std + mean

    # Each row describes the value just before the predicted one.
    values = series[first - 1:first - 1 + len(predictions)] * std + mean

    rows = []
    for i, predicted in enumerate(predictions):
        known = f"{actual[i]:.8f}" if i < len(actual) else ""
        rows.append([first + i - 1, f"{values[i]:.8f}", known,
                     f"{predicted:.8f}"])
    save_csv(
        path,
        ["index", "value", "real_next_value", "predicted_next_value"],
        rows,
    )

    if len(actual) < len(predictions):
        if len(actual):
            error = np.mean((predictions[:len(actual)] - actual) ** 2)
            print(f"MSE on {len(actual)} values (original scale): "
                  f"{error:.6f}")
        print(f"Next value after the data: {predictions[-1]:.6f}")


def save_forecast(path, predict_next, series, window, steps, mean, std):
    """
    Forecast values after the end of a series and save them as CSV.

    Purpose: the --forecast option. Each forecast value joins the input
    window of the next step, so later values rest on earlier forecasts and
    errors can grow with every step. The file has the columns index,forecast,
    where index continues the positions of the series, and the values are in
    the units of the data. The last forecast is also printed.

    Args:
        path: CSV file to write.
        predict_next: function that takes `window` normalized values and
            returns the normalized value that follows them.
        series: normalized series, at least `window` values.
        window: values in one input of the model.
        steps: number of values to forecast, at least 1.
        mean: restores the original scale.
        std: restores the original scale.
    """
    # The last window of the series, followed by the forecasts.
    values = list(series[-window:])
    for _ in range(steps):
        values.append(float(predict_next(np.asarray(values[-window:]))))

    forecasts = np.asarray(values[window:]) * std + mean
    rows = [[len(series) + i, f"{value:.8f}"]
            for i, value in enumerate(forecasts)]
    save_csv(path, ["index", "forecast"], rows)
    print(f"Forecast of {steps} values after the data, "
          f"the last: {forecasts[-1]:.6f}")


def load_change_windows(path, window, train_ratio):
    """
    Load a series and turn it into classification samples.

    Purpose: feedforward networks have no memory, so they are shown a sliding
    window of recent changes and asked about the next one. Changes are divided
    by their training RMS but not shifted, so their sign keeps its meaning.

    Args:
        path: CSV file to read.
        window: number of past changes in one input.
        train_ratio: fraction of the series used for training.

    Returns:
        (inputs, next_changes, train_count, scale): inputs has shape
        (samples, window), next_changes shape (samples,), the first
        train_count samples are for training, and scale is what the changes
        were divided by.
    """
    values = load_series(path)
    split = split_index(len(values), train_ratio)

    # A sample's target is the change that ends at index s + window + 1.
    sample_count = len(values) - window - 1
    train_count = split - window - 1

    if window < 1 or train_count < 1 or sample_count <= train_count:
        raise SystemExit(
            f"{path}: {len(values)} values is too few for window {window} "
            f"and train ratio {train_ratio}"
        )

    changes = np.diff(values)
    scale = np.sqrt(np.mean(changes[:split - 1] ** 2)) or 1.0
    changes /= scale

    inputs = np.stack([changes[s:s + window] for s in range(sample_count)])
    return inputs, changes[window:], train_count, scale


def load_new_change_windows(path, window, scale):
    """
    Load new data for a trained classifier.

    Purpose: prepare the file of the --predict option exactly like the
    training data, using the scale learned then.

    Args:
        path: CSV file to read.
        window: number of past changes in one input.
        scale: divisor of the changes, taken from the trained model.

    Returns:
        (inputs, next_changes): inputs has one row per window, including the
        last one, whose next change is not known yet, so next_changes is one
        element shorter.
    """
    values = load_series(path)
    if len(values) <= window:
        raise SystemExit(
            f"{path}: {len(values)} values is too few for window {window}"
        )

    changes = np.diff(values) / scale
    inputs = np.stack(
        [changes[s:s + window] for s in range(len(values) - window)]
    )
    return inputs, changes[window:]
