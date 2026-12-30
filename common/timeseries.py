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

# Forecast lengths whose test error print_forecast_errors reports.
REPORTED_HORIZONS = (1, 10, 50)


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

    write_forecast(path, values[window:], len(series), mean, std)


def write_forecast(path, forecasts, count, mean, std):
    """
    Write forecast values as CSV and print the last one.

    Purpose: the file format of every --forecast option: the columns
    index,forecast, where index continues the positions of the series, and
    the values in the units of the data.

    Args:
        path: CSV file to write.
        forecasts: normalized forecast values, at least one.
        count: length of the series they continue.
        mean: restores the original scale.
        std: restores the original scale.
    """
    forecasts = np.asarray(forecasts) * std + mean
    rows = [[count + i, f"{value:.8f}"] for i, value in enumerate(forecasts)]
    save_csv(path, ["index", "forecast"], rows)
    print(f"Forecast of {len(forecasts)} values after the data, "
          f"the last: {forecasts[-1]:.6f}")


def windows_before(series, window, first, stop):
    """
    Collect the input windows before a range of positions.

    Purpose: inputs for training and for predictions of the networks that
    see a fixed window.

    Args:
        series: normalized 1-D series.
        window: values per window.
        first: first position to predict, at least window.
        stop: one past the last position, at most len(series) + 1.

    Returns:
        A read-only array of shape (stop - first, window); row i holds the
        values before position first + i.
    """
    return np.lib.stride_tricks.sliding_window_view(series, window)[
        first - window:stop - window
    ]


def block_samples(series, window, block, start, stop):
    """
    Collect training samples for models that predict several values at once.

    Purpose: shared input and target preparation. Sample i is the window
    before position start + i and the `block` values from there on; all of
    them lie before `stop`.

    Args:
        series: normalized 1-D series.
        window: values per input window.
        block: values per target block.
        start: first predicted position, at least window.
        stop: one past the last index a target may have.

    Returns:
        (windows, blocks) of shapes (samples, window) and (samples, block),
        read-only views into the series.
    """
    stop_position = stop - block + 1
    blocks = np.lib.stride_tricks.sliding_window_view(series, block)
    return (windows_before(series, window, start, stop_position),
            blocks[start:stop_position])


def normalize_block_series(path, values, train_ratio, window, block,
                           minimum_train_samples=1):
    """
    Check that a series is long enough for a block predictor, and normalize
    it.

    Purpose: shared preparation of the networks that predict `block` values
    from `window` values, with the statistics of the training part only.

    Args:
        path: data file, named in the error message.
        values: 1-D array with the raw series.
        train_ratio: fraction of the series used for training.
        window: values per input window.
        block: values predicted at once.
        minimum_train_samples: training samples the model needs at least.

    Returns:
        (series, split, mean, std): normalized values, index of the first
        test value, and the numbers needed to restore the original scale.

    Raises:
        SystemExit: if the training or the test part is too short.
    """
    split = split_index(len(values), train_ratio)
    train_samples = split - window - block + 1
    test_samples = len(values) - split - block + 1
    if train_samples < minimum_train_samples or test_samples < 1:
        raise SystemExit(
            f"{path}: {len(values)} values is too few for window {window}, "
            f"horizon {block} and train ratio {train_ratio}"
        )

    mean = values[:split].mean()
    std = values[:split].std() or 1.0
    return (values - mean) / std, split, mean, std


def forecast_blocks(predict_block, windows, steps):
    """
    Continue windows by forecasting whole blocks.

    Purpose: shared by --forecast and the forecast errors of models that
    predict several values at once. Each block is predicted from the values
    before it, so later blocks rest on earlier forecasts.

    Args:
        predict_block: function from windows of shape (count, window) to
            the values that follow them, shape (count, block).
        windows: shape (count, window), normalized values.
        steps: number of values wanted after each window.

    Returns:
        The forecasts, shape (count, steps).
    """
    window = windows.shape[1]
    values = windows
    while values.shape[1] < window + steps:
        values = np.column_stack([values, predict_block(values[:, -window:])])
    return values[:, window:window + steps]


def save_block_forecast(path, predict_block, series, window, steps, mean,
                        std):
    """
    Forecast values after the end of a series, a block at a time, and save
    them as CSV.

    Purpose: the --forecast option of models that predict several values at
    once. A block is fed back as input only after all its values are
    predicted, so errors build up less often than with one value at a time.
    The file and the printed line are as for save_forecast.

    Args:
        path: CSV file to write.
        predict_block: see forecast_blocks.
        series: normalized series, at least `window` values.
        window: values in one input of the model.
        steps: number of values to forecast, at least 1.
        mean: restores the original scale.
        std: restores the original scale.
    """
    forecasts = forecast_blocks(predict_block, series[None, -window:], steps)
    write_forecast(path, forecasts[0], len(series), mean, std)


def forecast_error(predict_block, series, window, start, stop, horizon):
    """
    Mean squared error of forecasts a fixed number of steps ahead.

    Purpose: show how far a forecast stays useful. From every start position
    the model forecasts `horizon` values as --forecast does, and the last one
    is compared with the real value. All start positions are forecast
    together.

    Args:
        predict_block: see forecast_blocks.
        series: normalized 1-D series.
        window: values in one input of the model.
        start: first start position, at least window.
        stop: one past the last index a forecast may reach.
        horizon: steps ahead, at least 1 and at most stop - start.

    Returns:
        The mean squared error of the value `horizon` steps ahead.
    """
    origins = stop - start - horizon + 1
    windows = windows_before(series, window, start, start + origins)
    predicted = forecast_blocks(predict_block, windows, horizon)[:, -1]
    actual = series[start + horizon - 1:start + horizon - 1 + origins]
    return np.mean((predicted - actual) ** 2)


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


def print_forecast_errors(predict_block, series, window, split):
    """
    Print the test error of forecasts 1, 10 and 50 steps ahead next to the
    baseline.

    Purpose: let the learner see how far a model's forecast stays useful on
    data it has not seen. Horizons longer than the test part are skipped.

    Args:
        predict_block: see forecast_blocks.
        series: normalized 1-D series.
        window: values in one input of the model.
        split: index of the first test value, at least window.
    """
    count = len(series)
    print("Forecast MSE from every test position (normalized):")
    for horizon in REPORTED_HORIZONS:
        if horizon > count - split:
            break
        model_error = forecast_error(predict_block, series, window, split,
                                     count, horizon)
        print(f"  {horizon:3d}-step forecast: model {model_error:.3e} | "
              f"repeat last value "
              f"{repeat_last_error(series, split, count, horizon):.3e}")


def load_change_windows(path, window, train_ratio, ahead=1):
    """
    Load a series and turn it into classification samples.

    Purpose: feedforward networks have no memory, so they are shown a sliding
    window of recent changes and asked how the series goes on: by the change
    over the next step, or over several steps. Changes are divided by their
    training RMS but not shifted, so their sign keeps its meaning.

    Args:
        path: CSV file to read.
        window: number of past changes in one input.
        train_ratio: fraction of the series used for training.
        ahead: number of steps the target change spans.

    Returns:
        (inputs, next_changes, train_count, scale): inputs has shape
        (samples, window), next_changes shape (samples,), the first
        train_count samples are for training, and scale is what the changes
        were divided by.
    """
    values = load_series(path)
    split = split_index(len(values), train_ratio)

    # A sample's target change ends at index s + window + ahead.
    sample_count = len(values) - window - ahead
    train_count = split - window - ahead

    if window < 1 or train_count < 1 or sample_count <= train_count:
        raise SystemExit(
            f"{path}: {len(values)} values is too few for window "
            f"{window}, {ahead} steps ahead and train ratio {train_ratio}"
        )

    changes = np.diff(values)
    scale = np.sqrt(np.mean(changes[:split - 1] ** 2)) or 1.0
    changes /= scale

    inputs = np.stack([changes[s:s + window] for s in range(sample_count)])
    next_changes = target_changes(values, window, ahead, scale)
    return inputs, next_changes, train_count, scale


def target_changes(values, window, ahead, scale):
    """
    Work out the change that follows every window.

    Purpose: the targets of the classifiers.

    Args:
        values: the series.
        window: number of past changes in one input.
        ahead: number of steps the change spans.
        scale: divisor of the changes.

    Returns:
        Array with one change per window that has a known one.
    """
    last = values[window:]
    known = max(len(last) - ahead, 0)
    return (last[len(last) - known:] - last[:known]) / scale


def load_new_change_windows(path, window, scale, ahead=1):
    """
    Load new data for a trained classifier.

    Purpose: prepare the file of the --predict option exactly like the
    training data, using the scale learned then.

    Args:
        path: CSV file to read.
        window: number of past changes in one input.
        scale: divisor of the changes, taken from the trained model.
        ahead: number of steps the target change spans.

    Returns:
        (inputs, next_changes): inputs has one row per window, including the
        last ones, whose target change is not known yet, so next_changes is
        shorter by `ahead` elements.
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
    return inputs, target_changes(values, window, ahead, scale)
