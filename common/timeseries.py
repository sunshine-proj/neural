"""
Time-series loading and preparation shared by the Python networks.

File format: CSV with one observation per line in time order, the value in
the last column and an optional header line. Blank lines are ignored.
"""

import math
from pathlib import Path

import numpy as np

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
        (inputs, next_changes, train_count): inputs has shape
        (samples, window), next_changes shape (samples,), and the first
        train_count samples are for training.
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
    return inputs, changes[window:], train_count
