"""
Scoring forecasts so that runs can be ranked.

The programs print their own test errors, but on different parts of the data.
Here every run on a data set is scored on the same positions: the last tenth
of the series. A run that trained on part of that tenth is not scored.

- One step ahead is scored from the predictions file, at every position.
- Up or down: how often the value moved as expected, for networks that
  predict values and for classifiers alike.
- Further ahead, the trained network forecasts from every position, with the
  code of comparison/compare_forecasts.py.

The last part loads the networks' own modules, which may be slow or stop
the program, so the server runs this file as a separate process:
    python evaluation.py PARAMS DATA
It prints the scores as JSON.
"""

import json
import math
import subprocess
import sys
from collections import Counter

import numpy as np

from catalog import ROOT
from common.timeseries import load_series, split_index

SCORED_FROM = 0.9
FORECASTS_AT_ONCE = 2048
TIMEOUT_SECONDS = 600


def scored_start(count):
    """
    Find the first position that counts for the ranking.

    Purpose: the same positions for every run on a data set.

    Args:
        count: number of values in the series.

    Returns:
        The position.
    """
    return split_index(count, SCORED_FROM)


def error_scores(ahead, previous, actual, predicted):
    """
    Score forecasts of one distance.

    Purpose: one row of the table scores.

    Args:
        ahead: how many steps ahead the forecasts are.
        previous: array of the last known values.
        actual: array of the real values.
        predicted: array of the forecasts.

    Returns:
        (ahead, MAE, RMSE, RMSE of repeating the last value, share of right
        directions where both moved, number of forecasts).
    """
    error = predicted - actual
    moves = (predicted - previous) * (actual - previous)
    moves = moves[moves != 0.0]
    return (ahead, float(np.mean(np.abs(error))),
            float(np.sqrt(np.mean(error ** 2))),
            float(np.sqrt(np.mean((actual - previous) ** 2))),
            float(np.mean(moves > 0.0)) if len(moves) else None, len(error))


def one_step_scores(predictions, start):
    """
    Score next-value predictions.

    Purpose: the score every forecasting network has.

    Args:
        predictions: list of (position, previous, actual, predicted).
        start: first position that counts.

    Returns:
        A row for the table scores, or None if a prediction is missing or
        not finite, or the predictions begin after start.
    """
    if not predictions or predictions[0][0] > start:
        return None
    rows = [row for row in predictions if row[0] >= start]
    if not rows or any(row[3] is None for row in rows):
        return None
    _, previous, actual, predicted = np.array(rows, dtype=float).T
    return error_scores(1, previous, actual, predicted)


def move_names(changes):
    """
    Name the direction of every change.

    Purpose: part of count_moves.

    Args:
        changes: array of differences.

    Returns:
        Array of "up", "down" and "none".
    """
    return np.where(changes > 0.0, "up",
                    np.where(changes < 0.0, "down", "none"))


def count_moves(ahead, expected, changes):
    """
    Compare the expected moves with the real ones.

    Purpose: one measure of "up or down" for all networks of a series.
    Positions where the value did not change are left out.

    Args:
        ahead: how many steps the moves span.
        expected: array, positive where the network expects a rise, negative
            for a fall and 0 for neither.
        changes: array of the real changes.

    Returns:
        List of rows for the table moves: (ahead, actual, predicted, count).
    """
    moved = changes != 0.0
    pairs = Counter(zip(move_names(changes[moved]).tolist(),
                        move_names(expected[moved]).tolist()))
    return [(ahead, *pair, count) for pair, count in sorted(pairs.items())]


def count_called_moves(calls, values, ahead):
    """
    Count the moves a network called in its predictions file.

    Purpose: classifiers, and forecasts one step ahead. A move counts if it
    begins at or after the last value before the scored tenth.

    Args:
        calls: dict from position to a number, see result_files.read_calls.
        values: the series.
        ahead: how many steps the moves span.

    Returns:
        Rows as from count_moves; empty if a position is missing.
    """
    positions = range(scored_start(len(values)) + ahead - 1, len(values))
    if not positions or any(at not in calls for at in positions):
        return []
    expected = np.array([calls[at] for at in positions])
    return count_moves(ahead, expected,
                       values[positions.start:]
                       - values[positions.start - ahead:-ahead])


def many_step_scores(params, data):
    """
    Score forecasts several steps ahead.

    Purpose: the main program of this file. Every position of the scored
    tenth is a starting point.

    Args:
        params: parameter file of the trained network.
        data: the series it is scored on.

    Returns:
        Dict with rows for the tables scores and moves, without one step
        ahead.
    """
    sys.path.insert(0, str(ROOT / "comparison"))
    import compare_forecasts as comparison

    values = load_series(data)
    window, predict, mean, std = comparison.load_forecaster(params)
    origins = np.arange(max(scored_start(len(values)), window), len(values))
    windows = np.lib.stride_tricks.sliding_window_view(
        (values - mean) / std, window)
    forecasts = np.concatenate([
        comparison.forecast_blocks(predict, windows[part - window],
                                   comparison.STEPS)
        for part in np.array_split(
            origins, math.ceil(len(origins) / FORECASTS_AT_ONCE))
    ]) * std + mean

    result = {"scores": [], "moves": []}
    for ahead in comparison.HORIZONS:
        known = len(origins) - ahead + 1   # the others end after the data
        if ahead == 1 or known < 1:
            continue
        predicted = forecasts[:known, ahead - 1]
        previous = values[origins[:known] - 1]
        actual = values[origins[:known] + ahead - 1]
        if not np.all(np.isfinite(predicted)):
            continue
        row = error_scores(ahead, previous, actual, predicted)
        # A forecast that grows without bound can overflow when squared.
        if math.isfinite(row[2]):
            result["scores"].append(row)
            result["moves"] += count_moves(ahead, predicted - previous,
                                           actual - previous)
    return result


def score_in_process(params, data):
    """
    Run many_step_scores in a process of its own.

    Purpose: keep a failing or slow network away from the server.

    Args:
        params: parameter file.
        data: the series.

    Returns:
        (scores, moves, message): rows for these tables, and why there are
        none, or "".
    """
    try:
        done = subprocess.run(
            [sys.executable, __file__, str(params), str(data)],
            capture_output=True, text=True, timeout=TIMEOUT_SECONDS,
            check=False)
    except subprocess.TimeoutExpired:
        return [], [], "Scoring several steps ahead took too long"
    if done.returncode != 0:
        reason = (done.stderr.strip().splitlines() or ["unknown error"])[-1]
        reason = reason.removeprefix(f"{params}: ")
        return [], [], f"Scored one step ahead only: {reason}"
    result = json.loads(done.stdout)
    return ([tuple(row) for row in result["scores"]],
            [tuple(row) for row in result["moves"]], "")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: evaluation.py PARAMS DATA")
    print(json.dumps(many_step_scores(sys.argv[1], sys.argv[2])))
