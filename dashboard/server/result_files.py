"""
Reading what the networks print and write.

The formats are those of common/results.py, common/history.py and the
training loop of common/block_training.py.
"""

import csv
import json
import math
import re

# Only the transformer needs this line; the others record a history.
EPOCH_LINE = re.compile(r"Epoch\s+(\d+)/(\d+) \| train MSE: (\S+) \| "
                        r"test MSE: (\S+)")


class FileTail:
    """Reads the lines added to a file while a program writes it."""

    def __init__(self, path):
        """
        Remember the file.

        Purpose: the file does not have to exist yet.

        Args:
            path: file to follow.
        """
        self.path = path
        self.position = 0
        self.rest = ""

    def new_lines(self):
        """
        Read the lines finished since the last call.

        Purpose: a line that is only partly written is kept for later.

        Returns:
            List of lines without line ends.
        """
        try:
            with open(self.path, encoding="utf-8", errors="replace",
                      newline="") as file:
                file.seek(self.position)
                text = file.read()
                self.position = file.tell()
        except FileNotFoundError:
            return []
        *lines, self.rest = (self.rest + text).split("\n")
        return lines


def finite(text):
    """
    Read a number, treating NaN and infinity as missing.

    Purpose: a network whose training diverged writes such values, and JSON
    cannot hold them.

    Args:
        text: the number as text.

    Returns:
        The number, or None.
    """
    value = float(text)
    return value if math.isfinite(value) else None


def printed_epoch(line):
    """
    Read the losses from a line of a program's output.

    Purpose: follow a network that records no history.

    Args:
        line: line the program printed.

    Returns:
        (record, epochs) with the epoch, loss and validation_loss and the
        number of epochs of the run, or None for any other line.
    """
    match = EPOCH_LINE.match(line)
    if not match:
        return None
    epoch, epochs, train, test = match.groups()
    return ({"epoch": int(epoch), "loss": finite(train),
             "validation_loss": finite(test)}, int(epochs))


def history_record(line):
    """
    Read one line of a history file.

    Purpose: the first line is the header, the others are snapshots.

    Args:
        line: line of the file.

    Returns:
        The dict.
    """
    return json.loads(line)


def read_rows(path):
    """
    Read a results CSV file.

    Purpose: shared by the readers below.

    Args:
        path: file with a header line.

    Returns:
        List of dicts from column name to text.
    """
    with open(path, encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def read_predictions(path):
    """
    Read next-value predictions.

    Purpose: the last row, which predicts the unknown value after the data,
    is left out; the forecast file starts with the same value.

    Args:
        path: <run>_predictions.csv of a forecasting network.

    Returns:
        List of (position, previous, actual, predicted), where position is
        that of the predicted value.
    """
    return [(int(row["index"]) + 1, float(row["value"]),
             float(row["real_next_value"]),
             finite(row["predicted_next_value"]))
            for row in read_rows(path) if row["real_next_value"]]


def read_forecast(path):
    """
    Read a forecast.

    Purpose: the values after the end of the data.

    Args:
        path: <run>_forecast.csv.

    Returns:
        List of (position, value).
    """
    return [(int(row["index"]), finite(row["forecast"]))
            for row in read_rows(path)]


def read_classes(path, start=0):
    """
    Count the real and predicted classes.

    Purpose: accuracy and the table of confusions of a classifier.

    Args:
        path: <run>_predictions.csv of a classifier with one output.
        start: first index that counts, if the rows have an index.

    Returns:
        Dict from (real, predicted) to the number of rows.
    """
    counts = {}
    for row in read_rows(path):
        if row["real_class"] and int(row.get("index", start)) >= start:
            pair = (row["real_class"], row["predicted_class"])
            counts[pair] = counts.get(pair, 0) + 1
    return counts


def read_calls(path):
    """
    Read which way a network expected each value to move.

    Purpose: compare networks that predict values with those that predict
    classes. A classifier calls the more probable of rise and fall, even if
    its answer was "flat"; "no rise" counts as down.

    Args:
        path: <run>_predictions.csv of a network trained on a series.

    Returns:
        Dict from the position of the predicted value to a number that is
        positive for up, negative for down and 0 for neither.
    """
    calls = {}
    for row in read_rows(path):
        if "predicted_next_value" in row:
            predicted = finite(row["predicted_next_value"])
            calls[int(row["index"]) + 1] = (
                0.0 if predicted is None else predicted - float(row["value"]))
        elif "p_rise" in row:
            calls[int(row["index"])] = (float(row["p_rise"])
                                        - float(row["p_fall"]))
        else:
            calls[int(row["index"])] = (
                1.0 if row["predicted_class"] == "rise" else -1.0)
    return calls


def index_range(path):
    """
    Find which positions a classifier of a series was tested on.

    Purpose: decide whether it can be compared with others.

    Args:
        path: <run>_predictions.csv with the column index.

    Returns:
        (first, last) index; last is that of the last value of the series.
    """
    rows = read_rows(path)
    return int(rows[0]["index"]), int(rows[-1]["index"])


def accuracy(counts):
    """
    Work out the accuracy from class counts.

    Purpose: the main score of a classifier.

    Args:
        counts: result of read_classes.

    Returns:
        (accuracy, samples); accuracy is None without samples.
    """
    samples = sum(counts.values())
    right = sum(count for (real, predicted), count in counts.items()
                if real == predicted)
    return (right / samples if samples else None), samples
