"""
Result and parameter files, shared by the Python networks.

Programs write into the project's results folder, or into the folder named by
the environment variable NEURAL_RESULTS_DIR:
    <run>_params.txt                    learned parameters
    <run>_predictions.csv               results on the training run's data
    <run>_on_<data>_predictions.csv     results on a --predict data set
    <run>_forecast.csv, <run>_on_<data>_forecast.csv
                                        --forecast values after the data
where <run> is <network>_<language>_<training data>.

A parameter file is text with one entry per line, a name followed by its
values:
    network mlp
    weights1 0.12 -0.5 ...
The C programs use the same format (see results.h).
"""

import csv
import os
from pathlib import Path

import numpy as np

RESULTS_DIR = Path(
    os.environ.get("NEURAL_RESULTS_DIR")
    or Path(__file__).resolve().parent.parent / "results"
)


def run_name(network, data):
    """
    Name a training run.

    Purpose: keep results of different networks and data sets apart.

    Args:
        network: name of the network.
        data: training data file, or the name of a built-in data set.

    Returns:
        The run name.
    """
    return f"{network}_py_{Path(data).stem}"


def loaded_run_name(path):
    """
    Recover the run name from a parameter file name.

    Purpose: name the results of a --load run after the model they came from.

    Args:
        path: parameter file that was loaded.

    Returns:
        The run name.
    """
    stem = Path(path).stem
    return stem[:-len("_params")] if stem.endswith("_params") else stem


def data_results_path(run, data, kind):
    """
    Build the path of a results file about some data.

    Purpose: shared by the predictions and forecast files, which are named
    the same way.

    Args:
        run: name of the run.
        data: new data set that was used, or None for the training run.
        kind: last part of the name, such as "predictions".

    Returns:
        Path inside the results folder.
    """
    suffix = f"_on_{Path(data).stem}" if data else ""
    return RESULTS_DIR / f"{run}{suffix}_{kind}.csv"


def predictions_path(run, data=None):
    """
    Build the path of a predictions file.

    Purpose: one naming rule for all networks.

    Args:
        run: name of the run.
        data: new data set that was predicted, or None for the training run.

    Returns:
        Path inside the results folder.
    """
    return data_results_path(run, data, "predictions")


def forecast_path(run, data=None):
    """
    Build the path of a forecast file.

    Purpose: one naming rule for the --forecast option of all networks.

    Args:
        run: name of the run.
        data: new data set that was continued, or None for the training data.

    Returns:
        Path inside the results folder.
    """
    return data_results_path(run, data, "forecast")


def save_csv(path, header, rows):
    """
    Write a table of results.

    Purpose: save predictions where spreadsheets can open them.

    Args:
        path: file to write.
        header: column names.
        rows: iterable of rows, each as long as header.
    """
    try:
        path.parent.mkdir(exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)
    except OSError as error:
        raise SystemExit(f"{path}: {error}")
    print(f"Saved {path}")


def save_params(run, entries):
    """
    Write the learned parameters of a run.

    Purpose: let a later run use the model without training.

    Args:
        run: name of the run.
        entries: mapping from entry name to a word, number or array, in the
            order they are to be written.
    """
    path = RESULTS_DIR / f"{run}_params.txt"
    try:
        path.parent.mkdir(exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            for name, value in entries.items():
                if not isinstance(value, str):
                    numbers = np.asarray(value, dtype=float).ravel()
                    value = " ".join(f"{number:.17g}" for number in numbers)
                file.write(f"{name} {value}\n")
    except OSError as error:
        raise SystemExit(f"{path}: {error}")
    print(f"Saved {path}")


class Params:
    """Entries of a parameter file, checked as they are read."""

    def __init__(self, path):
        """
        Read a parameter file.

        Purpose: start loading a model.

        Args:
            path: parameter file.
        """
        self.path = path
        self.entries = {}
        try:
            with open(path, encoding="utf-8") as file:
                for line in file:
                    words = line.split()
                    if words:
                        self.entries[words[0]] = words[1:]
        except (OSError, UnicodeError) as error:
            raise SystemExit(f"{path}: {error}")

    def text(self, name, allowed):
        """
        Get an entry holding a word.

        Purpose: load settings and refuse parameters of a different network.

        Args:
            name: entry name.
            allowed: accepted words.

        Returns:
            The word.
        """
        words = self.entries.get(name, [])
        if len(words) != 1 or words[0] not in allowed:
            raise SystemExit(
                f"{self.path}: '{name}' must be one of: {', '.join(allowed)}"
            )
        return words[0]

    def array(self, name, shape):
        """
        Get an entry holding numbers.

        Purpose: load weights, checking that they fit the network.

        Args:
            name: entry name.
            shape: shape the array must have.

        Returns:
            Float array of that shape.
        """
        try:
            values = np.array(self.entries[name], dtype=float).reshape(shape)
            if not np.all(np.isfinite(values)):
                raise ValueError
        except (KeyError, ValueError):
            raise SystemExit(
                f"{self.path}: '{name}' must hold "
                f"{int(np.prod(shape))} finite numbers"
            )
        return values

    def number(self, name, minimum=-np.inf, maximum=np.inf, missing=None):
        """
        Get an entry holding one number within limits.

        Purpose: load settings such as the window size safely.

        Args:
            name: entry name.
            minimum: smallest accepted value.
            maximum: largest accepted value.
            missing: number to use if there is no such entry, for settings
                that older files do not have; None if it is required.

        Returns:
            The number.
        """
        if missing is not None and name not in self.entries:
            return missing
        value = float(self.array(name, (1,))[0])
        if not minimum <= value <= maximum:
            raise SystemExit(f"{self.path}: '{name}' is out of range")
        return value
