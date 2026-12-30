"""
What the dashboard can train: the networks, their options and the data sets.

The networks are the programs of this repository. This module only describes
them; trainer.py runs them. The web page builds its training form from the
same description, so an option is added in one place, here.

The CNN is missing on purpose: it learns from folders of images, which are
not part of this repository.
"""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from common.timeseries import load_series  # noqa: E402

DATA_FOLDERS = (ROOT / "data", ROOT)
# A truth table of two inputs has four rows; test files have many more.
MAX_LOGIC_ROWS = 4
PREVIEW_VALUES = 500

FORECAST, LOGIC, DIRECTION = "forecast", "logic", "direction"


def option(name, label, default, low, high, integer=True, hint=""):
    """
    Describe one numeric option of a network.

    Purpose: one shape for the form and for checking what it sends.

    Args:
        name: option of the program without the dashes, such as "epochs".
        label: name shown to the user.
        default: value used when the user changes nothing.
        low: smallest accepted value.
        high: largest accepted value.
        integer: whether only whole numbers make sense.
        hint: optional explanation for the form.

    Returns:
        The description, a dict that can be sent as JSON.
    """
    return {"name": name, "label": label, "default": default, "min": low,
            "max": high, "integer": integer, "hint": hint}


def series_options(epochs=None, window=None, max_window=1000):
    """
    List the options shared by the networks that read a time series.

    Purpose: avoid repeating them for every network.

    Args:
        epochs: default number of epochs, or None if there are none.
        window: default window, or None if the program has no such option.
        max_window: largest window the program accepts.

    Returns:
        List of option descriptions.
    """
    options = []
    if epochs:
        options.append(option("epochs", "Epochs", epochs, 1, 10000))
    if window:
        options.append(option("window", "Window", window, 2, max_window,
                              hint="past values per prediction"))
    # The same default for all, so that every network is scored on values
    # it has not seen (see evaluation.py).
    options.append(option("train-ratio", "Training part", 0.9, 0.1, 0.95,
                          integer=False,
                          hint="above 0.9 a run is not ranked"))
    return options


SEED = option("seed", "Seed", 42, 0, 2**31 - 1)
STEPS_AHEAD = option("forecast", "Forecast steps", 100, 1, 5000,
                     hint="values predicted after the end of the data")
BATCH = option("batch-size", "Batch size", 32, 1, 4096)
RATE = option("learning-rate", "Learning rate", 0.001, 0.00001, 1.0,
              integer=False)
HORIZON = option("horizon", "Horizon", 10, 1, 1000,
                 hint="values predicted at once")
HIDDEN = option("hidden-size", "Hidden units", 8, 1, 64)
LENGTH = option("sequence-length", "Window", 20, 1, 500,
                hint="past values per prediction")
ROLLOUT = option("rollout", "Rollout", 1, 1, 100,
                 hint="steps each window predicts; slower above 1")
AHEAD = option("ahead", "Steps ahead", 1, 1, 1000,
               hint="how far away the classified value is")
BLOCK_TRAINING = [HORIZON, BATCH, RATE, SEED, STEPS_AHEAD]
GATED = [*series_options(30), LENGTH, HIDDEN, BATCH, RATE, ROLLOUT,
         STEPS_AHEAD]


def network(label, family, task, folder, program, sources, options,
            run_prefix, **extra):
    """
    Describe one network, trained for one task.

    Purpose: everything trainer.py needs to run it and the page to show it.

    Args:
        label: name shown to the user.
        family: kind of network, which decides its colour in the charts.
        task: FORECAST, LOGIC or DIRECTION.
        folder: folder of the program.
        program: file name of the program without extension.
        sources: files of common/ the C program is compiled with, without
            extension; empty if there is no C version.
        options: option descriptions.
        run_prefix: start of its result files, before the language.
        **extra: "arguments" always passed, "history" False if the program
            cannot record its training, "interval" fixed snapshot interval,
            "choices" options with a list of words.

    Returns:
        The description as a dict.
    """
    return {"label": label, "family": family, "task": task,
            "folder": folder, "program": program, "sources": sources,
            "options": options, "run_prefix": run_prefix,
            "arguments": [], "history": True, "interval": None,
            "choices": [], **extra}


LOGIC_SOURCES = ["logic", "results", "cli", "history"]
SERIES_SOURCES = ["timeseries", "results", "cli", "history"]
CLASSIFIER_SOURCES = ["timeseries", *LOGIC_SOURCES]
BLOCK_SOURCES = ["timeseries", "results", "cli", "optimizer",
                 "block_training", "history"]
ACTIVATION = {"name": "activation", "label": "Activation",
              "default": "tanh", "values": ["tanh", "relu", "sigmoid"]}

NETWORKS = {
    "perceptron": network(
        "Perceptron", "linear", LOGIC, "single_perceptron", "perceptron",
        LOGIC_SOURCES, [], "perceptron", interval=1),
    "xor_2_2_1": network(
        "2-2-1 network", "dense", LOGIC, "dual_perceptron", "xor_2_2_1",
        LOGIC_SOURCES, [{**SEED, "default": 7}], "xor_2_2_1", interval=300),
    "mlp": network(
        "Multilayer perceptron", "dense", LOGIC, "multilayer", "mlp",
        CLASSIFIER_SOURCES, [SEED], "mlp", interval=100,
        choices=[ACTIVATION]),
    "dnn": network(
        "Deep network", "dense", LOGIC, "deep_nn", "dnn",
        CLASSIFIER_SOURCES, [SEED], "dnn", interval=100),
    "mlp_direction": network(
        "Multilayer perceptron (rise or not)", "dense", DIRECTION,
        "multilayer", "mlp", CLASSIFIER_SOURCES,
        [*series_options(30, 10, 64), AHEAD, SEED], "mlp",
        choices=[ACTIVATION]),
    "dnn_direction": network(
        "Deep network (rise, fall or flat)", "dense", DIRECTION, "deep_nn",
        "dnn", CLASSIFIER_SOURCES,
        [*series_options(30, 10, 64), AHEAD, SEED], "dnn"),
    "dnn_value": network(
        "Deep network", "dense", FORECAST, "deep_nn", "dnn",
        CLASSIFIER_SOURCES, [*series_options(30, 10, 64), SEED, STEPS_AHEAD],
        "dnn_value"),
    "linear_ar_optimized": network(
        "Linear autoregression", "linear", FORECAST, "linear_ar_optimized",
        "linear_ar_optimized", [*SERIES_SOURCES[:3], "least_squares"],
        [*series_options(None, 50), STEPS_AHEAD], "linear_ar_optimized",
        history=False),
    "mlp_optimized": network(
        "Forecasting MLP", "dense", FORECAST, "mlp_optimized",
        "mlp_optimized", [*BLOCK_SOURCES, "least_squares"],
        [*series_options(30, 50), *BLOCK_TRAINING,
         {**HIDDEN, "default": 32, "max": 64}], "mlp_optimized"),
    "rnn": network(
        "Vanilla RNN", "recurrent", FORECAST, "rnn", "rnn_numpy",
        SERIES_SOURCES, [*series_options(25), STEPS_AHEAD], "rnn"),
    "simple_rnn": network(
        "Simple RNN", "recurrent", FORECAST, "rnn", "simple_rnn_numpy", [],
        [*series_options(30), STEPS_AHEAD], "simple_rnn"),
    "lstm": network(
        "LSTM", "recurrent", FORECAST, "lstm", "lstm_gru", SERIES_SOURCES,
        GATED, "lstm", arguments=["--model", "lstm"]),
    "gru": network(
        "GRU", "recurrent", FORECAST, "lstm", "lstm_gru", SERIES_SOURCES,
        GATED, "gru", arguments=["--model", "gru"]),
    "tcn_optimized": network(
        "TCN", "convolutional", FORECAST, "tcn_optimized", "tcn_optimized",
        BLOCK_SOURCES,
        [*series_options(30, 64), *BLOCK_TRAINING,
         option("channels", "Channels", 16, 1, 64)], "tcn_optimized"),
    "transformer": network(
        "Transformer", "attention", FORECAST, "transformer", "transformer",
        BLOCK_SOURCES,
        [*series_options(30, 64), *BLOCK_TRAINING,
         option("patch", "Patch", 4, 1, 100,
                hint="values per token; must divide the window"),
         option("width", "Width", 32, 1, 256,
                hint="numbers per token"),
         option("heads", "Heads", 4, 1, 32, hint="must divide the width"),
         option("layers", "Layers", 2, 1, 8)], "transformer",
        history=False),
}


def languages(entry):
    """
    List the languages a network is written in.

    Purpose: the form offers only these.

    Args:
        entry: a description from NETWORKS.

    Returns:
        List of "c" and "py", the faster one first.
    """
    return ["c", "py"] if entry["sources"] else ["py"]


def public_networks():
    """
    Describe the networks for the web page.

    Purpose: leave out how the programs are compiled and run.

    Returns:
        List of dicts.
    """
    shown = ("label", "family", "task", "options", "choices", "history")
    return [{"id": key, "languages": languages(entry),
             **{name: entry[name] for name in shown}}
            for key, entry in NETWORKS.items()]


def check_options(entry, given):
    """
    Check the options of a training request.

    Purpose: only known options with sensible values reach a command line.

    Args:
        entry: a description from NETWORKS.
        given: dict from option name to value, as sent by the page.

    Returns:
        Dict with a value for every option of the network.

    Raises:
        ValueError: naming the option that is wrong.
    """
    if not isinstance(given, dict):
        raise ValueError("options must be an object")
    known = {item["name"] for item in [*entry["options"], *entry["choices"]]}
    unknown = sorted(set(given) - known)
    if unknown:
        raise ValueError(f"unknown option: {unknown[0]}")

    checked = {}
    for item in entry["options"]:
        value = given.get(item["name"], item["default"])
        is_number = (isinstance(value, (int, float))
                     and not isinstance(value, bool))
        if not is_number or not item["min"] <= value <= item["max"]:
            raise ValueError(f"{item['label']} must be a number from "
                             f"{item['min']} to {item['max']}")
        if item["integer"]:
            if value != int(value):
                raise ValueError(f"{item['label']} must be a whole number")
            value = int(value)
        checked[item["name"]] = value
    for item in entry["choices"]:
        value = given.get(item["name"], item["default"])
        if value not in item["values"]:
            raise ValueError(f"{item['label']} must be one of: "
                             f"{', '.join(item['values'])}")
        checked[item["name"]] = value
    return checked


def read_logic_table(path):
    """
    Read a CSV file if it is the truth table of a gate.

    Purpose: tell truth tables from time series, which need other networks.

    Args:
        path: CSV file.

    Returns:
        List of [x1, x2, target], or None if the file is something else.
    """
    with open(path, encoding="utf-8", newline="") as file:
        rows = [row for _, row in zip(range(MAX_LOGIC_ROWS + 2),
                                      csv.reader(file)) if row]
    rows = rows[1:]
    if not 0 < len(rows) <= MAX_LOGIC_ROWS:
        return None
    if any(len(row) != 3 or set(row) - {"0", "1"} for row in rows):
        return None
    return [[int(field) for field in row] for row in rows]


class Datasets:
    """The data files of the repository, read once and kept."""

    def __init__(self, folders=DATA_FOLDERS):
        """
        Remember where to look.

        Purpose: the tests use folders of their own.

        Args:
            folders: folders whose CSV files are data sets.
        """
        self.folders = folders
        self.cache = {}

    def describe(self, path):
        """
        Describe one data file.

        Purpose: read a file again only after it has changed.

        Args:
            path: CSV file.

        Returns:
            Dict with name, kind, count and either rows or a preview, or
            None if the file is neither a truth table nor a time series.
        """
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        if self.cache.get(path, (None, None))[0] != stamp:
            self.cache[path] = (stamp, self.read(path))
        return self.cache[path][1]

    @staticmethod
    def read(path):
        """
        Read and describe one data file.

        Purpose: the part of describe that is worth caching.

        Args:
            path: CSV file.

        Returns:
            As for describe.
        """
        base = {"name": path.stem, "file": path.name}
        try:
            rows = read_logic_table(path)
            if rows:
                return {**base, "kind": "logic", "count": len(rows),
                        "rows": rows}
            values = load_series(path)
        except (OSError, UnicodeError, csv.Error, SystemExit):
            return None
        if len(values) == 0:
            return None
        return {**base, "kind": "series", "count": len(values),
                "preview": values[-PREVIEW_VALUES:].tolist()}

    def paths(self):
        """
        Find the data files.

        Purpose: a data set is known by its file name without extension.
        Files that end in _test hold samples for a trained gate, not
        something to learn, so they are left out.

        Returns:
            Dict from name to path; the first folder wins.
        """
        found = {}
        for folder in self.folders:
            for path in sorted(folder.glob("*.csv")):
                if not path.stem.endswith("_test"):
                    found.setdefault(path.stem, path)
        return found

    def all(self):
        """
        Describe every data set.

        Purpose: the list the page offers.

        Returns:
            List of dicts, see describe.
        """
        described = [self.describe(path) for path in self.paths().values()]
        return [item for item in described if item]
