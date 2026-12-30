"""
Compare the forecasts of trained networks on the test part of a series
======================================================================

Every network prints its own test error, but not in the same units, not at
the same distances and not from the same positions. This program loads the
parameter files of any number of trained networks, lets each one forecast 50
values from every position of the test part, and scores all of them alike, in
the units of the data:

- MAE and RMSE: the average size of the error 1, 5, 10, 20 and 50 steps ahead
- skill: 1 - MSE / MSE of repeating the last value; 0 is as good as that
  baseline, 1 is perfect, below 0 is worse. Its 95% interval comes from
  resampling whole stretches of the test part (a block bootstrap), because
  neighbouring forecasts share most of their errors.
- direction: how often the forecast moves the same way as the real value,
  where both move; 50% is a coin toss

Several files with the same label are runs of one network with different
seeds, and their errors are averaged. Networks that predict one value at a
time forecast further by feeding their predictions back as input.

--exclude FIRST LAST leaves out the forecasts whose input or target touches
these positions, for example a single crash that would decide every average.
The results of all positions are reported as well.

Requirements:
    pip install numpy torch

Example (from this folder, after training the networks on the file):
    python compare_forecasts.py --data ../market_data_02.csv \\
        --exclude 407200 407300 --output ../results/comparison.json \\
        "Transformer=../results/transformer_py_market_data_02_params.txt" \\
        "TCN=../results/tcn_optimized_py_market_data_02_params.txt"
"""

import argparse
import json
import multiprocessing
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
for folder in ("deep_nn", "linear_ar_optimized", "lstm", "mlp_optimized",
               "rnn", "tcn_optimized", "transformer"):
    sys.path.insert(0, str(ROOT / folder))

from common.cli import positive_int  # noqa: E402
from common.results import Params  # noqa: E402
from common.timeseries import (  # noqa: E402
    forecast_blocks,
    load_series,
    split_index,
)

BASELINE = "Repeat last value"
HORIZONS = (1, 5, 10, 20, 50)
STEPS = max(HORIZONS)
# No network looks further back, so every one can start at every position.
LONGEST_WINDOW = 256
FORECASTS_AT_ONCE = 2048
# Values per stretch of the block bootstrap, well above STEPS.
BOOTSTRAP_BLOCK = 500
BOOTSTRAP_ROUNDS = 2000
EXAMPLE_COUNT = 4
EXAMPLE_PAST = 60
NEXT_VALUE_COUNT = 80


def recurrent_predictor(W_in, W_back, W_out, b_hidden, b_out):
    """
    Build a batched predictor from the weights of a vanilla RNN.

    Purpose: the RNN classes read one window at a time, too slow for forty
    thousand positions; this runs the same formulas on many windows.

    Args:
        W_in: input weights, shape (hidden, 1).
        W_back: recurrent weights, shape (hidden, hidden).
        W_out: output weights, shape (1, hidden).
        b_hidden: hidden biases.
        b_out: output bias.

    Returns:
        Function from windows of shape (count, window) to the next values,
        shape (count, 1).
    """
    def predict(windows):
        """
        Predict the value after each window.

        Purpose: the predictor made by recurrent_predictor.

        Args:
            windows: shape (count, window), normalized values.

        Returns:
            The next values, shape (count, 1).
        """
        h = np.zeros((len(windows), len(W_back)))
        for t in range(windows.shape[1]):
            h = np.tanh(windows[:, t:t + 1] @ W_in.T + h @ W_back.T
                        + b_hidden.ravel())
        return h @ W_out.T + b_out.ravel()

    return predict


def load_recurrent(module, window, names, path):
    """
    Load a vanilla RNN.

    Purpose: part of load_forecaster for rnn_numpy and simple_rnn_numpy.

    Args:
        module: the network's module.
        window: values it reads.
        names: attribute names of the weights, in the order
            recurrent_predictor takes them.
        path: parameter file.

    Returns:
        (window, predict, mean, std).
    """
    rnn = module.create_rnn()
    mean, std = module.load_params(rnn, path)
    weights = [getattr(rnn, name) for name in names]
    return window, recurrent_predictor(*weights), mean, std


def load_deep_network(path):
    """
    Load the deep network, which predicts the next change.

    Purpose: part of load_forecaster.

    Args:
        path: parameter file of a run with --forecast.

    Returns:
        (window, predict, mean, std), working on values in the units of the
        data.
    """
    import dnn
    network, task, settings = dnn.load_params(path)
    if task != dnn.VALUES:
        raise SystemExit(f"{path}: a classifier does not forecast values")
    scale = settings["scale"]

    def predict(windows):
        """
        Add the predicted change to the last value of each window.

        Purpose: turn the change into a value, as in dnn.predict_values.

        Args:
            windows: shape (count, window), one value more than the network
                reads changes.

        Returns:
            The next values, shape (count, 1).
        """
        changes = np.diff(windows, axis=1) / scale
        return windows[:, -1:] + network.predict(changes.T).T * scale

    return network.layer_sizes[0] + 1, predict, 0.0, 1.0


def load_gated(path):
    """
    Load an LSTM or GRU trained by lstm_gru.py.

    Purpose: part of load_forecaster.

    Args:
        path: parameter file.

    Returns:
        (window, predict, mean, std).
    """
    import lstm_gru
    import torch
    torch.set_num_threads(1)
    model, window, mean, std = lstm_gru.load_params(path)
    model.eval()

    def predict(windows):
        """
        Predict the value after each window.

        Purpose: call the PyTorch model with NumPy arrays.

        Args:
            windows: shape (count, window), normalized values.

        Returns:
            The next values, shape (count, 1).
        """
        inputs = torch.from_numpy(windows[:, :, None].astype(np.float32))
        with torch.no_grad():
            return model(inputs).numpy().astype(float)

    return window, predict, mean, std


def sigmoid(z):
    """
    Logistic sigmoid.

    Purpose: the gates of load_gated_c.

    Args:
        z: array of weighted sums.

    Returns:
        Array of values between 0 and 1.
    """
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


def load_gated_c(path):
    """
    Load an LSTM or GRU trained by lstm_gru.c.

    Purpose: part of load_forecaster. The C program arranges its weights
    differently from PyTorch; its header comment has the formulas used here.

    Args:
        path: parameter file.

    Returns:
        (window, predict, mean, std).
    """
    params = Params(path)
    is_lstm = params.text("network", ["lstm_c", "gru_c"]) == "lstm_c"
    hidden = int(params.number("hidden_size", 1))
    window = int(params.number("sequence_length", 1))
    gates = 4 if is_lstm else 3
    # Column 0 belongs to the input, the others to the previous state.
    W = params.array("gate_weights", (gates, hidden, 1 + hidden))
    b = params.array("gate_biases", (gates, hidden))
    W_out = params.array("output_weights", (1, hidden))
    b_out = params.number("output_bias")

    def lstm_step(x, h, c):
        """
        Run one LSTM step on many windows.

        Purpose: part of predict.

        Args:
            x: inputs, shape (count, 1).
            h: hidden states, shape (count, hidden).
            c: cell states, same shape.

        Returns:
            The new (h, c).
        """
        v = np.hstack([x, h])
        forget, update, candidate, output = (
            v @ W[gate].T + b[gate] for gate in range(gates))
        c = sigmoid(forget) * c + sigmoid(update) * np.tanh(candidate)
        return sigmoid(output) * np.tanh(c), c

    def gru_step(x, h, c):
        """
        Run one GRU step on many windows.

        Purpose: part of predict, with the interface of lstm_step.

        Args:
            x: inputs, shape (count, 1).
            h: hidden states, shape (count, hidden).
            c: not used by a GRU.

        Returns:
            The new (h, c).
        """
        v = np.hstack([x, h])
        reset, update = (sigmoid(v @ W[gate].T + b[gate]) for gate in (0, 1))
        candidate = np.tanh(x @ W[2][:, :1].T
                            + reset * (h @ W[2][:, 1:].T) + b[2])
        return (1.0 - update) * candidate + update * h, c

    step = lstm_step if is_lstm else gru_step

    def predict(windows):
        """
        Predict the value after each window.

        Purpose: the same result as network_forward in lstm_gru.c.

        Args:
            windows: shape (count, window), normalized values.

        Returns:
            The next values, shape (count, 1).
        """
        h = c = np.zeros((len(windows), hidden))
        for t in range(window):
            h, c = step(windows[:, t:t + 1], h, c)
        return h @ W_out.T + b_out

    return window, predict, params.number("mean"), params.number("std", 0)


def load_linear(path):
    """
    Load a linear autoregression.

    Purpose: part of load_forecaster.

    Args:
        path: parameter file.

    Returns:
        (window, predict, mean, std).
    """
    import linear_ar_optimized
    model, mean, std = linear_ar_optimized.load_params(path)
    return (model.window, lambda windows: model.predict(windows)[:, None],
            mean, std)


def load_forecaster(path):
    """
    Load any of the forecasting networks.

    Purpose: give all networks one interface.

    Args:
        path: parameter file; its first entry names the network.

    Returns:
        (window, predict, mean, std): the values the network reads, a
        function from normalized windows to the values that follow them, and
        the normalization it was trained with.
    """
    words = Params(path).entries.get("network", ["missing"])
    network = words[0]
    if network in ("transformer", "tcn_optimized", "mlp_optimized"):
        model, mean, std = __import__(network).load_params(path)
        return model.window, model.predict, mean, std
    if network == "rnn":
        import rnn_numpy
        return load_recurrent(rnn_numpy, rnn_numpy.WINDOW_SIZE,
                              ("Wxh", "Whh", "Why", "bh", "by"), path)
    if network == "simple_rnn":
        import simple_rnn_numpy
        return load_recurrent(simple_rnn_numpy,
                              simple_rnn_numpy.SEQUENCE_LENGTH,
                              ("W_xh", "W_hh", "W_hy", "b_h", "b_y"), path)
    if network == "dnn":
        return load_deep_network(path)
    if network in ("lstm_torch", "gru_torch"):
        return load_gated(path)
    if network in ("lstm_c", "gru_c"):
        return load_gated_c(path)
    if network == "linear_ar_optimized":
        return load_linear(path)
    raise SystemExit(f"{path}: cannot forecast with network '{network}'")


def forecast_all(job):
    """
    Forecast STEPS values from every test position with one network.

    Purpose: the work of one process.

    Args:
        job: (path, values, split): parameter file, or None for repeating
            the last value; the series; and its first test position.

    Returns:
        Forecasts in the units of the data, shape (positions, STEPS).
    """
    path, values, split = job
    positions = np.arange(split, len(values) - STEPS + 1)
    if path is None:
        return np.repeat(values[positions - 1, None], STEPS, axis=1)

    window, predict, mean, std = load_forecaster(path)
    if window > LONGEST_WINDOW:
        raise SystemExit(f"{path}: window {window} is longer than "
                         f"{LONGEST_WINDOW}")
    all_windows = np.lib.stride_tricks.sliding_window_view(
        (values - mean) / std, window)
    parts = [
        forecast_blocks(predict, all_windows[part - window], STEPS)
        for part in np.split(positions, range(FORECASTS_AT_ONCE,
                                              len(positions),
                                              FORECASTS_AT_ONCE))
    ]
    return np.concatenate(parts) * std + mean


def skill_interval(squared, baseline_squared):
    """
    95% interval of the skill from a block bootstrap.

    Purpose: tell a real advantage over the baseline from luck.

    Args:
        squared: squared error of the network at every position.
        baseline_squared: the same for the baseline.

    Returns:
        [low, high].
    """
    starts = np.arange(0, len(squared), BOOTSTRAP_BLOCK)
    sums = np.add.reduceat(squared, starts)
    baseline_sums = np.add.reduceat(baseline_squared, starts)
    picks = np.random.default_rng(0).integers(
        len(starts), size=(BOOTSTRAP_ROUNDS, len(starts)))
    skills = 1.0 - (sums[picks].sum(axis=1)
                    / baseline_sums[picks].sum(axis=1))
    return [float(edge) for edge in np.percentile(skills, [2.5, 97.5])]


def score(runs, baseline, targets, last_values, horizon):
    """
    Score the forecasts of one network at one distance.

    Purpose: one cell of the comparison.

    Args:
        runs: forecasts of every seed, each of shape (positions, STEPS).
        baseline: forecasts of the baseline, same shape.
        targets: the real values, same shape.
        last_values: the value before every position.
        horizon: steps ahead, 1 to STEPS.

    Returns:
        Dict with the mean of every measure over the seeds, the interval of
        the skill, and the skill of every seed.
    """
    column = horizon - 1
    actual = targets[:, column]
    baseline_squared = (baseline[:, column] - actual) ** 2
    errors = [run[:, column] - actual for run in runs]
    squared = np.mean([error ** 2 for error in errors], axis=0)

    directions = []
    for run in runs:
        moves = (run[:, column] - last_values) * (actual - last_values)
        if np.any(moves != 0.0):
            directions.append(np.mean(moves[moves != 0.0] > 0.0))
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(squared.mean())),
        "skill": float(1.0 - squared.mean() / baseline_squared.mean()),
        "skill_interval": skill_interval(squared, baseline_squared),
        "skill_by_seed": [
            float(1.0 - np.mean(error ** 2) / baseline_squared.mean())
            for error in errors],
        "direction": float(np.mean(directions)) if directions else None,
    }


def score_all(forecasts, targets, last_values, chosen):
    """
    Score every network at every distance.

    Purpose: one table of the comparison.

    Args:
        forecasts: dict from label to the forecasts of its runs.
        targets: the real values, shape (positions, STEPS).
        last_values: the value before every position.
        chosen: which positions count, one boolean each.

    Returns:
        Dict from label to a dict from horizon to its scores.
    """
    baseline = forecasts[BASELINE][0][chosen]
    return {
        label: {
            horizon: score([run[chosen] for run in runs], baseline,
                           targets[chosen], last_values[chosen], horizon)
            for horizon in HORIZONS}
        for label, runs in forecasts.items()
    }


def pick_examples(forecasts, values, split, chosen):
    """
    Collect a few forecasts to draw.

    Purpose: show what the scores mean. The positions are spread evenly over
    the test part instead of picked by hand, and the first seed is shown.

    Args:
        forecasts: dict from label to the forecasts of its runs.
        values: the series.
        split: first test position.
        chosen: which positions count, one boolean each.

    Returns:
        (paths, next_values): a list of forecasts over STEPS values with the
        values around them, and one stretch of next-value predictions.
    """
    allowed = np.flatnonzero(chosen)
    spread = np.linspace(0, len(allowed) - 1, EXAMPLE_COUNT + 2)[1:-1]
    paths = []
    for index in allowed[spread.astype(int)]:
        position = split + index
        paths.append({
            "position": int(position),
            "before": values[position - EXAMPLE_PAST:position].tolist(),
            "after": values[position:position + STEPS].tolist(),
            "forecasts": {label: np.round(runs[0][index], 5).tolist()
                          for label, runs in forecasts.items()},
        })

    first = allowed[len(allowed) // 2]
    stretch = slice(first, first + NEXT_VALUE_COUNT)
    next_values = {
        "position": int(split + first),
        "actual": values[split + first:split + first
                         + NEXT_VALUE_COUNT].tolist(),
        "forecasts": {label: np.round(runs[0][stretch, 0], 5).tolist()
                      for label, runs in forecasts.items()},
    }
    return paths, next_values


def compare(args):
    """
    Forecast with all networks and score them.

    Purpose: the whole comparison.

    Args:
        args: parsed command-line options.

    Returns:
        The results, ready to be saved as JSON.
    """
    values = load_series(args.data)
    split = split_index(len(values), args.train_ratio)
    if split < LONGEST_WINDOW or len(values) - split < STEPS:
        raise SystemExit(f"{args.data}: {len(values)} values is too few")

    jobs = [(None, values, split)]
    jobs += [(path, values, split) for _, path in args.models]
    with multiprocessing.Pool(min(args.processes, len(jobs))) as pool:
        outputs = pool.map(forecast_all, jobs, chunksize=1)
    forecasts = {BASELINE: [outputs[0]]}
    for (label, _), output in zip(args.models, outputs[1:]):
        forecasts.setdefault(label, []).append(output)

    positions = np.arange(split, len(values) - STEPS + 1)
    targets = np.lib.stride_tricks.sliding_window_view(values, STEPS)[split:]
    last_values = values[positions - 1]
    everywhere = np.ones(len(positions), dtype=bool)
    chosen = everywhere
    if args.exclude:
        first, last = args.exclude
        chosen = ((positions + STEPS <= first)
                  | (positions - LONGEST_WINDOW > last))
        if not chosen.any():
            raise SystemExit("--exclude leaves no forecasts to score")

    paths, next_values = pick_examples(forecasts, values, split, chosen)
    return {
        "data": Path(args.data).name,
        "values": len(values),
        "split": split,
        "excluded": args.exclude,
        "positions": int(chosen.sum()),
        "horizons": HORIZONS,
        "scores": score_all(forecasts, targets, last_values, chosen),
        "scores_all_positions": score_all(forecasts, targets, last_values,
                                          everywhere),
        "examples": paths,
        "next_values": next_values,
    }


def print_table(results):
    """
    Print the skill of every network and its next-value error.

    Purpose: a quick look without opening the JSON file.

    Args:
        results: from compare.
    """
    print(f"{results['positions']} test positions; skill against repeating "
          "the last value, in %")
    print(f"{'network':24s} {'MAE 1 step':>10s} "
          + " ".join(f"{horizon:>6d}st" for horizon in HORIZONS))
    for label, scores in results["scores"].items():
        print(f"{label:24s} {scores[1]['mae']:10.6f} "
              + " ".join(f"{100 * scores[horizon]['skill']:+8.2f}"
                         for horizon in HORIZONS))


def labelled_file(text):
    """
    Parse one LABEL=FILE argument.

    Purpose: argparse type of the networks to compare.

    Args:
        text: argument as typed by the user.

    Returns:
        (label, path).

    Raises:
        argparse.ArgumentTypeError: if the argument has another form.
    """
    label, separator, path = text.partition("=")
    if not (label and separator and path) or label == BASELINE:
        raise argparse.ArgumentTypeError(f"not of the form LABEL=FILE: {text}")
    return label, Path(path)


def main():
    """
    Parse options, compare the networks and save the results.

    Purpose: program entry point.
    """
    parser = argparse.ArgumentParser(
        description="Score the forecasts of trained networks alike.")
    parser.add_argument("models", nargs="+", type=labelled_file,
                        metavar="LABEL=FILE",
                        help="parameter file of a trained network; repeat a "
                             "label for several seeds")
    parser.add_argument("--data", type=Path, required=True,
                        help="time series the networks were trained on")
    parser.add_argument("--train-ratio", type=float, default=0.9,
                        help="fraction used for training (default: 0.9)")
    parser.add_argument("--exclude", type=int, nargs=2,
                        metavar=("FIRST", "LAST"),
                        help="positions no scored forecast may touch")
    parser.add_argument("--processes", type=positive_int, default=8,
                        help="networks evaluated at the same time "
                             "(default: 8)")
    parser.add_argument("--output", type=Path, required=True,
                        help="JSON file to write")
    args = parser.parse_args()

    results = compare(args)
    print_table(results)
    try:
        args.output.write_text(json.dumps(results), encoding="utf-8")
    except OSError as error:
        raise SystemExit(f"{args.output}: {error}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
