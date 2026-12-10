"""
A simple Vanilla RNN implemented with NumPy.

The network:
    input -> tanh recurrent hidden state -> linear output

It is trained to predict the next value in a time series. The series is
synthetic unless --data names a CSV file (see common/timeseries.py).
No deep-learning framework is required.

The learned parameters and test predictions are saved in the results folder
(see common/results.py). --predict runs the model on a new series, and --load
uses saved parameters instead of training. --forecast N continues the
series by N values, each predicted from the ones before. With --history FILE,
training is also recorded for the viewer (see common/history.py);
--history-every N sets the interval in epochs.

Install:
    python -m pip install numpy matplotlib

Run:
    python rnn_numpy.py
    python rnn_numpy.py --data ../data/timeseries.csv --epochs 10
    python rnn_numpy.py --history ../results/rnn_history.jsonl
    python rnn_numpy.py --data ../data/timeseries.csv --forecast 50
    python rnn_numpy.py --load ../results/rnn_py_synthetic_params.txt \\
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
    add_history_options,
    add_model_options,
    check_history_options,
    check_load_options,
    positive_int,
)
from common.history import History  # noqa: E402
from common.timeseries import (  # noqa: E402
    load_new_series,
    load_series,
    normalize_series,
    save_forecast,
    save_series_predictions,
)

WINDOW_SIZE = 20
DEFAULT_EPOCHS = 25
# Every epoch is recorded: a run has few epochs.
DEFAULT_HISTORY_EVERY = 1
# Attribute names of the weights and biases, in file order.
PARAMETER_NAMES = ("Wxh", "Whh", "Why", "bh", "by")


class VanillaRNN:
    def __init__(self, input_size=1, hidden_size=16, output_size=1,
                 learning_rate=0.01, seed=42):
        """
        Create the network with random weights.

        Purpose: set up the RNN before training.

        Args:
            input_size: features per time step
            hidden_size: hidden units
            output_size: outputs per time step
            learning_rate: gradient descent step size
            seed: random seed
        """

        rng = np.random.default_rng(seed)

        self.hidden_size = hidden_size
        self.learning_rate = learning_rate

        # Xavier-style initialization for input and output weights.
        self.Wxh = rng.normal(
            0, np.sqrt(1 / input_size), (hidden_size, input_size)
        )
        self.Whh = rng.normal(
            0, np.sqrt(1 / hidden_size), (hidden_size, hidden_size)
        )
        self.Why = rng.normal(
            0, np.sqrt(1 / hidden_size), (output_size, hidden_size)
        )

        self.bh = np.zeros((hidden_size, 1))
        self.by = np.zeros((output_size, 1))

    @staticmethod
    def _as_column(vector):
        """
        Reshape a vector to a column.

        Purpose: keep matrix products consistent.

        Args:
            vector: array-like

        Returns:
            Float array of shape (n, 1).
        """

        return np.asarray(vector, dtype=float).reshape(-1, 1)

    def forward(self, sequence):
        """
        Process one sequence.

        Purpose: compute predictions and the values BPTT needs.

        Args:
            sequence: shape (time_steps, input_size)

        Returns:
            (predictions, cache), predictions of shape (time_steps,
            output_size).
        """

        sequence = np.asarray(sequence, dtype=float)
        if sequence.ndim == 1:
            sequence = sequence.reshape(-1, 1)

        h_previous = np.zeros((self.hidden_size, 1))
        hidden_states = []
        outputs = []
        previous_states = []

        for x in sequence:
            x = self._as_column(x)
            previous_states.append(h_previous)

            z = self.Wxh @ x + self.Whh @ h_previous + self.bh
            h = np.tanh(z)
            y = self.Why @ h + self.by

            hidden_states.append(h)
            outputs.append(y)
            h_previous = h

        predictions = np.concatenate(outputs, axis=1).T
        cache = (sequence, hidden_states, previous_states)
        return predictions, cache

    def train_sequence(self, inputs, targets, clip_norm=1.0):
        """
        One update using Backpropagation Through Time.

        Purpose: learn from a single window.

        Args:
            inputs: shape (time_steps, input_size)
            targets: shape (time_steps, output_size)
            clip_norm: largest allowed gradient norm

        Returns:
            The loss before the update.
        """

        predictions, cache = self.forward(inputs)
        sequence, hidden_states, previous_states = cache

        targets = np.asarray(targets, dtype=float)
        if targets.ndim == 1:
            targets = targets.reshape(-1, 1)

        time_steps = len(sequence)
        if targets.shape != predictions.shape:
            raise ValueError(
                f"Target shape {targets.shape} does not match "
                f"prediction shape {predictions.shape}"
            )

        # Mean squared error over time steps and output features.
        loss = np.mean((predictions - targets) ** 2)

        dWxh = np.zeros_like(self.Wxh)
        dWhh = np.zeros_like(self.Whh)
        dWhy = np.zeros_like(self.Why)
        dbh = np.zeros_like(self.bh)
        dby = np.zeros_like(self.by)

        dh_next = np.zeros((self.hidden_size, 1))
        output_size = predictions.shape[1]

        # Backpropagate from the final time step to the first.
        for t in reversed(range(time_steps)):
            y = self._as_column(predictions[t])
            target = self._as_column(targets[t])
            dy = (2.0 / (time_steps * output_size)) * (y - target)

            h = hidden_states[t]
            h_previous = previous_states[t]
            x = self._as_column(sequence[t])

            dWhy += dy @ h.T
            dby += dy

            dh = self.Why.T @ dy + dh_next
            dz = dh * (1.0 - h * h)  # derivative of tanh

            dWxh += dz @ x.T
            dWhh += dz @ h_previous.T
            dbh += dz

            dh_next = self.Whh.T @ dz

        # Global gradient clipping helps prevent exploding gradients.
        gradients = [dWxh, dWhh, dWhy, dbh, dby]
        total_norm = np.sqrt(sum(np.sum(g * g) for g in gradients))
        if total_norm > clip_norm:
            scale = clip_norm / (total_norm + 1e-12)
            gradients = [g * scale for g in gradients]
            dWxh, dWhh, dWhy, dbh, dby = gradients

        # Gradient descent update.
        lr = self.learning_rate
        self.Wxh -= lr * dWxh
        self.Whh -= lr * dWhh
        self.Why -= lr * dWhy
        self.bh -= lr * dbh
        self.by -= lr * dby

        return float(loss)

    def record_history(self, history, epoch, epochs, inputs, targets):
        """
        Write a snapshot of the network to the history file, if one is due.

        Purpose: let the viewer replay training. The loss is the mean squared
        error over all training windows with the weights being saved. There
        is no accuracy, because the task is regression.

        Args:
            history: History to write to; may be disabled
            epoch: number of epochs trained so far
            epochs: number of epochs the run will train
            inputs: training windows, each of shape (time_steps, 1)
            targets: the expected values for each window, same shape
        """

        if not history.wanted(epoch, epochs):
            return

        loss = np.mean([
            np.mean((self.predict(x) - y) ** 2)
            for x, y in zip(inputs, targets)
        ])
        # The viewer wants weights[l][i][j] from neuron i to neuron j, which
        # is the transpose of each matrix.
        history.write({
            "epoch": epoch,
            "loss": loss,
            "weights": [self.Wxh.T, self.Why.T],
            "biases": [self.bh.ravel(), self.by.ravel()],
            "recurrent": self.Whh.T,
        })

    def predict(self, sequence):
        """
        Compute predictions for a sequence.

        Purpose: use the trained network.

        Args:
            sequence: shape (time_steps, input_size)

        Returns:
            Predictions, shape (time_steps, output_size).
        """

        predictions, _ = self.forward(sequence)
        return predictions


def make_dataset(number_of_points=1200):
    """
    Create a series with several frequencies.

    Purpose: provide data when --data is not given.

    Args:
        number_of_points: length of the series

    Returns:
        1-D array of raw values.
    """

    t = np.linspace(0, 80, number_of_points)
    return (
        np.sin(t)
        + 0.35 * np.sin(0.23 * t)
        + 0.10 * np.sin(2.7 * t)
    )


def make_windows(series, window_size=20):
    """
    Cut a series into training windows.

    Purpose: pair each window with the same window one step later.

    Args:
        series: 1-D array
        window_size: steps per window

    Returns:
        (inputs, targets) lists of (window_size, 1) arrays.
    """

    inputs, targets = [], []
    for start in range(len(series) - window_size):
        x = series[start:start + window_size]
        y = series[start + 1:start + window_size + 1]
        inputs.append(x.reshape(-1, 1))
        targets.append(y.reshape(-1, 1))
    return inputs, targets


def predict_series(rnn, series, first, stop):
    """
    Predict a range of positions of a series.

    Purpose: each value is predicted from the window before it.

    Args:
        rnn: trained network
        series: normalized 1-D array
        first: first position to predict, at least WINDOW_SIZE
        stop: one past the last position, at most len(series) + 1

    Returns:
        List of normalized predictions.
    """

    return [
        rnn.predict(series[t - WINDOW_SIZE:t].reshape(-1, 1))[-1, 0]
        for t in range(first, stop)
    ]


def save_params(rnn, mean, std, run):
    """
    Save the normalization, weights and biases.

    Purpose: let a later run use the model with --load.

    Args:
        rnn: trained network
        mean: mean of the training data
        std: standard deviation of the training data
        run: name of the run
    """

    entries = {"network": "rnn", "mean": mean, "std": std}
    for name in PARAMETER_NAMES:
        entries[name] = getattr(rnn, name)
    results.save_params(run, entries)


def load_params(rnn, path):
    """
    Load a model saved by save_params.

    Purpose: the --load option.

    Args:
        rnn: network that receives the weights and biases
        path: parameter file

    Returns:
        (mean, std) of the training data.
    """

    params = results.Params(path)
    params.text("network", ["rnn"])
    for name in PARAMETER_NAMES:
        shape = getattr(rnn, name).shape
        setattr(rnn, name, params.array(name, shape))
    return params.number("mean"), params.number("std", 1e-300)


def run_forecast(rnn, series, steps, mean, std, path):
    """
    Forecast values after the end of a series and save them.

    Purpose: the --forecast option.

    Args:
        rnn: trained network
        series: normalized series, at least WINDOW_SIZE values
        steps: number of values to forecast
        mean: mean of the training data
        std: standard deviation of the training data
        path: CSV file to write
    """

    def predict_next(window):
        """
        Predict the value after one window.

        Purpose: the step save_forecast repeats.

        Args:
            window: WINDOW_SIZE normalized values

        Returns:
            The normalized next value.
        """
        return predict_series(rnn, window, WINDOW_SIZE, WINDOW_SIZE + 1)[0]

    save_forecast(path, predict_next, series, WINDOW_SIZE, steps, mean, std)


def run_prediction(rnn, mean, std, data, run, forecast_steps=None):
    """
    Run a trained network on a new series.

    Purpose: the --predict option.

    Args:
        rnn: trained network
        mean: mean of the training data
        std: standard deviation of the training data
        data: CSV time series
        run: name of the run
        forecast_steps: values to forecast after the series, or None
    """

    series = load_new_series(data, WINDOW_SIZE, mean, std)
    predictions = predict_series(rnn, series, WINDOW_SIZE, len(series) + 1)
    save_series_predictions(
        results.predictions_path(run, data),
        series, WINDOW_SIZE, predictions, mean, std
    )
    if forecast_steps:
        run_forecast(rnn, series, forecast_steps, mean, std,
                     results.forecast_path(run, data))


def parse_arguments():
    """
    Read the command-line options.

    Purpose: choose the data and training length.

    Returns:
        The parsed options.
    """

    parser = argparse.ArgumentParser(description="Train a vanilla RNN.")
    parser.add_argument("--data", type=Path, help="CSV time series to learn")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--epochs", type=positive_int,
                        default=DEFAULT_EPOCHS)
    add_history_options(parser)
    add_model_options(parser)
    add_forecast_option(parser)
    args = parser.parse_args()
    check_load_options(parser, args)
    check_history_options(parser, args)
    return args


def create_rnn():
    """
    Create the network used by this program.

    Purpose: training and --load need the same shape.

    Returns:
        An untrained VanillaRNN.
    """

    return VanillaRNN(
        input_size=1,
        hidden_size=24,
        output_size=1,
        learning_rate=0.005,
        seed=7,
    )


def run_training(rnn, args):
    """
    Train the RNN, report its test error and save the results.

    Purpose: the mode used without --load.

    Args:
        rnn: network to train
        args: parsed command-line options, including the history options

    Returns:
        (mean, std, run name).
    """

    np.random.seed(42)

    values = load_series(args.data) if args.data else make_dataset()
    window_size = WINDOW_SIZE
    series, split, mean, std = normalize_series(
        values, args.train_ratio, window_size
    )
    if args.data:
        print(
            f"Data: {args.data} | {len(series)} values | "
            f"{split} training, {len(series) - split} test"
        )

    train_x, train_y = make_windows(series[:split], window_size)

    epochs = args.epochs
    history = History(
        args.history, args.history_every or DEFAULT_HISTORY_EVERY
    )
    history.write_header(
        network="rnn", language="py", task="series", activation="tanh",
        epochs=epochs, layers=[1, rnn.hidden_size, 1], recurrent=1,
    )
    rnn.record_history(history, 0, epochs, train_x, train_y)
    for epoch in range(1, epochs + 1):
        # Shuffle windows each epoch.
        order = np.random.permutation(len(train_x))
        losses = []

        for index in order:
            loss = rnn.train_sequence(train_x[index], train_y[index])
            losses.append(loss)

        print(
            f"Epoch {epoch:02d}/{epochs} - "
            f"mean training loss: {np.mean(losses):.6f}"
        )
        rnn.record_history(history, epoch, epochs, train_x, train_y)
    history.close()

    # Predict each next value from a rolling 20-point input window.
    predictions = np.asarray(
        predict_series(rnn, series, split, len(series))
    )
    actual = series[split:]

    # Convert predictions back to the original series scale.
    predictions_original = predictions * std + mean
    actual_original = actual * std + mean

    mse = np.mean((predictions_original - actual_original) ** 2)
    print(f"\nTest one-step-ahead MSE (original scale): {mse:.6f}")

    run = results.run_name("rnn", args.data or "synthetic")
    save_params(rnn, mean, std, run)
    save_series_predictions(
        results.predictions_path(run),
        series, split, predictions, mean, std
    )
    if args.forecast:
        run_forecast(rnn, series, args.forecast, mean, std,
                     results.forecast_path(run))

    try:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(11, 5))
        plt.plot(actual_original, label="Actual")
        plt.plot(predictions_original, label="RNN prediction")
        plt.title("Vanilla RNN: one-step-ahead time-series prediction")
        plt.xlabel("Test time step")
        plt.ylabel("Value")
        plt.legend()
        plt.tight_layout()
        plt.show()
    except ImportError:
        print("Install matplotlib to display the prediction plot.")

    return mean, std, run


def main():
    """
    Train or load a network, then predict a new series if asked.

    Purpose: program entry point.
    """

    args = parse_arguments()
    rnn = create_rnn()

    if args.load:
        mean, std = load_params(rnn, args.load)
        run = results.loaded_run_name(args.load)
    else:
        mean, std, run = run_training(rnn, args)

    if args.predict:
        run_prediction(rnn, mean, std, args.predict, run, args.forecast)


if __name__ == "__main__":
    main()
