"""
A simple Elman RNN implemented from scratch with NumPy.

Task:
    Given a sequence of values, predict the next value at every time step.
    The example trains on a sine wave, or on a CSV file given with --data
    (see common/timeseries.py):
        input  = [x(t), x(t+1), ..., x(t+T-1)]
        target = [x(t+1), x(t+2), ..., x(t+T)]

The network uses:
    h_t = tanh(W_xh @ x_t + W_hh @ h_(t-1) + b_h)
    y_t = W_hy @ h_t + b_y

Training uses Backpropagation Through Time (BPTT), mean squared error,
SGD, and global gradient clipping.

The learned parameters and test predictions are saved in the results folder
(see common/results.py). --predict runs the model on a new series, and --load
uses saved parameters instead of training. --forecast N continues the
series by N values, each predicted from the ones before. With --history FILE,
training is also recorded for the viewer (see common/history.py);
--history-every N sets the epochs between snapshots.

Requirements:
    pip install numpy matplotlib

Run:
    python simple_rnn_numpy.py
    python simple_rnn_numpy.py --data ../data/timeseries.csv --epochs 10
    python simple_rnn_numpy.py --load ../results/simple_rnn_py_sine_params.txt \\
        --predict ../data/timeseries.csv
    python simple_rnn_numpy.py --history ../results/simple_rnn_history.jsonl
    python simple_rnn_numpy.py --data ../data/timeseries.csv --forecast 50
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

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

SEQUENCE_LENGTH = 25
HIDDEN_SIZE = 16
DEFAULT_HISTORY_EVERY = 1
# Attribute names of the weights and biases, in file order.
PARAMETER_NAMES = ("W_xh", "W_hh", "W_hy", "b_h", "b_y")


class SimpleRNN:
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.01,
                 seed=42):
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

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate

        # Xavier-style initialization for input/output weights.
        self.W_xh = rng.normal(
            0, np.sqrt(1 / input_size), (hidden_size, input_size)
        )
        self.W_hh = rng.normal(
            0, np.sqrt(1 / hidden_size), (hidden_size, hidden_size)
        )
        self.W_hy = rng.normal(
            0, np.sqrt(1 / hidden_size), (output_size, hidden_size)
        )

        self.b_h = np.zeros((hidden_size, 1))
        self.b_y = np.zeros((output_size, 1))

    def forward(self, sequence, h0=None):
        """
        Process one sequence.

        Purpose: compute predictions and the values BPTT needs.

        Args:
            sequence: shape (time_steps, input_size)
            h0: initial hidden state, zeros if None

        Returns:
            (predictions, cache, final hidden state).
        """

        if h0 is None:
            h_prev = np.zeros((self.hidden_size, 1))
        else:
            h_prev = h0.copy()

        cache = []
        predictions = []

        for x_row in sequence:
            x = x_row.reshape(self.input_size, 1)

            z = self.W_xh @ x + self.W_hh @ h_prev + self.b_h
            h = np.tanh(z)

            y = self.W_hy @ h + self.b_y

            cache.append((x, h_prev, h))
            predictions.append(y.ravel())

            h_prev = h

        return np.asarray(predictions), cache, h_prev

    def train_one_sequence(self, sequence, targets, clip_value=1.0):
        """
        Train on one sequence using BPTT.

        Purpose: learn from a single window.

        Args:
            sequence: shape (time_steps, input_size)
            targets: shape (time_steps, output_size)
            clip_value: largest allowed gradient norm

        Returns:
            The loss before the update.
        """

        predictions, cache, _ = self.forward(sequence)

        targets = np.asarray(targets)
        time_steps = len(sequence)

        # Mean squared error averaged over time and output dimensions.
        loss = np.mean((predictions - targets) ** 2)

        dW_xh = np.zeros_like(self.W_xh)
        dW_hh = np.zeros_like(self.W_hh)
        dW_hy = np.zeros_like(self.W_hy)
        db_h = np.zeros_like(self.b_h)
        db_y = np.zeros_like(self.b_y)

        dh_next = np.zeros((self.hidden_size, 1))

        # Backpropagate from the last time step to the first.
        for t in reversed(range(time_steps)):
            x, h_prev, h = cache[t]
            y = predictions[t].reshape(self.output_size, 1)
            target = targets[t].reshape(self.output_size, 1)

            # Derivative of mean squared error.
            dy = (2.0 / (time_steps * self.output_size)) * (y - target)

            dW_hy += dy @ h.T
            db_y += dy

            # Current output error plus error arriving from the future.
            dh = self.W_hy.T @ dy + dh_next
            dz = dh * (1.0 - h ** 2)  # derivative of tanh

            dW_xh += dz @ x.T
            dW_hh += dz @ h_prev.T
            db_h += dz

            dh_next = self.W_hh.T @ dz

        # Clip all gradients together to reduce exploding-gradient risk.
        gradients = [dW_xh, dW_hh, dW_hy, db_h, db_y]
        total_norm = np.sqrt(sum(np.sum(g * g) for g in gradients))

        if total_norm > clip_value:
            scale = clip_value / (total_norm + 1e-12)
            gradients = [g * scale for g in gradients]

        dW_xh, dW_hh, dW_hy, db_h, db_y = gradients

        # Gradient descent parameter update.
        lr = self.learning_rate
        self.W_xh -= lr * dW_xh
        self.W_hh -= lr * dW_hh
        self.W_hy -= lr * dW_hy
        self.b_h -= lr * db_h
        self.b_y -= lr * db_y

        return float(loss)

    def record_history(self, history, epoch, epochs, inputs, targets):
        """
        Write a snapshot of the network to the history file, if one is due.

        Purpose: let the viewer replay training. The loss is the mean squared
        error over all training windows with the weights being saved. There
        is no accuracy, because the task is regression.

        Args:
            history: History to write to; may be disabled.
            epoch: number of epochs trained so far.
            epochs: number of epochs the run will train.
            inputs: training windows, each of shape (time_steps, 1).
            targets: the expected values for each window, same shape.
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
            "weights": [self.W_xh.T, self.W_hy.T],
            "biases": [self.b_h.ravel(), self.b_y.ravel()],
            "recurrent": self.W_hh.T,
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

        predictions, _, _ = self.forward(sequence)
        return predictions


def make_sine_data():
    """
    Create a sine-wave series.

    Purpose: provide data when --data is not given.

    Returns:
        1-D array of raw values.
    """

    return np.sin(np.linspace(0, 80, 5000))


def make_windows(values, sequence_length):
    """
    Cut a series into windows.

    Purpose: pair each window with the same window one step later.

    Args:
        values: 1-D array
        sequence_length: steps per window

    Returns:
        (inputs, targets), each of shape (windows, sequence_length, 1).
    """

    inputs, targets = [], []

    for start in range(len(values) - sequence_length):
        inputs.append(values[start:start + sequence_length, None])
        targets.append(values[start + 1:start + sequence_length + 1, None])

    return np.asarray(inputs), np.asarray(targets)


def predict_series(rnn, series, first, stop):
    """
    Predict a range of positions of a series.

    Purpose: each value is predicted from the window before it.

    Args:
        rnn: trained network
        series: normalized 1-D array
        first: first position to predict, at least SEQUENCE_LENGTH
        stop: one past the last position, at most len(series) + 1

    Returns:
        List of normalized predictions.
    """

    return [
        rnn.predict(series[t - SEQUENCE_LENGTH:t].reshape(-1, 1))[-1, 0]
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

    entries = {"network": "simple_rnn", "mean": mean, "std": std}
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
    params.text("network", ["simple_rnn"])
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
        series: normalized series, at least SEQUENCE_LENGTH values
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
            window: SEQUENCE_LENGTH normalized values

        Returns:
            The normalized next value.
        """
        return predict_series(
            rnn, window, SEQUENCE_LENGTH, SEQUENCE_LENGTH + 1
        )[0]

    save_forecast(
        path, predict_next, series, SEQUENCE_LENGTH, steps, mean, std
    )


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

    series = load_new_series(data, SEQUENCE_LENGTH, mean, std)
    predictions = predict_series(rnn, series, SEQUENCE_LENGTH, len(series) + 1)
    save_series_predictions(
        results.predictions_path(run, data),
        series, SEQUENCE_LENGTH, predictions, mean, std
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

    parser = argparse.ArgumentParser(description="Train a simple RNN.")
    parser.add_argument("--data", type=Path, help="CSV time series to learn")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--epochs", type=positive_int, default=30)
    add_model_options(parser)
    add_forecast_option(parser)
    add_history_options(parser)
    args = parser.parse_args()
    check_load_options(parser, args)
    check_history_options(parser, args)
    return args


def create_rnn():
    """
    Create the network used by this program.

    Purpose: training and --load need the same shape.

    Returns:
        An untrained SimpleRNN.
    """

    return SimpleRNN(
        input_size=1,
        hidden_size=HIDDEN_SIZE,
        output_size=1,
        learning_rate=0.01,
        seed=7,
    )


def run_training(rnn, args):
    """
    Train the RNN, save the results and plot one test sequence.

    Purpose: the mode used without --load.

    Args:
        rnn: network to train
        args: parsed command-line options

    Returns:
        (mean, std, run name).
    """

    np.random.seed(42)

    values = load_series(args.data) if args.data else make_sine_data()
    series, split, mean, std = normalize_series(
        values, args.train_ratio, SEQUENCE_LENGTH
    )

    # Keep the last part for testing; do not train on it.
    X_train, Y_train = make_windows(series[:split], SEQUENCE_LENGTH)
    X_test, Y_test = make_windows(
        series[split - SEQUENCE_LENGTH:], SEQUENCE_LENGTH
    )

    epochs = args.epochs
    history = History(
        args.history, args.history_every or DEFAULT_HISTORY_EVERY
    )
    history.write_header(
        network="simple_rnn", language="py", task="series",
        activation="tanh", epochs=epochs,
        layers=[1, rnn.hidden_size, 1], recurrent=1,
    )
    rnn.record_history(history, 0, epochs, X_train, Y_train)
    for epoch in range(epochs):
        # Shuffle training windows each epoch.
        order = np.random.permutation(len(X_train))
        losses = []

        for idx in order:
            loss = rnn.train_one_sequence(X_train[idx], Y_train[idx])
            losses.append(loss)

        rnn.record_history(history, epoch + 1, epochs, X_train, Y_train)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            test_losses = []
            for x, y in zip(X_test[::10], Y_test[::10]):
                prediction = rnn.predict(x)
                test_losses.append(np.mean((prediction - y) ** 2))

            print(
                f"Epoch {epoch + 1:2d}/{epochs} | "
                f"train loss: {np.mean(losses):.6f} | "
                f"test loss: {np.mean(test_losses):.6f}"
            )

    history.close()

    run = results.run_name("simple_rnn", args.data or "sine")
    save_params(rnn, mean, std, run)
    save_series_predictions(
        results.predictions_path(run), series, split,
        predict_series(rnn, series, split, len(series)), mean, std
    )
    if args.forecast:
        run_forecast(rnn, series, args.forecast, mean, std,
                     results.forecast_path(run))

    # Plot one held-out sequence and the model's next-step predictions.
    sample_x = X_test[0]
    sample_y = Y_test[0]
    predicted_y = rnn.predict(sample_x)

    plt.figure(figsize=(10, 5))
    plt.plot(sample_y[:, 0], label="Expected next value")
    plt.plot(predicted_y[:, 0], "--", label="RNN prediction")
    plt.title("Simple RNN: next-step sequence prediction")
    plt.xlabel("Time step within the input window")
    plt.ylabel("Normalized value")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Example: use the final hidden-state output to predict the next value
    # after a supplied sequence.
    next_value = rnn.predict(sample_x)[-1, 0]
    print(f"Prediction after the final input step: {next_value:.4f}")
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
