"""
A simple Vanilla RNN implemented with NumPy.

The network:
    input -> tanh recurrent hidden state -> linear output

It is trained to predict the next value in a time series. The series is
synthetic unless --data names a CSV file (see common/timeseries.py).
No deep-learning framework is required.

Install:
    python -m pip install numpy matplotlib

Run:
    python rnn_numpy.py
    python rnn_numpy.py --data ../data/timeseries.csv --epochs 10
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.cli import positive_int  # noqa: E402
from common.timeseries import load_series, normalize_series  # noqa: E402

WINDOW_SIZE = 20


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
    parser.add_argument("--epochs", type=positive_int, default=25)
    return parser.parse_args()


def main():
    """
    Train the RNN and report its test error.

    Purpose: program entry point.
    """

    args = parse_arguments()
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

    train_series = series[:split]
    # The first test target needs the window that precedes it.
    test_series = series[split - window_size:]

    train_x, train_y = make_windows(train_series, window_size)

    rnn = VanillaRNN(
        input_size=1,
        hidden_size=24,
        output_size=1,
        learning_rate=0.005,
        seed=7,
    )

    epochs = args.epochs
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

    # Predict each next value from a rolling 20-point input window.
    context = test_series[:window_size].copy()
    predictions = []

    for actual_next in test_series[window_size:]:
        input_window = context[-window_size:].reshape(-1, 1)
        next_value = rnn.predict(input_window)[-1, 0]
        predictions.append(next_value)
        context = np.append(context, actual_next)

    predictions = np.asarray(predictions)
    actual = test_series[window_size:]

    # Convert predictions back to the original series scale.
    predictions_original = predictions * std + mean
    actual_original = actual * std + mean

    mse = np.mean((predictions_original - actual_original) ** 2)
    print(f"\nTest one-step-ahead MSE (original scale): {mse:.6f}")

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


if __name__ == "__main__":
    main()
