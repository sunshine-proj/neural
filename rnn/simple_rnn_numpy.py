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

Requirements:
    pip install numpy matplotlib

Run:
    python simple_rnn_numpy.py
    python simple_rnn_numpy.py --data ../data/timeseries.csv --epochs 10
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.cli import positive_int  # noqa: E402
from common.timeseries import load_series, normalize_series  # noqa: E402

SEQUENCE_LENGTH = 25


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
    return parser.parse_args()


def main():
    """
    Train the RNN, then plot one test sequence.

    Purpose: program entry point.
    """

    args = parse_arguments()
    np.random.seed(42)

    values = load_series(args.data) if args.data else make_sine_data()
    series, split, _, _ = normalize_series(
        values, args.train_ratio, SEQUENCE_LENGTH
    )

    # Keep the last part for testing; do not train on it.
    X_train, Y_train = make_windows(series[:split], SEQUENCE_LENGTH)
    X_test, Y_test = make_windows(
        series[split - SEQUENCE_LENGTH:], SEQUENCE_LENGTH
    )

    rnn = SimpleRNN(
        input_size=1,
        hidden_size=16,
        output_size=1,
        learning_rate=0.01,
        seed=7,
    )

    epochs = args.epochs
    for epoch in range(epochs):
        # Shuffle training windows each epoch.
        order = np.random.permutation(len(X_train))
        losses = []

        for idx in order:
            loss = rnn.train_one_sequence(X_train[idx], Y_train[idx])
            losses.append(loss)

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


if __name__ == "__main__":
    main()
