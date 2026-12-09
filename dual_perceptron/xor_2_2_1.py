#!/usr/bin/env python3
"""
A 2-2-1 feedforward neural network that learns XOR.

Architecture:
    2 inputs -> 2 hidden sigmoid neurons -> 1 sigmoid output

It learns XOR, or a truth table given with --logic (see common/logic.py).

The learned parameters and predictions are saved in the results folder (see
common/results.py). --predict runs the model on new data, and --load uses
saved parameters instead of training. With --history FILE, training is also
recorded for the viewer (see common/history.py); --history-every N sets the
interval in epochs.

Dependencies:
    python -m pip install numpy

Run:
    python xor_2_2_1.py
    python xor_2_2_1.py --seed 3
    python xor_2_2_1.py --logic ../data/and.csv
    python xor_2_2_1.py --history ../results/xor_2_2_1_history.jsonl
    python xor_2_2_1.py --load ../results/xor_2_2_1_py_xor_params.txt \\
        --predict ../data/xor_test.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import results  # noqa: E402
from common.cli import (  # noqa: E402
    add_history_options,
    add_model_options,
    check_history_options,
    check_load_options,
)
from common.history import History  # noqa: E402
from common.logic import (  # noqa: E402
    load_logic,
    load_new_samples,
    print_accuracy,
    save_predictions,
)

EPOCHS = 30000
# About 100 snapshots per run.
DEFAULT_HISTORY_EVERY = 300

# Parameter names and shapes, in file order.
PARAMETER_SHAPES = {"W1": (2, 2), "b1": (2, 1), "W2": (1, 2), "b2": (1, 1)}


def sigmoid(z):
    """
    Numerically stable sigmoid.

    Purpose: activation of all neurons.

    Args:
        z: weighted sums

    Returns:
        Values between 0 and 1.
    """

    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


class XORNetwork:
    def __init__(self, learning_rate=1.0, seed=7):
        """
        Create the network with random weights.

        Purpose: set up before training.

        Args:
            learning_rate: gradient descent step size
            seed: random seed
        """

        self.learning_rate = learning_rate
        rng = np.random.default_rng(seed)

        # Layer 1: 2 hidden neurons, each connected to 2 inputs.
        self.W1 = rng.normal(0.0, 1.0, size=(2, 2))
        self.b1 = np.zeros((2, 1))

        # Layer 2: 1 output neuron connected to 2 hidden neurons.
        self.W2 = rng.normal(0.0, 1.0, size=(1, 2))
        self.b2 = np.zeros((1, 1))

    def forward(self, X):
        """
        Forward propagation.

        Purpose: compute outputs and keep values for backpropagation.

        Args:
            X: inputs, shape (2, samples)

        Returns:
            Output probabilities, shape (1, samples).
        """

        self.Z1 = self.W1 @ X + self.b1
        self.A1 = sigmoid(self.Z1)

        self.Z2 = self.W2 @ self.A1 + self.b2
        self.A2 = sigmoid(self.Z2)
        return self.A2

    @staticmethod
    def binary_cross_entropy(y_true, y_pred):
        """
        Mean binary cross-entropy.

        Purpose: measure prediction quality.

        Args:
            y_true: expected outputs
            y_pred: network outputs

        Returns:
            The mean loss.
        """

        eps = 1e-12
        p = np.clip(y_pred, eps, 1.0 - eps)
        return -np.mean(y_true * np.log(p) +
                        (1.0 - y_true) * np.log(1.0 - p))

    def record_history(self, history, epoch, epochs, X, Y):
        """
        Write a snapshot of the network to the history file, if one is due.

        Purpose: let the viewer replay training. The loss and accuracy are
        measured on the training samples with the weights being saved.

        Args:
            history: History to write to; may be disabled
            epoch: number of epochs trained so far
            epochs: number of epochs the run will train
            X: inputs, shape (2, samples)
            Y: targets, shape (1, samples)
        """

        if not history.wanted(epoch, epochs):
            return

        predictions = self.forward(X)
        # The viewer wants weights[l][i][j] from neuron i to neuron j, which
        # is the transpose of W.
        history.write({
            "epoch": epoch,
            "loss": self.binary_cross_entropy(Y, predictions),
            "accuracy": np.mean((predictions >= 0.5) == (Y >= 0.5)),
            "weights": [self.W1.T, self.W2.T],
            "biases": [self.b1.ravel(), self.b2.ravel()],
            "outputs": predictions.ravel(),
        })

    def train(self, X, Y, epochs=EPOCHS, print_every=5000, history=None):
        """
        Full-batch gradient descent.

        Purpose: fit the network to the samples.

        Args:
            X: inputs, shape (2, samples)
            Y: targets, shape (1, samples)
            epochs: number of updates
            print_every: report interval, 0 for none
            history: History to record training in, or None
        """

        history = history or History()
        self.record_history(history, 0, epochs, X, Y)
        number_of_samples = X.shape[1]

        for epoch in range(1, epochs + 1):
            # Forward propagation
            predictions = self.forward(X)
            loss = self.binary_cross_entropy(Y, predictions)

            # Backpropagation for sigmoid output + binary cross-entropy
            dZ2 = self.A2 - Y
            dW2 = (dZ2 @ self.A1.T) / number_of_samples
            db2 = np.sum(dZ2, axis=1, keepdims=True) / number_of_samples

            dA1 = self.W2.T @ dZ2
            dZ1 = dA1 * self.A1 * (1.0 - self.A1)
            dW1 = (dZ1 @ X.T) / number_of_samples
            db1 = np.sum(dZ1, axis=1, keepdims=True) / number_of_samples

            # Gradient descent
            self.W2 -= self.learning_rate * dW2
            self.b2 -= self.learning_rate * db2
            self.W1 -= self.learning_rate * dW1
            self.b1 -= self.learning_rate * db1

            self.record_history(history, epoch, epochs, X, Y)

            if print_every and epoch % print_every == 0:
                print(f"Epoch {epoch:5d} | loss = {loss:.6f}")

    def predict(self, X):
        """
        Compute probabilities and classes.

        Purpose: use the trained network.

        Args:
            X: inputs, shape (2, samples)

        Returns:
            (probabilities, classes).
        """

        probabilities = self.forward(X)
        classes = (probabilities >= 0.5).astype(int)
        return probabilities, classes


def save_params(network, run):
    """
    Save the weights and biases.

    Purpose: let a later run use the model with --load.

    Args:
        network: trained network
        run: name of the run
    """

    entries = {"network": "xor_2_2_1"}
    for name in PARAMETER_SHAPES:
        entries[name] = getattr(network, name)
    results.save_params(run, entries)


def load_params(network, path):
    """
    Load the weights and biases saved by save_params.

    Purpose: the --load option.

    Args:
        network: network that receives them
        path: parameter file
    """

    params = results.Params(path)
    params.text("network", ["xor_2_2_1"])
    for name, shape in PARAMETER_SHAPES.items():
        setattr(network, name, params.array(name, shape))


def classify(network, X, targets, run, data=None):
    """
    Classify samples and save the results.

    Purpose: used for the training table and for --predict data.

    Args:
        network: trained network
        X: inputs, shape (2, samples)
        targets: shape (samples, 1), or None
        run: name of the run
        data: the --predict file, or None for the training table
    """

    probabilities, classes = network.predict(X)

    save_predictions(
        results.predictions_path(run, data),
        X.T, probabilities.T, classes.T, targets
    )
    if data:
        print_accuracy(classes.T, targets)


def run_training(network, logic_path, history_path, history_every):
    """
    Train on a truth table, report and save the results.

    Purpose: the mode used without --load.

    Args:
        network: network to train
        logic_path: truth table file, or None for the built-in XOR gate
        history_path: file to record training in, or None
        history_every: epochs between snapshots

    Returns:
        The name of the run.
    """

    # Each column is one training example: (0,0), (0,1), (1,0), (1,1).
    X = np.array([
        [0.0, 0.0, 1.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
    ])

    # XOR targets in the same sample order.
    Y = np.array([[0.0, 1.0, 1.0, 0.0]])
    title = "XOR results"

    if logic_path:
        inputs, targets = load_logic(logic_path)
        X, Y = inputs.T, targets.reshape(1, -1)
        title = "Results"

    history = History(history_path, history_every)
    history.write_header(
        network="xor_2_2_1", language="py", task="logic",
        activation="sigmoid", epochs=EPOCHS, layers=[2, 2, 1],
        inputs=X.T, targets=Y.ravel(),
    )
    network.train(X, Y, epochs=EPOCHS, print_every=5000, history=history)
    history.close()

    probabilities, predictions = network.predict(X)

    print(f"\n{title}")
    print("X1  X2  Target  Probability  Prediction")
    print("----------------------------------------")
    for i in range(X.shape[1]):
        print(
            f"{int(X[0, i])}   {int(X[1, i])}     "
            f"{int(Y[0, i])}       {probabilities[0, i]:.4f}         "
            f"{predictions[0, i]}"
        )

    accuracy = np.mean(predictions == Y)
    print(f"\nTraining accuracy: {accuracy * 100:.1f}%")

    print("\nLearned parameters:")
    print("W1 =\n", network.W1)
    print("b1 =\n", network.b1)
    print("W2 =\n", network.W2)
    print("b2 =\n", network.b2)

    run = results.run_name("xor_2_2_1", logic_path or "xor")
    print()
    save_params(network, run)
    classify(network, X, Y.T, run)
    return run


def parse_arguments():
    """
    Read the command-line options.

    Purpose: choose the seed and data.

    Returns:
        The parsed options.
    """

    parser = argparse.ArgumentParser(description="Train a 2-2-1 network.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--logic", type=Path, help="truth table to learn")
    add_history_options(parser)
    add_model_options(parser)
    args = parser.parse_args()
    check_load_options(parser, args)
    check_history_options(parser, args)
    return args


def main():
    """
    Train or load a network, then classify new data if asked.

    Purpose: program entry point.
    """

    args = parse_arguments()
    network = XORNetwork(learning_rate=1.0, seed=args.seed)

    if args.load:
        load_params(network, args.load)
        run = results.loaded_run_name(args.load)
    else:
        run = run_training(
            network, args.logic, args.history,
            args.history_every or DEFAULT_HISTORY_EVERY
        )

    if args.predict:
        inputs, targets = load_new_samples(args.predict, 1)
        classify(network, inputs.T, targets, run, args.predict)


if __name__ == "__main__":
    main()
