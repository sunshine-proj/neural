#!/usr/bin/env python3
"""
A 2-2-1 feedforward neural network that learns XOR.

Architecture:
    2 inputs -> 2 hidden sigmoid neurons -> 1 sigmoid output

It learns XOR, or a truth table given with --logic (see common/logic.py).

Dependencies:
    python -m pip install numpy

Run:
    python xor_2_2_1.py
    python xor_2_2_1.py --seed 3
    python xor_2_2_1.py --logic ../data/and.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.logic import load_logic  # noqa: E402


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

    def train(self, X, Y, epochs=30000, print_every=5000):
        """
        Full-batch gradient descent.

        Purpose: fit the network to the samples.

        Args:
            X: inputs, shape (2, samples)
            Y: targets, shape (1, samples)
            epochs: number of updates
            print_every: report interval, 0 for none
        """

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
    return parser.parse_args()


def main():
    """
    Train on a truth table and print the results.

    Purpose: program entry point.
    """

    args = parse_arguments()

    # Each column is one training example: (0,0), (0,1), (1,0), (1,1).
    X = np.array([
        [0.0, 0.0, 1.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
    ])

    # XOR targets in the same sample order.
    Y = np.array([[0.0, 1.0, 1.0, 0.0]])
    title = "XOR results"

    if args.logic:
        inputs, targets = load_logic(args.logic)
        X, Y = inputs.T, targets.reshape(1, -1)
        title = "Results"

    network = XORNetwork(learning_rate=1.0, seed=args.seed)
    network.train(X, Y, epochs=30000, print_every=5000)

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


if __name__ == "__main__":
    main()
