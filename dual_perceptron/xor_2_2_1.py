#!/usr/bin/env python3
"""
A 2-2-1 feedforward neural network that learns XOR.

Architecture:
    2 inputs -> 2 hidden sigmoid neurons -> 1 sigmoid output

Dependencies:
    python -m pip install numpy

Run:
    python xor_2_2_1.py
"""

import numpy as np


def sigmoid(z):
    """Numerically stable sigmoid activation."""
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


class XORNetwork:
    def __init__(self, learning_rate=1.0, seed=7):
        self.learning_rate = learning_rate
        rng = np.random.default_rng(seed)

        # Layer 1: 2 hidden neurons, each connected to 2 inputs.
        self.W1 = rng.normal(0.0, 1.0, size=(2, 2))
        self.b1 = np.zeros((2, 1))

        # Layer 2: 1 output neuron connected to 2 hidden neurons.
        self.W2 = rng.normal(0.0, 1.0, size=(1, 2))
        self.b2 = np.zeros((1, 1))

    def forward(self, X):
        """Calculate predictions; X has shape (2, number_of_samples)."""
        self.Z1 = self.W1 @ X + self.b1
        self.A1 = sigmoid(self.Z1)

        self.Z2 = self.W2 @ self.A1 + self.b2
        self.A2 = sigmoid(self.Z2)
        return self.A2

    @staticmethod
    def binary_cross_entropy(y_true, y_pred):
        """Mean binary cross-entropy, with clipping for numerical safety."""
        eps = 1e-12
        p = np.clip(y_pred, eps, 1.0 - eps)
        return -np.mean(y_true * np.log(p) +
                        (1.0 - y_true) * np.log(1.0 - p))

    def train(self, X, Y, epochs=30000, print_every=5000):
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
        """Return probabilities and thresholded binary predictions."""
        probabilities = self.forward(X)
        classes = (probabilities >= 0.5).astype(int)
        return probabilities, classes


def main():
    # Each column is one training example: (0,0), (0,1), (1,0), (1,1).
    X = np.array([
        [0.0, 0.0, 1.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
    ])

    # XOR targets in the same sample order.
    Y = np.array([[0.0, 1.0, 1.0, 0.0]])

    network = XORNetwork(learning_rate=1.0, seed=7)
    network.train(X, Y, epochs=30000, print_every=5000)

    probabilities, predictions = network.predict(X)

    print("\nXOR results")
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
