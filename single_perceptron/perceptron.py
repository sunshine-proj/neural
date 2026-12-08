"""
Single perceptron implemented with NumPy.

Trained on the AND logic gate, or on a truth table given with --logic (see
common/logic.py). A single perceptron cannot learn XOR.

Run:
    python perceptron.py
    python perceptron.py --logic ../data/or.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.logic import load_logic  # noqa: E402


class Perceptron:

    def __init__(self, input_size, learning_rate=0.1, max_epochs=1000):
        """
        Create a perceptron with zero weights.

        Purpose: set up before training.

        Args:
            input_size: number of inputs
            learning_rate: update step size
            max_epochs: most passes over the data
        """

        self.input_size = input_size
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs

        # Initialize weights and bias
        self.weights = np.zeros(input_size)
        self.bias = 0.0

        self.errors_per_epoch = []

    # --------------------------------------------------
    # 1. Weighted sum
    # --------------------------------------------------

    def weighted_sum(self, x):
        """
        Compute w . x + b.

        Purpose: first stage of the perceptron.

        Args:
            x: the input values

        Returns:
            The weighted sum.
        """

        return np.dot(self.weights, x) + self.bias

    # --------------------------------------------------
    # 2. Activation function (Binary Step)
    # --------------------------------------------------

    def activation(self, z):
        """
        Binary step function.

        Purpose: turn the weighted sum into a class.

        Args:
            z: weighted sum

        Returns:
            1 if z is positive, else 0.
        """

        return 1 if z > 0 else 0

    # --------------------------------------------------
    # 3. Prediction
    # --------------------------------------------------

    def predict(self, x):
        """
        Classify one input.

        Purpose: use the perceptron.

        Args:
            x: the input values

        Returns:
            The class, 0 or 1.
        """

        z = self.weighted_sum(x)

        return self.activation(z)

    # --------------------------------------------------
    # 4. Training algorithm
    # --------------------------------------------------

    def train(self, X, y):
        """
        Apply the perceptron learning rule.

        Purpose: adjust weights until every sample is classified correctly or
        max_epochs is reached.

        Args:
            X: inputs, shape (samples, inputs)
            y: expected classes
        """

        for epoch in range(self.max_epochs):

            total_errors = 0

            for x, target in zip(X, y):

                # Calculate weighted sum
                z = self.weighted_sum(x)

                # Calculate prediction
                prediction = self.activation(z)

                # Calculate error
                error = target - prediction

                # Update weights
                self.weights += (
                    self.learning_rate * error * x
                )

                # Update bias
                self.bias += self.learning_rate * error

                if error != 0:
                    total_errors += 1

            self.errors_per_epoch.append(total_errors)

            # Stop if all samples are classified correctly
            if total_errors == 0:

                print(f"Training completed at epoch {epoch + 1}")
                break

        else:
            print("Maximum epochs reached.")

        print("Final weights:", self.weights)
        print("Final bias:", self.bias)

    # --------------------------------------------------
    # 5. Evaluation
    # --------------------------------------------------

    def evaluate(self, X, y):
        """
        Print predictions and accuracy.

        Purpose: show what was learned.

        Args:
            X: inputs
            y: expected classes

        Returns:
            Accuracy in percent.
        """

        predictions = np.array([
            self.predict(x) for x in X
        ])

        accuracy = np.mean(predictions == y) * 100

        print("\nEvaluation:")
        print("Expected:  ", y)
        print("Predicted: ", predictions)
        print(f"Accuracy:  {accuracy:.2f}%")

        return accuracy


# ======================================================
# MAIN PROGRAM
# ======================================================

def load_samples():
    """
    Choose the training data from the command line.

    Purpose: use the --logic file, or the built-in AND gate.

    Returns:
        (X, y) integer arrays.
    """

    parser = argparse.ArgumentParser(description="Train a perceptron.")
    parser.add_argument("--logic", type=Path, help="truth table to learn")
    args = parser.parse_args()

    if args.logic:
        X, y = load_logic(args.logic)
        return X.astype(int), y.astype(int)

    # Built-in training data: the AND logic gate
    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ])
    y = np.array([0, 0, 0, 1])
    return X, y


def main():
    """
    Train on a truth table and print the results.

    Purpose: program entry point.
    """

    X, y = load_samples()

    # Create perceptron
    nn = Perceptron(
        input_size=2,
        learning_rate=0.1,
        max_epochs=1000
    )

    # Train neural network
    nn.train(X, y)

    # Evaluate neural network
    nn.evaluate(X, y)

    # Test individual predictions
    print("\nIndividual predictions:")

    for x in X:

        result = nn.predict(x)

        print(f"Input: {x.tolist()} -> Output: {result}")


if __name__ == "__main__":
    main()
