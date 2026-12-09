"""
Single perceptron implemented with NumPy.

Trained on the AND logic gate, or on a truth table given with --logic (see
common/logic.py). A single perceptron cannot learn XOR.

The learned parameters and predictions are saved in the results folder (see
common/results.py). --predict runs the model on new data, and --load uses
saved parameters instead of training. With --history FILE, training is also
recorded for the viewer (see common/history.py); --history-every N sets the
interval in epochs.

Run:
    python perceptron.py
    python perceptron.py --logic ../data/or.csv --predict ../data/or_test.csv
    python perceptron.py --history ../results/perceptron_history.jsonl
    python perceptron.py --load ../results/perceptron_py_or_params.txt \\
        --predict ../data/or_test.csv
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

MAX_EPOCHS = 1000
# Training usually stops within a few epochs, so every epoch is recorded.
DEFAULT_HISTORY_EVERY = 1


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

    def record_history(self, history, epoch, epochs, X, y):
        """
        Write a snapshot of the perceptron to the history file, if one is due.

        Purpose: let the viewer replay training. The perceptron has no smooth
        loss, so the loss is the mean squared error of its 0/1 answers, which
        is the fraction of samples it gets wrong.

        Args:
            history: History to write to; may be disabled
            epoch: number of epochs trained so far
            epochs: epoch after which training ends; max_epochs unless
                training stopped early, so the last epoch is always recorded
            X: training inputs, shape (samples, inputs)
            y: expected classes
        """

        if not history.wanted(epoch, epochs):
            return

        outputs = np.array([self.predict(x) for x in X])
        history.write({
            "epoch": epoch,
            "loss": np.mean((outputs - y) ** 2),
            "accuracy": np.mean(outputs == y),
            "weights": [self.weights.reshape(-1, 1)],
            "biases": [[self.bias]],
            "outputs": outputs,
        })

    def train(self, X, y, history=None):
        """
        Apply the perceptron learning rule.

        Purpose: adjust weights until every sample is classified correctly or
        max_epochs is reached.

        Args:
            X: inputs, shape (samples, inputs)
            y: expected classes
            history: History to record training in, or None
        """

        history = history or History()
        self.record_history(history, 0, self.max_epochs, X, y)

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

                self.record_history(history, epoch + 1, epoch + 1, X, y)

                print(f"Training completed at epoch {epoch + 1}")
                break

            self.record_history(history, epoch + 1, self.max_epochs, X, y)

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

def save_params(nn, run):
    """
    Save the weights and bias.

    Purpose: let a later run use the model with --load.

    Args:
        nn: trained perceptron
        run: name of the run
    """

    results.save_params(run, {
        "network": "perceptron",
        "weights": nn.weights,
        "bias": nn.bias,
    })


def load_params(nn, path):
    """
    Load the weights and bias saved by save_params.

    Purpose: the --load option.

    Args:
        nn: perceptron that receives them
        path: parameter file
    """

    params = results.Params(path)
    params.text("network", ["perceptron"])
    nn.weights = params.array("weights", (nn.input_size,))
    nn.bias = params.number("bias")


def classify(nn, X, targets, run, data=None):
    """
    Classify samples and save the results.

    Purpose: used for the training table and for --predict data.

    Args:
        nn: trained perceptron
        X: inputs, shape (rows, 2)
        targets: shape (rows, 1), or None
        run: name of the run
        data: the --predict file, or None for the training table
    """

    sums = np.array([[nn.weighted_sum(x)] for x in X])
    classes = np.array([[nn.predict(x)] for x in X])

    save_predictions(
        results.predictions_path(run, data), X, sums, classes, targets
    )
    if data:
        print_accuracy(classes, targets)


def run_training(nn, logic_path, history_path, history_every):
    """
    Train on a truth table, report and save the results.

    Purpose: the mode used without --load.

    Args:
        nn: perceptron to train
        logic_path: truth table file, or None for the built-in AND gate
        history_path: file to record training in, or None
        history_every: epochs between snapshots

    Returns:
        The name of the run.
    """

    if logic_path:
        X, y = load_logic(logic_path)
        X, y = X.astype(int), y.astype(int)
    else:
        # Built-in training data: the AND logic gate
        X = np.array([
            [0, 0],
            [0, 1],
            [1, 0],
            [1, 1]
        ])
        y = np.array([0, 0, 0, 1])

    # Train neural network
    history = History(history_path, history_every)
    history.write_header(
        network="perceptron", language="py", task="logic", activation="step",
        epochs=nn.max_epochs, layers=[nn.input_size, 1], inputs=X, targets=y,
    )
    nn.train(X, y, history=history)
    history.close()

    # Evaluate neural network
    nn.evaluate(X, y)

    # Test individual predictions
    print("\nIndividual predictions:")

    for x in X:

        result = nn.predict(x)

        print(f"Input: {x.tolist()} -> Output: {result}")

    run = results.run_name("perceptron", logic_path or "and")
    print()
    save_params(nn, run)
    classify(nn, X, y.reshape(-1, 1), run)
    return run


def parse_arguments():
    """
    Read the command-line options.

    Purpose: choose between training and loading.

    Returns:
        The parsed options.
    """

    parser = argparse.ArgumentParser(description="Train a perceptron.")
    parser.add_argument("--logic", type=Path, help="truth table to learn")
    add_history_options(parser)
    add_model_options(parser)
    args = parser.parse_args()
    check_load_options(parser, args)
    check_history_options(parser, args)
    return args


def main():
    """
    Train or load a perceptron, then classify new data if asked.

    Purpose: program entry point.
    """

    args = parse_arguments()

    # Create perceptron
    nn = Perceptron(
        input_size=2,
        learning_rate=0.1,
        max_epochs=MAX_EPOCHS
    )

    if args.load:
        load_params(nn, args.load)
        run = results.loaded_run_name(args.load)
    else:
        run = run_training(
            nn, args.logic, args.history,
            args.history_every or DEFAULT_HISTORY_EVERY
        )

    if args.predict:
        X, targets = load_new_samples(args.predict, 1)
        classify(nn, X, targets, run, args.predict)


if __name__ == "__main__":
    main()
