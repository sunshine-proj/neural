"""
Multilayer perceptron implemented with NumPy.

An N-4-3-1 network trained with gradient descent and a mean squared error
loss. Without --data it learns XOR, or a truth table given with --logic (see
common/logic.py). With --data it classifies a time series:
from the last N changes of the series (N = --window) it predicts whether the
next value will rise, or with --ahead K whether the value K steps ahead will be
higher than the last one. See common/timeseries.py for the file format.

The learned parameters and predictions are saved in the results folder (see
common/results.py). --predict runs the model on new data (a truth table or a
time series, matching what it learned), and --load uses saved parameters
instead of training. With --history FILE, training is also recorded for the
viewer (see common/history.py); --history-every N sets the interval in epochs.

Run:
    python mlp.py
    python mlp.py --activation tanh --seed 7
    python mlp.py --logic ../data/or.csv
    python mlp.py --data ../data/timeseries.csv --window 10 --epochs 30
    python mlp.py --data ../data/timeseries.csv --ahead 10
    python mlp.py --activation tanh --history ../results/mlp_history.jsonl
    python mlp.py --load ../results/mlp_py_timeseries_params.txt \\
        --predict ../data/timeseries.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import results  # noqa: E402
from common.cli import (  # noqa: E402
    MAX_AHEAD,
    add_ahead_option,
    add_history_options,
    add_model_options,
    check_history_options,
    check_load_options,
    positive_int,
)
from common.history import History  # noqa: E402
from common.logic import (  # noqa: E402
    load_logic,
    load_new_samples,
    print_accuracy,
    save_predictions,
)
from common.timeseries import (  # noqa: E402
    load_change_windows,
    load_new_change_windows,
)

DEFAULT_WINDOW = 10
MAX_WINDOW = 64
DEFAULT_SERIES_EPOCHS = 30
DEFAULT_TRAIN_RATIO = 0.9
SERIES_BATCH_SIZE = 32
DEFAULT_LOGIC_HISTORY_EVERY = 100
DEFAULT_SERIES_HISTORY_EVERY = 1
LOGIC_EPOCHS = 10000
ACTIVATIONS = ["relu", "sigmoid", "tanh"]
HIDDEN_SIZES = [4, 3]
CLASS_NAMES = ("no rise", "rise")


class MLP:

    def __init__(
        self,
        layers,
        learning_rate=0.1,
        activation="relu"
    ):
        """
        Create the network with random weights.

        Purpose: set up a network of any layer sizes.

        Args:
            layers: neurons per layer, input first
            learning_rate: gradient descent step size
            activation: 'relu', 'sigmoid' or 'tanh' for hidden layers
        """

        self.layers = layers
        self.learning_rate = learning_rate
        self.activation = activation

        self.weights = []
        self.biases = []

        # Initialize weights and biases
        for i in range(len(layers) - 1):

            n_in = layers[i]
            n_out = layers[i + 1]

            # He initialization for ReLU
            if activation == "relu":
                scale = np.sqrt(2.0 / n_in)
            else:
                scale = np.sqrt(1.0 / n_in)

            W = np.random.randn(n_in, n_out) * scale
            b = np.zeros((1, n_out))

            self.weights.append(W)
            self.biases.append(b)

    # ------------------------------------------------
    # Activation functions
    # ------------------------------------------------

    def activate(self, z):
        """
        Apply the hidden-layer activation.

        Purpose: add the non-linearity between layers.

        Args:
            z: weighted sums

        Returns:
            Activations with the shape of z.
        """

        if self.activation == "relu":
            return np.maximum(0, z)

        elif self.activation == "sigmoid":
            return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

        elif self.activation == "tanh":
            return np.tanh(z)

        return z

    def activate_derivative(self, z):
        """
        Derivative of the hidden-layer activation.

        Purpose: carry the error backwards through hidden layers.

        Args:
            z: weighted sums

        Returns:
            Slopes with the shape of z.
        """

        if self.activation == "relu":
            return (z > 0).astype(float)

        elif self.activation == "sigmoid":
            s = self.activate(z)
            return s * (1 - s)

        elif self.activation == "tanh":
            return 1 - np.tanh(z) ** 2

        return np.ones_like(z)

    # ------------------------------------------------
    # Forward propagation
    # ------------------------------------------------

    def forward(self, X):
        """
        Forward propagation.

        Purpose: compute outputs and remember values for backward.

        Args:
            X: inputs, shape (samples, features)

        Returns:
            Output probabilities, shape (samples, outputs).
        """

        self.activations = [X]
        self.z_values = []

        a = X

        for i in range(len(self.weights)):

            z = np.dot(a, self.weights[i]) + self.biases[i]

            self.z_values.append(z)

            # Hidden layers use selected activation
            # Output layer uses sigmoid
            if i == len(self.weights) - 1:
                a = 1 / (1 + np.exp(-np.clip(z, -500, 500)))
            else:
                a = self.activate(z)

            self.activations.append(a)

        return a

    # ------------------------------------------------
    # Loss function
    # ------------------------------------------------

    def loss(self, y_true, y_pred):
        """
        Mean squared error.

        Purpose: measure prediction quality.

        Args:
            y_true: expected outputs
            y_pred: network outputs

        Returns:
            The scalar loss.
        """

        return np.mean((y_true - y_pred) ** 2)

    # ------------------------------------------------
    # Backpropagation
    # ------------------------------------------------

    def backward(self, y):
        """
        Backpropagation and gradient descent update.

        Purpose: learn from the latest forward pass.

        Args:
            y: expected outputs, shape (samples, outputs)
        """

        m = y.shape[0]

        gradients_w = [None] * len(self.weights)
        gradients_b = [None] * len(self.biases)

        # Output layer gradient
        y_pred = self.activations[-1]

        delta = (2 / m) * (y_pred - y)

        # Derivative of sigmoid output
        delta *= y_pred * (1 - y_pred)

        # Backpropagate through layers
        for i in reversed(range(len(self.weights))):

            gradients_w[i] = np.dot(
                self.activations[i].T,
                delta
            )

            gradients_b[i] = np.sum(
                delta,
                axis=0,
                keepdims=True
            )

            if i > 0:

                delta = np.dot(
                    delta,
                    self.weights[i].T
                )

                delta *= self.activate_derivative(
                    self.z_values[i - 1]
                )

        # Update weights and biases
        for i in range(len(self.weights)):

            self.weights[i] -= (
                self.learning_rate * gradients_w[i]
            )

            self.biases[i] -= (
                self.learning_rate * gradients_b[i]
            )

    # ------------------------------------------------
    # Training
    # ------------------------------------------------

    def record_history(self, history, epoch, epochs, X, y,
                       list_outputs=False):
        """
        Write a snapshot of the network to the history file, if one is due.

        Purpose: let the viewer replay training. The loss and accuracy are
        measured on the training samples with the weights being saved.

        Args:
            history: History to write to; may be disabled
            epoch: number of epochs trained so far
            epochs: number of epochs the run will train
            X: training inputs, shape (samples, features)
            y: training targets, shape (samples, 1)
            list_outputs: also save the output for every sample (used for
                truth tables, which have few rows)
        """

        if not history.wanted(epoch, epochs):
            return

        prediction = self.forward(X)
        record = {
            "epoch": epoch,
            "loss": self.loss(y, prediction),
            "accuracy": np.mean((prediction >= 0.5) == (y >= 0.5)),
            "weights": self.weights,
            "biases": [b.ravel() for b in self.biases],
        }
        if list_outputs:
            record["outputs"] = prediction.ravel()
        history.write(record)

    def train(self, X, y, epochs=10000, batch_size=None,
              report_every=1000, history=None, list_outputs=False):
        """
        Train the network and print progress.

        Purpose: fit the network to a dataset.

        Args:
            X: inputs, shape (samples, features)
            y: targets, shape (samples, outputs)
            epochs: passes over the data
            batch_size: samples per update, or None for the full batch
            report_every: print the loss every this many epochs
            history: History to record training in, or None
            list_outputs: save every sample's output in the history
        """

        history = history or History()
        self.record_history(history, 0, epochs, X, y, list_outputs)

        for epoch in range(epochs):

            # Full batch keeps the sample order; mini-batches are shuffled.
            if batch_size is None:
                batches = [slice(None)]
            else:
                order = np.random.permutation(len(X))
                batches = [
                    order[start:start + batch_size]
                    for start in range(0, len(X), batch_size)
                ]

            total_error = 0.0

            for batch in batches:

                # Forward propagation
                prediction = self.forward(X[batch])

                # Calculate error
                total_error += (
                    self.loss(y[batch], prediction) * len(prediction)
                )

                # Backpropagation
                self.backward(y[batch])

            error = total_error / len(X)

            self.record_history(
                history, epoch + 1, epochs, X, y, list_outputs
            )

            if epoch % report_every == 0:

                print(
                    f"Epoch: {epoch:5d} | "
                    f"Loss: {error:.6f}"
                )

    # ------------------------------------------------
    # Prediction
    # ------------------------------------------------

    def predict(self, X):
        """
        Compute outputs for new inputs.

        Purpose: use the trained network.

        Args:
            X: inputs, shape (samples, features)

        Returns:
            Output probabilities.
        """

        return self.forward(X)


# ====================================================
# XOR EXAMPLE
# ====================================================

def run_logic(activation, logic_path, history_path, history_every):
    """
    Train on a truth table and print the predictions.

    Purpose: the mode used without --data; the built-in table is XOR.

    Args:
        activation: hidden-layer activation name
        logic_path: truth table file, or None
        history_path: file to record training in, or None
        history_every: epochs between snapshots, or None for the default

    Returns:
        (network, run name).
    """

    if logic_path:
        X, targets = load_logic(logic_path)
        y = targets.reshape(-1, 1)
    else:
        # Built-in training data: the XOR logic gate
        X = np.array([
            [0, 0],
            [0, 1],
            [1, 0],
            [1, 1]
        ], dtype=float)
        y = np.array([
            [0],
            [1],
            [1],
            [0]
        ], dtype=float)

    # Create neural network
    #
    # 2 inputs
    # 4 neurons in hidden layer 1
    # 3 neurons in hidden layer 2
    # 1 output

    nn = MLP(
        layers=[2, 4, 3, 1],
        learning_rate=0.1,
        activation=activation
    )

    # Train network
    history = History(history_path, history_every)
    history.write_header(
        network="mlp", language="py", task="logic", activation=activation,
        epochs=LOGIC_EPOCHS, layers=nn.layers, inputs=X,
        targets=y.ravel(),
    )
    nn.train(
        X,
        y,
        epochs=LOGIC_EPOCHS,
        history=history,
        list_outputs=True
    )
    history.close()

    # Test predictions
    print("\nPredictions:")

    predictions = nn.predict(X)

    for i in range(len(X)):

        print(
            f"Input: {X[i]} "
            f"Expected: {y[i][0]} "
            f"Predicted: {predictions[i][0]:.4f}"
        )

    # Classification
    print("\nClassification:")

    print((predictions >= 0.5).astype(int))

    run = results.run_name("mlp", logic_path or "xor")
    print()
    save_params(nn, run)
    classify_logic(nn, X, y, run)
    return nn, run


# ====================================================
# TIME-SERIES CLASSIFICATION
# ====================================================

def run_series(args):
    """
    Classify the next movement of a time series.

    Purpose: the --data mode: train, then report test accuracy against always
    guessing the most common training class.

    Args:
        args: parsed command-line options

    Returns:
        (network, run name, settings); see save_params.
    """

    inputs, next_changes, train_count, scale = load_change_windows(
        args.data, args.window, args.train_ratio, args.ahead
    )
    targets = (next_changes > 0).astype(float).reshape(-1, 1)
    print(
        f"Data: {args.data} | {train_count} training, "
        f"{len(inputs) - train_count} test samples"
    )

    nn = MLP(
        layers=[args.window, 4, 3, 1],
        learning_rate=0.1,
        activation=args.activation
    )
    history = History(
        args.history, args.history_every or DEFAULT_SERIES_HISTORY_EVERY
    )
    history.write_header(
        network="mlp", language="py", task="series",
        activation=args.activation, epochs=args.epochs, layers=nn.layers,
    )
    nn.train(
        inputs[:train_count],
        targets[:train_count],
        epochs=args.epochs,
        batch_size=SERIES_BATCH_SIZE,
        report_every=5,
        history=history
    )
    history.close()

    actual = targets[train_count:] > 0.5
    predicted = nn.predict(inputs[train_count:]) >= 0.5
    common = targets[:train_count].mean() >= 0.5

    print(
        f"\nTest accuracy (rise / no rise): "
        f"{np.mean(predicted == actual):.2%} "
        f"(always '{'rise' if common else 'no rise'}': "
        f"{np.mean(actual == common):.2%})"
    )

    run = results.run_name("mlp", args.data)
    print()
    settings = {"scale": scale, "ahead": args.ahead}
    save_params(nn, run, settings)
    save_series_predictions(
        nn, inputs, next_changes, args.ahead, train_count,
        results.predictions_path(run)
    )
    return nn, run, settings


# ====================================================
# SAVING, LOADING AND PREDICTING
# ====================================================

def save_params(nn, run, settings=None):
    """
    Save the settings, weights and biases.

    Purpose: let a later run use the model with --load.

    Args:
        nn: trained network
        run: name of the run
        settings: for a time-series classifier a dict with scale, the
            divisor of the changes, and ahead, the steps ahead of the value
            it classifies; None for a logic gate
    """

    entries = {
        "network": "mlp",
        "activation": nn.activation,
        "task": "series" if settings else "logic",
    }
    if settings:
        entries["window"] = nn.layers[0]
        entries["scale"] = settings["scale"]
    for i, (W, b) in enumerate(zip(nn.weights, nn.biases), start=1):
        entries[f"weights{i}"] = W
        entries[f"biases{i}"] = b
    if settings:
        # Last, because the C version reads older files without it.
        entries["ahead"] = settings["ahead"]
    results.save_params(run, entries)


def load_params(path):
    """
    Load a network saved by save_params.

    Purpose: the --load option.

    Args:
        path: parameter file

    Returns:
        (network, settings), with settings as in save_params.
    """

    params = results.Params(path)
    params.text("network", ["mlp"])
    activation = params.text("activation", ACTIVATIONS)

    inputs, settings = 2, None
    if params.text("task", ["logic", "series"]) == "series":
        inputs = int(params.number("window", 1, MAX_WINDOW))
        settings = {
            "scale": params.number("scale", 1e-300),
            "ahead": int(params.number("ahead", 1, MAX_AHEAD, missing=1)),
        }

    nn = MLP(layers=[inputs, *HIDDEN_SIZES, 1], activation=activation)
    for i in range(len(nn.weights)):
        nn.weights[i] = params.array(f"weights{i + 1}", nn.weights[i].shape)
        nn.biases[i] = params.array(f"biases{i + 1}", nn.biases[i].shape)
    return nn, settings


def classify_logic(nn, X, targets, run, data=None):
    """
    Classify logic samples and save the results.

    Purpose: used for the training table and for --predict data.

    Args:
        nn: trained network
        X: inputs, shape (samples, 2)
        targets: shape (samples, 1), or None
        run: name of the run
        data: the --predict file, or None for the training table
    """

    probabilities = nn.predict(X)
    classes = (probabilities >= 0.5).astype(int)

    save_predictions(
        results.predictions_path(run, data),
        X, probabilities, classes, targets
    )
    if data:
        print_accuracy(classes, targets)


def save_series_predictions(nn, inputs, next_changes, ahead, first, path):
    """
    Classify time-series windows and save the results.

    Purpose: used for the test samples and for --predict data. The index
    column is the position in the data file of the predicted value.

    Args:
        nn: trained network
        inputs: windows of the data file, shape (samples, window)
        next_changes: known next changes; may be shorter than inputs
        ahead: steps from the end of a window to the value classified
        first: first sample to classify
        path: CSV file to write
    """

    window = inputs.shape[1]
    probabilities = nn.predict(inputs[first:])[:, 0]
    predicted = (probabilities >= 0.5).astype(int)
    actual = (next_changes[first:] > 0).astype(int)

    rows = []
    for i, probability in enumerate(probabilities):
        rows.append([
            first + i + window + ahead,
            CLASS_NAMES[actual[i]] if i < len(actual) else "",
            CLASS_NAMES[predicted[i]],
            f"{probability:.6f}",
        ])
    results.save_csv(
        path, ["index", "real_class", "predicted_class", "probability"],
        rows
    )

    # The last samples have no label; the very last looks furthest ahead.
    if len(actual) < len(predicted):
        if len(actual):
            print(f"Accuracy on {len(actual)} samples: "
                  f"{np.mean(predicted[:len(actual)] == actual):.2%}")
        where = "Next value" if ahead == 1 else f"Value {ahead} steps"
        print(f"{where} after the data: {CLASS_NAMES[predicted[-1]]}")


def run_prediction(nn, settings, data, run):
    """
    Run a trained network on a new data set.

    Purpose: the --predict option.

    Args:
        nn: trained network
        settings: as in save_params
        data: new data file
        run: name of the run
    """

    if not settings:
        X, targets = load_new_samples(data, 1)
        classify_logic(nn, X, targets, run, data)
        return

    ahead = settings["ahead"]
    inputs, next_changes = load_new_change_windows(
        data, nn.layers[0], settings["scale"], ahead
    )
    save_series_predictions(
        nn, inputs, next_changes, ahead, 0, results.predictions_path(run, data)
    )


def parse_arguments():
    """
    Read the command-line options.

    Purpose: validate them and fill in defaults.

    Returns:
        The parsed options.
    """

    parser = argparse.ArgumentParser(
        description="Multilayer perceptron: XOR or time-series classifier."
    )
    parser.add_argument(
        "--activation", choices=ACTIVATIONS, default="relu"
    )
    parser.add_argument(
        "--seed", type=int,
        help="random seed (default: random for XOR, 42 with --data)"
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data", type=Path, help="CSV time series")
    source.add_argument("--logic", type=Path, help="truth table to learn")
    parser.add_argument("--window", type=positive_int)
    add_ahead_option(parser)
    parser.add_argument("--epochs", type=positive_int)
    parser.add_argument("--train-ratio", type=float)
    add_history_options(parser)
    add_model_options(parser)
    args = parser.parse_args()
    check_load_options(parser, args)
    check_history_options(parser, args)

    series_options = (args.window, args.ahead, args.epochs, args.train_ratio)
    if not args.data and any(value is not None for value in series_options):
        parser.error("--window, --ahead, --epochs and --train-ratio need "
                     "--data")

    args.window = args.window or DEFAULT_WINDOW
    args.ahead = args.ahead or 1
    args.epochs = args.epochs or DEFAULT_SERIES_EPOCHS
    if args.train_ratio is None:
        args.train_ratio = DEFAULT_TRAIN_RATIO
    if args.window > MAX_WINDOW:
        parser.error(f"--window must be at most {MAX_WINDOW}")
    return args


def main():
    """
    Train or load a network, then classify new data if asked.

    Purpose: program entry point.
    """

    args = parse_arguments()
    seed = args.seed
    if seed is None and args.data:
        seed = 42
    np.random.seed(seed)

    settings = None
    if args.load:
        nn, settings = load_params(args.load)
        run = results.loaded_run_name(args.load)
    elif args.data:
        nn, run, settings = run_series(args)
    else:
        nn, run = run_logic(
            args.activation, args.logic, args.history,
            args.history_every or DEFAULT_LOGIC_HISTORY_EVERY
        )

    if args.predict:
        run_prediction(nn, settings, args.predict, run)


if __name__ == "__main__":
    main()
