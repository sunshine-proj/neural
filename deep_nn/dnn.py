"""
Deep neural network implemented with NumPy.

An N-4-6-4-M network with ReLU hidden layers and sigmoid outputs, trained
with mini-batch gradient descent on a binary cross-entropy loss.

Without --data, N = 2: output 1 learns XOR and output 2 learns AND (M = 2).
With --logic it learns the truth table in a file (M = 1, see common/logic.py).
With --data (M = 2) it classifies a time series: from the last N changes of the series
(N = --window) it predicts whether the next value will rise (output 1), fall
(output 2) or stay about the same (neither). "About the same" is a change no
larger than the smallest third of the training changes. See
common/timeseries.py for the file format.

The learned parameters and predictions are saved in the results folder (see
common/results.py). --predict runs the model on new data (a truth table or a
time series, matching what it learned), and --load uses saved parameters
instead of training. With --history FILE, training is also recorded for the
viewer (see common/history.py); --history-every N sets the interval in epochs.

Run:
    python dnn.py
    python dnn.py --seed 7
    python dnn.py --logic ../data/or.csv
    python dnn.py --data ../data/timeseries.csv --window 10 --epochs 30
    python dnn.py --history ../results/dnn_history.jsonl
    python dnn.py --load ../results/dnn_py_timeseries_params.txt \\
        --predict ../data/timeseries.csv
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
SERIES_LEARNING_RATE = 0.05
LOGIC_EPOCHS = 10000
DEFAULT_LOGIC_HISTORY_EVERY = 100
DEFAULT_SERIES_HISTORY_EVERY = 1

# Classes of the time-series task; the first two are output indices.
RISE, FALL, FLAT = 0, 1, 2
CLASS_NAMES = ("rise", "fall", "flat")
HIDDEN_SIZES = [4, 6, 4]


def history_rows(values):
    """
    Arrange per-sample values for a history file.

    Purpose: the file holds one entry per sample: a plain number for a network
    with one output, a list of numbers for a network with several.

    Args:
        values: shape (outputs, samples)

    Returns:
        A list with one entry per sample.
    """

    return values.ravel() if len(values) == 1 else values.T


class DeepNeuralNetwork:

    def __init__(self, layer_sizes, learning_rate=0.01):
        """
        Create the network with random weights.

        Purpose: set up a network of any layer sizes.

        Args:
            layer_sizes: neurons per layer, input first
            learning_rate: gradient descent step size
        """

        self.layer_sizes = layer_sizes
        self.learning_rate = learning_rate

        self.num_layers = len(layer_sizes) - 1

        self.weights = []
        self.biases = []

        # Initialize weights using He initialization
        for i in range(self.num_layers):

            n_in = layer_sizes[i]
            n_out = layer_sizes[i + 1]

            W = np.random.randn(n_out, n_in) * np.sqrt(2.0 / n_in)
            B = np.zeros((n_out, 1))

            self.weights.append(W)
            self.biases.append(B)

    # -----------------------------------------
    # Activation functions
    # -----------------------------------------

    def relu(self, z):
        """
        Rectified linear unit.

        Purpose: hidden-layer activation.

        Args:
            z: weighted sums

        Returns:
            Activations with the shape of z.
        """

        return np.maximum(0, z)

    def relu_derivative(self, z):
        """
        Derivative of the ReLU.

        Purpose: carry the error backwards.

        Args:
            z: weighted sums

        Returns:
            Slopes with the shape of z.
        """

        return (z > 0).astype(float)

    def sigmoid(self, z):
        """
        Logistic sigmoid, clipped to avoid overflow.

        Purpose: output-layer activation.

        Args:
            z: weighted sums

        Returns:
            Values between 0 and 1.
        """

        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    # -----------------------------------------
    # Forward propagation
    # -----------------------------------------

    def forward(self, X):
        """
        Forward propagation.

        Purpose: compute the output of every layer.

        Args:
            X: inputs, shape (features, samples)

        Returns:
            (activations, z_values), one entry per layer.
        """

        activations = [X]
        z_values = []

        A = X

        for i in range(self.num_layers):

            Z = self.weights[i] @ A + self.biases[i]

            z_values.append(Z)

            # Hidden layers: ReLU
            if i < self.num_layers - 1:
                A = self.relu(Z)

            # Output layer: Sigmoid
            else:
                A = self.sigmoid(Z)

            activations.append(A)

        return activations, z_values

    # -----------------------------------------
    # Binary cross-entropy loss
    # -----------------------------------------

    def calculate_loss(self, Y_pred, Y_true):
        """
        Binary cross-entropy loss.

        Purpose: measure prediction quality.

        Args:
            Y_pred: network outputs
            Y_true: expected outputs

        Returns:
            The mean loss.
        """

        epsilon = 1e-12

        Y_pred = np.clip(
            Y_pred,
            epsilon,
            1.0 - epsilon
        )

        loss = -np.mean(
            Y_true * np.log(Y_pred)
            +
            (1 - Y_true) * np.log(1 - Y_pred)
        )

        return loss

    # -----------------------------------------
    # Backpropagation
    # -----------------------------------------

    def backward(self, Y, activations, z_values):
        """
        Backpropagation.

        Purpose: compute gradients averaged over the batch.

        Args:
            Y: targets, shape (outputs, samples)
            activations: from forward
            z_values: from forward

        Returns:
            (dW, dB), one gradient per layer.
        """

        batch_size = Y.shape[1]

        dW = [None] * self.num_layers
        dB = [None] * self.num_layers

        # Output layer error
        delta = activations[-1] - Y

        # Calculate gradients backwards
        for i in reversed(range(self.num_layers)):

            dW[i] = (delta @ activations[i].T) / batch_size

            dB[i] = np.mean(
                delta,
                axis=1,
                keepdims=True
            )

            # Propagate error to previous hidden layer
            if i > 0:

                delta = (
                    self.weights[i].T @ delta
                ) * self.relu_derivative(z_values[i - 1])

        return dW, dB

    # -----------------------------------------
    # Update weights and biases
    # -----------------------------------------

    def update_parameters(self, dW, dB):
        """
        Gradient descent step.

        Purpose: change weights and biases to reduce the loss.

        Args:
            dW: weight gradients per layer
            dB: bias gradients per layer
        """

        for i in range(self.num_layers):

            self.weights[i] -= self.learning_rate * dW[i]

            self.biases[i] -= self.learning_rate * dB[i]

    # -----------------------------------------
    # Training
    # -----------------------------------------

    def record_history(self, history, epoch, epochs, X, Y,
                       list_outputs=False):
        """
        Write a snapshot of the network to the history file, if one is due.

        Purpose: let the viewer replay training. The loss and accuracy are
        measured on the training samples with the weights being saved.

        Args:
            history: History to write to; may be disabled
            epoch: number of epochs trained so far
            epochs: number of epochs the run will train
            X: training inputs, shape (features, samples)
            Y: training targets, shape (outputs, samples)
            list_outputs: also save the output for every sample (used for
                truth tables, which have few rows)
        """

        if not history.wanted(epoch, epochs):
            return

        predictions = self.predict(X)
        record = {
            "epoch": epoch,
            "loss": self.calculate_loss(predictions, Y),
            "accuracy": self.evaluate(X, Y),
            # The viewer wants weights[l][i][j] from neuron i to neuron j,
            # which is the transpose of W.
            "weights": [W.T for W in self.weights],
            "biases": [B.ravel() for B in self.biases],
        }
        if list_outputs:
            record["outputs"] = history_rows(predictions)
        history.write(record)

    def train(self, X, Y, epochs=LOGIC_EPOCHS, batch_size=4,
              report_every=500, history=None, list_outputs=False):
        """
        Mini-batch training with progress output.

        Purpose: fit the network to a dataset.

        Args:
            X: inputs, shape (features, samples)
            Y: targets, shape (outputs, samples)
            epochs: passes over the data
            batch_size: samples per update
            report_every: print the loss every this many epochs
            history: History to record training in, or None
            list_outputs: save every sample's output in the history
        """

        history = history or History()
        self.record_history(history, 0, epochs, X, Y, list_outputs)
        samples = X.shape[1]

        for epoch in range(epochs):

            # Shuffle training samples
            indices = np.random.permutation(samples)

            X_shuffled = X[:, indices]
            Y_shuffled = Y[:, indices]

            # Mini-batch training
            for start in range(0, samples, batch_size):

                end = start + batch_size

                X_batch = X_shuffled[:, start:end]
                Y_batch = Y_shuffled[:, start:end]

                # Forward propagation
                activations, z_values = self.forward(X_batch)

                # Backpropagation
                dW, dB = self.backward(
                    Y_batch,
                    activations,
                    z_values
                )

                # Gradient descent
                self.update_parameters(dW, dB)

            self.record_history(history, epoch + 1, epochs, X, Y,
                                list_outputs)

            # Display training progress
            if epoch % report_every == 0:

                activations, _ = self.forward(X)

                loss = self.calculate_loss(
                    activations[-1],
                    Y
                )

                print(
                    f"Epoch: {epoch:5d} | Loss: {loss:.6f}"
                )

        print("Training completed.")

    # -----------------------------------------
    # Prediction
    # -----------------------------------------

    def predict(self, X):
        """
        Compute outputs for new inputs.

        Purpose: use the trained network.

        Args:
            X: inputs, shape (features, samples)

        Returns:
            Output probabilities.
        """

        activations, _ = self.forward(X)

        return activations[-1]

    # -----------------------------------------
    # Evaluation
    # -----------------------------------------

    def evaluate(self, X, Y):
        """
        Fraction of outputs on the correct side of 0.5.

        Purpose: measure classification accuracy.

        Args:
            X: inputs
            Y: expected outputs

        Returns:
            Accuracy between 0 and 1.
        """

        predictions = self.predict(X)

        predicted_classes = (predictions >= 0.5).astype(int)

        accuracy = np.mean(predicted_classes == Y)

        return accuracy


# =================================================
# XOR EXAMPLE
# =================================================

def run_logic(logic_path, history_path, history_every):
    """
    Train on logic data and print the predictions.

    Purpose: the mode used without --data; the built-in data is XOR and AND.

    Args:
        logic_path: truth table file, or None
        history_path: file to record training in, or None
        history_every: epochs between snapshots

    Returns:
        (network, run name).
    """

    if logic_path:
        inputs, targets = load_logic(logic_path)
        X, Y = inputs.T, targets.reshape(1, -1)
    else:
        # Built-in data, one sample per column.
        # Output 1 = XOR, output 2 = AND
        X = np.array([
            [0, 0, 1, 1],
            [0, 1, 0, 1]
        ], dtype=float)

        Y = np.array([
            [0, 1, 1, 0],
            [0, 0, 0, 1]
        ], dtype=float)

    # Architecture: 2 -> 4 -> 6 -> 4 -> number of outputs
    network = DeepNeuralNetwork(
        layer_sizes=[2, 4, 6, 4, len(Y)],
        learning_rate=0.01
    )

    # Train network

    history = History(history_path, history_every)
    history.write_header(
        network="dnn", language="py", task="logic", activation="relu",
        epochs=LOGIC_EPOCHS, layers=network.layer_sizes,
        inputs=X.T, targets=history_rows(Y),
    )
    network.train(
        X,
        Y,
        epochs=LOGIC_EPOCHS,
        batch_size=4,
        history=history,
        list_outputs=True
    )
    history.close()

    # Evaluate network

    accuracy = network.evaluate(X, Y)

    print("\nAccuracy:", accuracy * 100, "%")

    # Display predictions

    predictions = network.predict(X)

    print("\nPredictions:")

    for i in range(X.shape[1]):

        print(
            f"Input: {X[:, i]} | "
            f"Expected: {Y[:, i]} | "
            f"Predicted: {predictions[:, i].round(4)} | "
            f"Class: {(predictions[:, i] >= 0.5).astype(int)}"
        )

    run = results.run_name("dnn", logic_path or "xor_and")
    print()
    save_params(network, run)
    classify_logic(network, X, Y.T, run)
    return network, run


# =================================================
# TIME-SERIES CLASSIFICATION
# =================================================

def to_classes(outputs):
    """
    Turn pairs of outputs (or targets) into classes.

    Purpose: decide between rise, fall and flat.

    Args:
        outputs: shape (2, samples), probability of rising and falling

    Returns:
        Array of RISE, FALL or FLAT per sample.
    """

    classes = np.where(outputs[RISE] >= outputs[FALL], RISE, FALL)
    classes[np.all(outputs < 0.5, axis=0)] = FLAT
    return classes


def run_series(args):
    """
    Classify the next movement of a time series.

    Purpose: the --data mode: train, then report test accuracy against always
    guessing the most common training class.

    Args:
        args: parsed command-line options

    Returns:
        (network, run name, series settings); see save_params.
    """

    inputs, next_changes, train_count, scale = load_change_windows(
        args.data, args.window, args.train_ratio
    )
    sizes = np.sort(np.abs(next_changes[:train_count]))
    threshold = sizes[train_count // 3]

    # The network expects one sample per column.
    X = inputs.T
    Y = np.stack(
        [next_changes > threshold, next_changes < -threshold]
    ).astype(float)
    print(
        f"Data: {args.data} | {train_count} training, "
        f"{len(inputs) - train_count} test samples"
    )

    network = DeepNeuralNetwork(
        layer_sizes=[args.window, 4, 6, 4, 2],
        learning_rate=SERIES_LEARNING_RATE
    )
    history = History(
        args.history, args.history_every or DEFAULT_SERIES_HISTORY_EVERY
    )
    history.write_header(
        network="dnn", language="py", task="series", activation="relu",
        epochs=args.epochs, layers=network.layer_sizes,
    )
    network.train(
        X[:, :train_count],
        Y[:, :train_count],
        epochs=args.epochs,
        batch_size=SERIES_BATCH_SIZE,
        report_every=5,
        history=history
    )
    history.close()

    actual = to_classes(Y[:, train_count:])
    predicted = to_classes(network.predict(X[:, train_count:]))
    common = np.bincount(to_classes(Y[:, :train_count]), minlength=3).argmax()

    print(
        f"\nTest accuracy (rise / fall / flat): "
        f"{np.mean(predicted == actual):.2%} "
        f"(always '{CLASS_NAMES[common]}': {np.mean(actual == common):.2%})"
    )

    series = (scale, threshold)
    run = results.run_name("dnn", args.data)
    print()
    save_params(network, run, series)
    save_series_predictions(
        network, inputs, next_changes, threshold, train_count,
        results.predictions_path(run)
    )
    return network, run, series


# =================================================
# SAVING, LOADING AND PREDICTING
# =================================================

def save_params(network, run, series=None):
    """
    Save the settings, weights and biases.

    Purpose: let a later run use the model with --load.

    Args:
        network: trained network
        run: name of the run
        series: (scale of the changes, flat threshold) for a time-series
            classifier, or None for logic gates
    """

    entries = {
        "network": "dnn",
        "task": "logic" if series is None else "series",
        "outputs": network.layer_sizes[-1],
    }
    if series is not None:
        entries["window"] = network.layer_sizes[0]
        entries["scale"], entries["threshold"] = series
    for i, (W, B) in enumerate(
        zip(network.weights, network.biases), start=1
    ):
        entries[f"weights{i}"] = W
        entries[f"biases{i}"] = B
    results.save_params(run, entries)


def load_params(path):
    """
    Load a network saved by save_params.

    Purpose: the --load option.

    Args:
        path: parameter file

    Returns:
        (network, series), with series as in save_params.
    """

    params = results.Params(path)
    params.text("network", ["dnn"])
    is_series = params.text("task", ["logic", "series"]) == "series"
    outputs = int(params.number("outputs", 2 if is_series else 1, 2))

    inputs, series = 2, None
    if is_series:
        inputs = int(params.number("window", 1, MAX_WINDOW))
        series = (params.number("scale", 1e-300),
                  params.number("threshold", 0))

    network = DeepNeuralNetwork([inputs, *HIDDEN_SIZES, outputs])
    for i in range(network.num_layers):
        network.weights[i] = params.array(
            f"weights{i + 1}", network.weights[i].shape
        )
        network.biases[i] = params.array(
            f"biases{i + 1}", network.biases[i].shape
        )
    return network, series


def classify_logic(network, X, targets, run, data=None):
    """
    Classify logic samples and save the results.

    Purpose: used for the training data and for --predict data.

    Args:
        network: trained network
        X: inputs, shape (2, samples)
        targets: shape (samples, outputs), or None
        run: name of the run
        data: the --predict file, or None for the training data
    """

    probabilities = network.predict(X).T
    classes = (probabilities >= 0.5).astype(int)

    save_predictions(
        results.predictions_path(run, data),
        X.T, probabilities, classes, targets
    )
    if data:
        print_accuracy(classes, targets)


def save_series_predictions(network, inputs, next_changes, threshold, first,
                            path):
    """
    Classify time-series windows and save the results.

    Purpose: used for the test samples and for --predict data. The index
    column is the position in the data file of the predicted value.

    Args:
        network: trained network
        inputs: windows of the data file, shape (samples, window)
        next_changes: known next changes; may be shorter than inputs
        threshold: largest change that counts as flat
        first: first sample to classify
        path: CSV file to write
    """

    window = inputs.shape[1]
    probabilities = network.predict(inputs[first:].T)
    predicted = to_classes(probabilities)
    known = next_changes[first:]
    actual = to_classes(
        np.stack([known > threshold, known < -threshold]).astype(float)
    )

    rows = []
    for i, (p_rise, p_fall) in enumerate(probabilities.T):
        rows.append([
            first + i + window + 1,
            CLASS_NAMES[actual[i]] if i < len(actual) else "",
            CLASS_NAMES[predicted[i]],
            f"{p_rise:.6f}",
            f"{p_fall:.6f}",
        ])
    results.save_csv(
        path, ["index", "real_class", "predicted_class", "p_rise", "p_fall"],
        rows
    )

    # A last sample without a label is the forecast beyond the data.
    if len(actual) < len(predicted):
        if len(actual):
            print(f"Accuracy on {len(actual)} samples: "
                  f"{np.mean(predicted[:len(actual)] == actual):.2%}")
        print(f"Next value after the data: {CLASS_NAMES[predicted[-1]]}")


def run_prediction(network, series, data, run):
    """
    Run a trained network on a new data set.

    Purpose: the --predict option.

    Args:
        network: trained network
        series: as in save_params
        data: new data file
        run: name of the run
    """

    if series is None:
        X, targets = load_new_samples(data, network.layer_sizes[-1])
        classify_logic(network, X.T, targets, run, data)
        return

    scale, threshold = series
    inputs, next_changes = load_new_change_windows(
        data, network.layer_sizes[0], scale
    )
    save_series_predictions(
        network, inputs, next_changes, threshold, 0,
        results.predictions_path(run, data)
    )


def parse_arguments():
    """
    Read the command-line options.

    Purpose: validate them and fill in defaults.

    Returns:
        The parsed options.
    """

    parser = argparse.ArgumentParser(
        description="Deep network: XOR/AND or time-series classifier."
    )
    parser.add_argument("--seed", type=int, default=42)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data", type=Path, help="CSV time series")
    source.add_argument("--logic", type=Path, help="truth table to learn")
    parser.add_argument("--window", type=positive_int)
    parser.add_argument("--epochs", type=positive_int)
    parser.add_argument("--train-ratio", type=float)
    add_history_options(parser)
    add_model_options(parser)
    args = parser.parse_args()
    check_load_options(parser, args)
    check_history_options(parser, args)

    series_options = (args.window, args.epochs, args.train_ratio)
    if not args.data and any(value is not None for value in series_options):
        parser.error("--window, --epochs and --train-ratio need --data")

    args.window = args.window or DEFAULT_WINDOW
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
    np.random.seed(args.seed)

    series = None
    if args.load:
        network, series = load_params(args.load)
        run = results.loaded_run_name(args.load)
    elif args.data:
        network, run, series = run_series(args)
    else:
        network, run = run_logic(
            args.logic, args.history,
            args.history_every or DEFAULT_LOGIC_HISTORY_EVERY
        )

    if args.predict:
        run_prediction(network, series, args.predict, run)


if __name__ == "__main__":
    main()
