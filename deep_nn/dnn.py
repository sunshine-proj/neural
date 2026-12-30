"""
Deep neural network implemented with NumPy.

An N-4-6-4-M network with ReLU hidden layers and sigmoid outputs, trained
with mini-batch gradient descent on a binary cross-entropy loss.

Without --data, N = 2: output 1 learns XOR and output 2 learns AND (M = 2).
With --logic it learns the truth table in a file (M = 1, see common/logic.py).
With --data (M = 2) it classifies a time series: from the last N changes of
the series (N = --window) it predicts whether the next value will rise
(output 1), fall (output 2) or stay about the same (neither). "About the same"
is a change no larger than the smallest third of the training changes. With
--ahead K it does so for the value K steps ahead instead of the next one. See
common/timeseries.py for the file format.

With --data and --forecast K the network predicts values instead of classes:
one linear output (M = 1), trained on a squared-error loss, gives the size of
the next change, which is added to the last value. It then continues the
series by K values, each predicted from the ones before.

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
    python dnn.py --data ../data/timeseries.csv --ahead 10
    python dnn.py --data ../data/timeseries.csv --forecast 50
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
    MAX_AHEAD,
    add_ahead_option,
    add_forecast_option,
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
    load_new_series,
    load_series,
    save_forecast,
    save_series_predictions as save_value_predictions,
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

# What a network was trained to do, as written in its parameter file.
LOGIC, CLASSES, VALUES = "logic", "series", "values"

# Mean and std that leave values unchanged: the network scales changes
# itself, so the shared functions receive values in the units of the data.
UNSCALED = (0.0, 1.0)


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

    def __init__(self, layer_sizes, learning_rate=0.01,
                 linear_output=False):
        """
        Create the network with random weights.

        Purpose: set up a network of any layer sizes.

        Args:
            layer_sizes: neurons per layer, input first
            learning_rate: gradient descent step size
            linear_output: True to predict values (linear outputs, squared
                error), False to predict probabilities (sigmoid outputs,
                cross-entropy)
        """

        self.layer_sizes = layer_sizes
        self.learning_rate = learning_rate
        self.linear_output = linear_output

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

            # Output layer: linear for values, sigmoid for probabilities
            elif self.linear_output:
                A = Z
            else:
                A = self.sigmoid(Z)

            activations.append(A)

        return activations, z_values

    # -----------------------------------------
    # Loss
    # -----------------------------------------

    def calculate_loss(self, Y_pred, Y_true):
        """
        Half the squared error for linear outputs, else cross-entropy.

        Purpose: measure prediction quality. With these pairs of output and
        loss, the output error in backward is simply prediction - target.

        Args:
            Y_pred: network outputs
            Y_true: expected outputs

        Returns:
            The mean loss.
        """

        if self.linear_output:
            return 0.5 * np.mean((Y_pred - Y_true) ** 2)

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

        # Output layer error, the same for both kinds of output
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
        measured on the training samples with the weights being saved;
        a network that predicts values has no accuracy.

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
        }
        if not self.linear_output:
            record["accuracy"] = self.evaluate(X, Y)
        # The viewer wants weights[l][i][j] from neuron i to neuron j,
        # which is the transpose of W.
        record["weights"] = [W.T for W in self.weights]
        record["biases"] = [B.ravel() for B in self.biases]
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
            Output probabilities, or values for a linear output.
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
    save_params(network, run, LOGIC, {})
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


def train_on_series(network, X, Y, args):
    """
    Train on windows of a time series, recording history if asked.

    Purpose: shared by the classifier and the next-value predictor.

    Args:
        network: network to train
        X: training inputs, shape (window, samples)
        Y: training targets, shape (outputs, samples)
        args: parsed command-line options
    """

    history = History(
        args.history, args.history_every or DEFAULT_SERIES_HISTORY_EVERY
    )
    history.write_header(
        network="dnn", language="py", task="series", activation="relu",
        epochs=args.epochs, layers=network.layer_sizes,
    )
    network.train(
        X, Y,
        epochs=args.epochs,
        batch_size=SERIES_BATCH_SIZE,
        report_every=5,
        history=history
    )
    history.close()


def run_series(args):
    """
    Classify the next movement of a time series.

    Purpose: the --data mode without --forecast: train, then report test
    accuracy against always guessing the most common training class.

    Args:
        args: parsed command-line options

    Returns:
        (network, run name, task, settings); see save_params.
    """

    inputs, next_changes, train_count, scale = load_change_windows(
        args.data, args.window, args.train_ratio, args.ahead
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
        layer_sizes=[args.window, *HIDDEN_SIZES, 2],
        learning_rate=SERIES_LEARNING_RATE
    )
    train_on_series(network, X[:, :train_count], Y[:, :train_count], args)

    actual = to_classes(Y[:, train_count:])
    predicted = to_classes(network.predict(X[:, train_count:]))
    common = np.bincount(to_classes(Y[:, :train_count]), minlength=3).argmax()

    print(
        f"\nTest accuracy (rise / fall / flat): "
        f"{np.mean(predicted == actual):.2%} "
        f"(always '{CLASS_NAMES[common]}': {np.mean(actual == common):.2%})"
    )

    settings = {"scale": scale, "threshold": threshold, "ahead": args.ahead}
    run = results.run_name("dnn", args.data)
    print()
    save_params(network, run, CLASSES, settings)
    save_series_predictions(
        network, inputs, next_changes, threshold, args.ahead, train_count,
        results.predictions_path(run)
    )
    return network, run, CLASSES, settings


# =================================================
# NEXT-VALUE PREDICTION
# =================================================

def predict_values(network, values, scale, first, stop):
    """
    Predict a range of positions of a series.

    Purpose: each value is the one before it plus the change the network
    expects after the last changes.

    Args:
        network: network trained to predict changes
        values: 1-D array in the units of the data
        scale: what the changes were divided by in training
        first: first position to predict, more than the window length
        stop: one past the last position, at most len(values) + 1

    Returns:
        1-D array of predicted values.
    """

    window = network.layer_sizes[0]
    changes = np.diff(values[first - window - 1:stop - 1]) / scale
    windows = np.lib.stride_tricks.sliding_window_view(changes, window)
    return values[first - 1:stop - 1] + network.predict(windows.T)[0] * scale


def run_forecast(network, values, steps, scale, path):
    """
    Forecast values after the end of a series and save them.

    Purpose: the --forecast option.

    Args:
        network: network trained to predict changes
        values: series in the units of the data, longer than the window
        steps: number of values to forecast
        scale: what the changes were divided by in training
        path: CSV file to write
    """

    # A window of N changes spans N + 1 values.
    span = network.layer_sizes[0] + 1

    def predict_next(last_values):
        """
        Predict the value after the last ones.

        Purpose: the step save_forecast repeats.

        Args:
            last_values: `span` values in the units of the data

        Returns:
            The next value.
        """
        return predict_values(network, last_values, scale, span, span + 1)[0]

    save_forecast(path, predict_next, values, span, steps, *UNSCALED)


def run_values(args):
    """
    Learn to predict the next value of a time series, then forecast.

    Purpose: the --data mode with --forecast: train, report the test error
    against always repeating the last value, and continue the series.

    Args:
        args: parsed command-line options

    Returns:
        (network, run name, task, settings); see save_params.
    """

    inputs, next_changes, train_count, scale = load_change_windows(
        args.data, args.window, args.train_ratio
    )
    values = load_series(args.data)
    print(
        f"Data: {args.data} | {train_count} training, "
        f"{len(inputs) - train_count} test samples"
    )

    network = DeepNeuralNetwork(
        layer_sizes=[args.window, *HIDDEN_SIZES, 1],
        learning_rate=SERIES_LEARNING_RATE,
        linear_output=True
    )
    train_on_series(
        network, inputs[:train_count].T,
        next_changes[:train_count].reshape(1, -1), args
    )

    first = train_count + args.window + 1
    predictions = predict_values(network, values, scale, first, len(values))
    error = np.mean((predictions - values[first:]) ** 2)
    repeat_error = np.mean((values[first - 1:-1] - values[first:]) ** 2)
    print(f"\nTest one-step-ahead MSE: {error:.6g} "
          f"(repeating the last value: {repeat_error:.6g})")

    settings = {"scale": scale}
    run = results.run_name("dnn_value", args.data)
    print()
    save_params(network, run, VALUES, settings)
    save_value_predictions(
        results.predictions_path(run), values, first, predictions, *UNSCALED
    )
    run_forecast(network, values, args.forecast, scale,
                 results.forecast_path(run))
    return network, run, VALUES, settings


# =================================================
# SAVING, LOADING AND PREDICTING
# =================================================

def save_params(network, run, task, settings):
    """
    Save the settings, weights and biases.

    Purpose: let a later run use the model with --load.

    Args:
        network: trained network
        run: name of the run
        task: LOGIC, CLASSES or VALUES
        settings: numbers needed to prepare new data: scale (of the changes),
            threshold (of a flat change) and ahead (steps ahead of the value
            to classify) for CLASSES, only scale for VALUES, empty for LOGIC
    """

    entries = {
        "network": "dnn",
        "task": task,
        "outputs": network.layer_sizes[-1],
    }
    if task != LOGIC:
        entries["window"] = network.layer_sizes[0]
        entries.update(settings)
    for i, (W, B) in enumerate(
        zip(network.weights, network.biases), start=1
    ):
        entries[f"weights{i}"] = W
        entries[f"biases{i}"] = B
    if task == CLASSES:
        # Last, because the C version reads older files without it.
        entries["ahead"] = entries.pop("ahead")
    results.save_params(run, entries)


def load_params(path):
    """
    Load a network saved by save_params.

    Purpose: the --load option.

    Args:
        path: parameter file

    Returns:
        (network, task, settings), with the last two as in save_params.
    """

    params = results.Params(path)
    params.text("network", ["dnn"])
    task = params.text("task", [LOGIC, CLASSES, VALUES])
    fewest, most = {LOGIC: (1, 2), CLASSES: (2, 2), VALUES: (1, 1)}[task]
    outputs = int(params.number("outputs", fewest, most))

    inputs, settings = 2, {}
    if task != LOGIC:
        inputs = int(params.number("window", 1, MAX_WINDOW))
        settings["scale"] = params.number("scale", 1e-300)
    if task == CLASSES:
        settings["threshold"] = params.number("threshold", 0)
        settings["ahead"] = int(
            params.number("ahead", 1, MAX_AHEAD, missing=1)
        )

    network = DeepNeuralNetwork([inputs, *HIDDEN_SIZES, outputs],
                                linear_output=task == VALUES)
    for i in range(network.num_layers):
        network.weights[i] = params.array(
            f"weights{i + 1}", network.weights[i].shape
        )
        network.biases[i] = params.array(
            f"biases{i + 1}", network.biases[i].shape
        )
    return network, task, settings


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


def save_series_predictions(network, inputs, next_changes, threshold, ahead,
                            first, path):
    """
    Classify time-series windows and save the results.

    Purpose: used for the test samples and for --predict data. The index
    column is the position in the data file of the predicted value.

    Args:
        network: trained network
        inputs: windows of the data file, shape (samples, window)
        next_changes: known next changes; may be shorter than inputs
        threshold: largest change that counts as flat
        ahead: steps from the end of a window to the value classified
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
            first + i + window + ahead,
            CLASS_NAMES[actual[i]] if i < len(actual) else "",
            CLASS_NAMES[predicted[i]],
            f"{p_rise:.6f}",
            f"{p_fall:.6f}",
        ])
    results.save_csv(
        path, ["index", "real_class", "predicted_class", "p_rise", "p_fall"],
        rows
    )

    # The last samples have no label; the very last looks furthest ahead.
    if len(actual) < len(predicted):
        if len(actual):
            print(f"Accuracy on {len(actual)} samples: "
                  f"{np.mean(predicted[:len(actual)] == actual):.2%}")
        where = "Next value" if ahead == 1 else f"Value {ahead} steps"
        print(f"{where} after the data: {CLASS_NAMES[predicted[-1]]}")


def run_prediction(network, task, settings, data, run, forecast_steps=None):
    """
    Run a trained network on a new data set.

    Purpose: the --predict option.

    Args:
        network: trained network
        task: as in save_params
        settings: as in save_params
        data: new data file
        run: name of the run
        forecast_steps: values to forecast after the data (VALUES only), or
            None
    """

    window = network.layer_sizes[0]
    path = results.predictions_path(run, data)

    if task == LOGIC:
        X, targets = load_new_samples(data, network.layer_sizes[-1])
        classify_logic(network, X.T, targets, run, data)
        return

    if task == CLASSES:
        inputs, next_changes = load_new_change_windows(
            data, window, settings["scale"], settings["ahead"]
        )
        save_series_predictions(
            network, inputs, next_changes, settings["threshold"],
            settings["ahead"], 0, path
        )
        return

    scale = settings["scale"]
    values = load_new_series(data, window + 1, *UNSCALED)
    predictions = predict_values(
        network, values, scale, window + 1, len(values) + 1
    )
    save_value_predictions(path, values, window + 1, predictions, *UNSCALED)
    if forecast_steps:
        run_forecast(network, values, forecast_steps, scale,
                     results.forecast_path(run, data))


def parse_arguments():
    """
    Read the command-line options.

    Purpose: validate them and fill in defaults.

    Returns:
        The parsed options.
    """

    parser = argparse.ArgumentParser(
        description="Deep network: XOR/AND, or time-series classifier "
                    "or predictor."
    )
    parser.add_argument("--seed", type=int, default=42)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data", type=Path, help="CSV time series")
    source.add_argument("--logic", type=Path, help="truth table to learn")
    parser.add_argument("--window", type=positive_int)
    add_ahead_option(parser)
    parser.add_argument("--epochs", type=positive_int)
    parser.add_argument("--train-ratio", type=float)
    add_history_options(parser)
    add_model_options(parser)
    add_forecast_option(parser)
    args = parser.parse_args()
    check_load_options(parser, args)
    check_history_options(parser, args)

    series_options = (args.window, args.ahead, args.epochs, args.train_ratio)
    if not args.data and any(value is not None for value in series_options):
        parser.error("--window, --ahead, --epochs and --train-ratio need "
                     "--data")
    if args.forecast and args.ahead:
        parser.error("use either --ahead or --forecast, not both")
    if args.forecast and not (args.data or args.load):
        parser.error("--forecast needs --data or --load")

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
    np.random.seed(args.seed)

    task, settings = LOGIC, {}
    if args.load:
        network, task, settings = load_params(args.load)
        run = results.loaded_run_name(args.load)
        if args.forecast and task != VALUES:
            raise SystemExit(
                f"{args.load}: --forecast needs a model trained with "
                f"--forecast"
            )
    elif args.data:
        run_task = run_values if args.forecast else run_series
        network, run, task, settings = run_task(args)
    else:
        network, run = run_logic(
            args.logic, args.history,
            args.history_every or DEFAULT_LOGIC_HISTORY_EVERY
        )

    if args.predict:
        run_prediction(network, task, settings, args.predict, run,
                       args.forecast)


if __name__ == "__main__":
    main()
