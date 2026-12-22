"""
LSTM and GRU time-series example
================================

Train either an LSTM or a GRU to predict the next value of a time series
from the previous N values. The series is read from a CSV file (default
data/timeseries.csv, see common/timeseries.py). Values are normalized with
the training mean and standard deviation, so the MSE shown is in normalized
units and predictions are in the file's units.

The learned parameters and test predictions are saved in the results folder
(see common/results.py). --predict runs the models on a new series, and --load
uses saved parameters instead of training. --forecast N continues the series
by N values, each predicted from the ones before. --rollout K trains for that
use: every training window predicts K values in a row, each fed back as
input, and the loss is the squared error averaged over the K steps (default
1, plain next-value training). The parameter files differ from those of
lstm_gru.c, because PyTorch arranges its weights differently.
With --history FILE, training of one model (--model lstm or --model gru) is
also recorded for the viewer (see common/history.py); --history-every N sets
the interval in epochs.

Requirements:
    pip install torch numpy matplotlib

Examples:
    python lstm_gru.py --model lstm
    python lstm_gru.py --model gru
    python lstm_gru.py --model both
    python lstm_gru.py --model gru --history ../results/gru_history.jsonl

    python lstm_gru.py --model both --hidden-size 32 --sequence-length 50 --epochs 100
    python lstm_gru.py --data other.csv --train-ratio 0.8
    python lstm_gru.py --model gru --forecast 50
    python lstm_gru.py --model gru --rollout 10 --forecast 50
    python lstm_gru.py --load ../results/gru_py_timeseries_params.txt \\
        --predict ../data/timeseries.csv

Input shape:
    (batch_size, sequence_length, input_features)

Output shape:
    (batch_size, output_features)

PyTorch autograd calculates BPTT gradients automatically.
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import results  # noqa: E402
from common.cli import (  # noqa: E402
    add_forecast_option,
    add_history_options,
    add_model_options,
    check_history_options,
    check_load_options,
    positive_int,
)
from common.history import History  # noqa: E402
from common.timeseries import (  # noqa: E402
    DEFAULT_DATA_FILE,
    load_new_series,
    load_series,
    normalize_series,
    save_forecast,
    save_series_predictions,
)

MAX_HIDDEN_SIZE = 1024
# Largest number of predicted steps one training window may roll out.
MAX_ROLLOUT = 1000
# Every epoch is recorded: a run has few epochs.
DEFAULT_HISTORY_EVERY = 1

# Gates in the order of the history file, with the position of each in the
# weights PyTorch stores: its LSTM has input, forget, candidate, output; its
# GRU has reset, update, candidate.
GATE_ORDER = {
    "lstm": [("forget", 1), ("input", 0), ("candidate", 2), ("output", 3)],
    "gru": [("reset", 0), ("update", 1), ("candidate", 2)],
}


def set_seed(seed: int = 42) -> None:
    """
    Seed all random generators.

    Purpose: make runs repeatable.

    Args:
        seed: the seed value
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class RecurrentRegressor(nn.Module):
    """LSTM or GRU followed by a linear regression output layer."""

    def __init__(
        self,
        model_type: str,
        input_size: int = 1,
        hidden_size: int = 8,
        num_layers: int = 1,
        output_size: int = 1,
        dropout: float = 0.0,
    ):
        """
        Build an LSTM or GRU with a linear output.

        Purpose: define the next-value predictor.

        Args:
            model_type: 'lstm' or 'gru'
            input_size: features per time step
            hidden_size: hidden units
            num_layers: stacked recurrent layers
            output_size: predicted values
            dropout: rate between stacked layers
        """

        super().__init__()

        model_type = model_type.lower()
        if model_type not in {"lstm", "gru"}:
            raise ValueError("model_type must be 'lstm' or 'gru'")

        recurrent_class = nn.LSTM if model_type == "lstm" else nn.GRU

        # batch_first=True means input is [batch, sequence, features].
        self.recurrent = recurrent_class(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output_layer = nn.Linear(hidden_size, output_size)
        self.model_type = model_type

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict from a batch of sequences.

        Purpose: use the last time step's output for regression.

        Args:
            x: shape (batch, sequence_length, input_size)

        Returns:
            Predictions, shape (batch, output_size).
        """

        # recurrent_output: [batch, sequence_length, hidden_size]
        recurrent_output, final_state = self.recurrent(x)

        # Use the hidden output at the final time step.
        last_hidden = recurrent_output[:, -1, :]
        prediction = self.output_layer(last_hidden)
        return prediction


def rollout(model, windows, steps):
    """
    Predict several values in a row after each window.

    Purpose: rollout training and evaluation. Each prediction joins the input
    of the next step, as in --forecast, so the network learns to cope with its
    own errors. Autograd follows the predictions back through the inputs.

    Args:
        model: the RecurrentRegressor
        windows: shape (batch, sequence_length, 1)
        steps: number of values to predict, at least 1

    Returns:
        Predictions, shape (batch, steps).
    """

    predictions = []
    for _ in range(steps):
        next_value = model(windows)
        predictions.append(next_value)
        windows = torch.cat([windows[:, 1:], next_value[:, :, None]], dim=1)
    return torch.cat(predictions, dim=1)


def make_windows(
    values: np.ndarray,
    sequence_length: int,
    steps: int,
    start: int,
    stop: int,
):
    """
    Create input windows and the values that follow them.

    Purpose: turn a series into supervised samples; each group of targets is
    preceded by sequence_length observations.

    Args:
        values: 1-D float32 series
        sequence_length: input length
        steps: targets per window, the rollout length
        start: first target index, at least sequence_length
        stop: one past the last index a target may have

    Returns:
        (x, y) tensors of shapes (samples, sequence_length, 1) and (samples,
        steps).
    """

    x_list, y_list = [], []

    for target_index in range(start, stop - steps + 1):
        x_list.append(values[target_index - sequence_length:target_index])
        y_list.append(values[target_index:target_index + steps])

    x = np.asarray(x_list, dtype=np.float32).reshape(-1, sequence_length, 1)
    y = np.asarray(y_list, dtype=np.float32).reshape(-1, steps)

    return torch.from_numpy(x), torch.from_numpy(y)


def create_datasets(series, split, sequence_length, steps):
    """
    Build the training and test datasets.

    Purpose: split the samples chronologically.

    Args:
        series: normalized 1-D series
        split: index of the first test value
        sequence_length: input length
        steps: targets per window, the rollout length

    Returns:
        (train_dataset, test_dataset).
    """

    if split < sequence_length + steps or len(series) - split < steps:
        raise SystemExit(
            f"{len(series)} values is too few for sequence length "
            f"{sequence_length} and rollout {steps}"
        )
    series = series.astype(np.float32)

    # All targets of a training window lie before split, of a test window
    # at or after it.
    x_train, y_train = make_windows(
        series, sequence_length, steps, sequence_length, split
    )
    x_test, y_test = make_windows(
        series, sequence_length, steps, split, len(series)
    )

    return TensorDataset(x_train, y_train), TensorDataset(x_test, y_test)


def history_gates(model):
    """
    Collect the weights of every gate for a history snapshot.

    Purpose: the viewer draws each gate's weights from the input, from the
    previous hidden state, and its bias. PyTorch keeps two biases per gate;
    they are added here, which is exact for every gate except a GRU's
    candidate, where the second bias sits inside the reset gate's product.
    The viewer only shows the number.

    Args:
        model: trained RecurrentRegressor with one recurrent layer.

    Returns:
        List with a dict of input, recurrent and bias per gate.
    """

    recurrent = model.recurrent
    units = recurrent.hidden_size
    weight_input = recurrent.weight_ih_l0.detach().cpu().numpy()
    weight_state = recurrent.weight_hh_l0.detach().cpu().numpy()
    bias = (recurrent.bias_ih_l0 + recurrent.bias_hh_l0).detach().cpu().numpy()

    gates = []
    for _, position in GATE_ORDER[model.model_type]:
        rows = slice(position * units, (position + 1) * units)
        # The viewer wants matrix[i][j] from source i to unit j, which is
        # the transpose of the stored (unit, source) matrices.
        gates.append({
            "input": weight_input[rows].T,
            "recurrent": weight_state[rows].T,
            "bias": bias[rows],
        })
    return gates


def record_history(history, model, epoch, epochs, train_dataset, device):
    """
    Write a snapshot of the model to the history file, if one is due.

    Purpose: let the viewer replay training. The loss is the training loss,
    the mean squared error of the rollout over all training windows, with the
    weights being saved. There is no accuracy, because the task is
    regression.

    Args:
        history: History to write to; may be disabled
        model: the RecurrentRegressor being trained
        epoch: number of epochs trained so far
        epochs: number of epochs the run will train
        train_dataset: the training windows
        device: where the model lives
    """

    if not history.wanted(epoch, epochs):
        return

    x_train, y_train = train_dataset.tensors
    model.eval()
    with torch.no_grad():
        loss = nn.functional.mse_loss(
                rollout(model, x_train.to(device), y_train.shape[1]),
            y_train.to(device)
        ).item()

    output = model.output_layer
    history.write({
        "epoch": epoch,
        "loss": loss,
        # The link into the gated layer is described by the gates.
        "weights": [[], output.weight.detach().cpu().numpy().T],
        "biases": [[], output.bias.detach().cpu().numpy()],
        "gates": history_gates(model),
    })


def train_one_model(
    model_type: str,
    data_path: Path = DEFAULT_DATA_FILE,
    train_ratio: float = 0.9,
    epochs: int = 30,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    hidden_size: int = 8,
    sequence_length: int = 20,
    rollout_steps: int = 1,
    history: History = None,
    forecast_steps: int = None,
):
    """
    Train and evaluate one architecture.

    Purpose: print losses and example predictions.

    Args:
        model_type: 'lstm' or 'gru'
        data_path: CSV time series
        train_ratio: fraction used for training
        epochs: passes over the training data
        batch_size: samples per update
        learning_rate: Adam step size
        hidden_size: hidden units
        sequence_length: input length
        rollout_steps: values each training window predicts in a row
        history: History to record training in, or None
        forecast_steps: values to forecast after the data, or None

    Returns:
        (model, mean, std, run name).
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    series, split, mean, std = normalize_series(
        load_series(data_path), train_ratio, sequence_length
    )
    train_dataset, test_dataset = create_datasets(
        series, split, sequence_length, rollout_steps
    )
    print(
        f"Data: {data_path} | {len(series)} values | "
        f"{split} training, {len(series) - split} test"
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False
    )

    model = RecurrentRegressor(
        model_type=model_type,
        input_size=1,
        hidden_size=hidden_size,
        num_layers=1,
        output_size=1,
    ).to(device)

    loss_function = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    print(f"\nTraining {model_type.upper()} on {device}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
    if rollout_steps > 1:
        print(f"MSE averaged over {rollout_steps} predicted steps per window")

    history = history or History()
    history.write_header(
        network=model_type, language="py", task="series",
        activation="sigmoid and tanh", epochs=epochs,
        layers=[1, hidden_size, 1], recurrent=1,
        gates=[name for name, _ in GATE_ORDER[model_type]],
    )
    record_history(history, model, 0, epochs, train_dataset, device)

    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()

            predictions = rollout(model, x_batch, rollout_steps)
            loss = loss_function(predictions, y_batch)

            # Backpropagation Through Time is performed by autograd.
            loss.backward()

            # Helps prevent exploding gradients in recurrent networks.
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            total_train_loss += loss.item() * x_batch.size(0)

        average_train_loss = total_train_loss / len(train_dataset)

        model.eval()
        total_test_loss = 0.0
        with torch.no_grad():
            for x_batch, y_batch in test_loader:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                predictions = rollout(model, x_batch, rollout_steps)
                loss = loss_function(predictions, y_batch)
                total_test_loss += loss.item() * x_batch.size(0)

        average_test_loss = total_test_loss / len(test_dataset)
        record_history(history, model, epoch, epochs, train_dataset, device)

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"train MSE: {average_train_loss:.6f} | "
                f"test MSE: {average_test_loss:.6f}"
            )

    history.close()

    # Show a few predictions.
    model.eval()
    x_all = torch.stack([test_dataset[i][0] for i in range(min(5, len(test_dataset)))])
    y_actual = torch.stack([test_dataset[i][1] for i in range(min(5, len(test_dataset)))])
    with torch.no_grad():
        y_predicted = model(x_all.to(device)).cpu()

    print("\nExample predictions:")
    for actual, predicted in zip(y_actual, y_predicted):
        print(
            f"  target = {actual[0].item() * std + mean: .4f} | "
            f"prediction = {predicted.item() * std + mean: .4f}"
        )

    run = results.run_name(model_type, data_path)
    print()
    save_params(model, sequence_length, mean, std, run)
    save_series_predictions(
        results.predictions_path(run), series, split,
        predict_series(model, series, sequence_length, split, len(series)),
        mean, std
    )
    if forecast_steps:
        run_forecast(model, sequence_length, series, forecast_steps, mean, std,
                     results.forecast_path(run))

    return model, mean, std, run


def predict_series(model, series, sequence_length, first, stop):
    """
    Predict a range of positions of a series.

    Purpose: each value is predicted from the window before it.

    Args:
        model: trained model
        series: normalized 1-D array
        sequence_length: input length
        first: first position to predict, at least sequence_length
        stop: one past the last position, at most len(series) + 1

    Returns:
        1-D array of normalized predictions.
    """

    series = series.astype(np.float32)
    windows = np.stack(
        [series[t - sequence_length:t] for t in range(first, stop)]
    )
    device = next(model.parameters()).device

    model.eval()
    with torch.no_grad():
        predictions = [
            model(batch.to(device)).cpu()
            for batch in torch.from_numpy(windows[:, :, None]).split(1024)
        ]
    return torch.cat(predictions).numpy()[:, 0]


def save_params(model, sequence_length, mean, std, run):
    """
    Save the sizes, normalization, weights and biases.

    Purpose: let a later run use the model with --load.

    Args:
        model: trained model
        sequence_length: input length
        mean: mean of the training data
        std: standard deviation of the training data
        run: name of the run
    """

    entries = {
        "network": f"{model.model_type}_torch",
        "hidden_size": model.recurrent.hidden_size,
        "sequence_length": sequence_length,
        "mean": mean,
        "std": std,
    }
    for name, tensor in model.state_dict().items():
        entries[name] = tensor.cpu().numpy()
    results.save_params(run, entries)


def load_params(path):
    """
    Load a model saved by save_params.

    Purpose: the --load option.

    Args:
        path: parameter file

    Returns:
        (model, sequence_length, mean, std).
    """

    params = results.Params(path)
    network = params.text("network", ["lstm_torch", "gru_torch"])
    model = RecurrentRegressor(
        model_type=network.split("_")[0],
        hidden_size=int(params.number("hidden_size", 1, MAX_HIDDEN_SIZE)),
    )
    state = {
        name: torch.from_numpy(params.array(name, tuple(tensor.shape)))
        for name, tensor in model.state_dict().items()
    }
    model.load_state_dict(state)

    return (
        model,
        int(params.number("sequence_length", 1)),
        params.number("mean"),
        params.number("std", 1e-300),
    )


def run_forecast(model, sequence_length, series, steps, mean, std, path):
    """
    Forecast values after the end of a series and save them.

    Purpose: the --forecast option.

    Args:
        model: trained model
        sequence_length: input length
        series: normalized series, at least sequence_length values
        steps: number of values to forecast
        mean: mean of the training data
        std: standard deviation of the training data
        path: CSV file to write
    """

    def predict_next(window):
        """
        Predict the value after one window.

        Purpose: the step save_forecast repeats.

        Args:
            window: sequence_length normalized values

        Returns:
            The normalized next value.
        """
        return predict_series(
            model, window, sequence_length, sequence_length,
            sequence_length + 1
        )[0]

    save_forecast(
        path, predict_next, series, sequence_length, steps, mean, std
    )


def run_prediction(model, sequence_length, mean, std, data, run,
                   forecast_steps=None):
    """
    Run a trained model on a new series.

    Purpose: the --predict option.

    Args:
        model: trained model
        sequence_length: input length
        mean: mean of the training data
        std: standard deviation of the training data
        data: CSV time series
        run: name of the run
        forecast_steps: values to forecast after the series, or None
    """

    series = load_new_series(data, sequence_length, mean, std)
    predictions = predict_series(
        model, series, sequence_length, sequence_length, len(series) + 1
    )
    save_series_predictions(
        results.predictions_path(run, data),
        series, sequence_length, predictions, mean, std
    )
    if forecast_steps:
        run_forecast(model, sequence_length, series, forecast_steps, mean, std,
                     results.forecast_path(run, data))


def main():
    """
    Train the chosen models or load one, then predict if asked.

    Purpose: program entry point.
    """

    parser = argparse.ArgumentParser(
        description="Train an LSTM or GRU for next-step time-series prediction."
    )
    parser.add_argument(
        "--model",
        choices=["lstm", "gru", "both"],
        default="both",
        help="Which recurrent architecture to train (default: both).",
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_FILE)
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--epochs", type=positive_int, default=30)
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--hidden-size", type=positive_int, default=8)
    parser.add_argument("--sequence-length", type=positive_int, default=20)
    parser.add_argument(
        "--rollout", type=positive_int, default=1, metavar="K",
        help="values each training window predicts in a row, each fed back "
             f"as input, 1 to {MAX_ROLLOUT} (default: 1)"
    )
    add_history_options(parser)
    add_model_options(parser)
    add_forecast_option(parser)
    args = parser.parse_args()
    check_load_options(parser, args)
    check_history_options(parser, args)
    if args.rollout > MAX_ROLLOUT:
        parser.error(f"--rollout: at most {MAX_ROLLOUT}")
    if args.history and args.model == "both":
        parser.error(
            "--history records one model: use --model lstm or --model gru"
        )

    if args.load:
        model, sequence_length, mean, std = load_params(args.load)
        run_prediction(
            model, sequence_length, mean, std, args.predict,
            results.loaded_run_name(args.load), args.forecast
        )
        return

    set_seed()

    model_types = ["lstm", "gru"] if args.model == "both" else [args.model]

    for model_type in model_types:
        model, mean, std, run = train_one_model(
            model_type=model_type,
            data_path=args.data,
            train_ratio=args.train_ratio,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            hidden_size=args.hidden_size,
            sequence_length=args.sequence_length,
            rollout_steps=args.rollout,
            history=History(
                args.history, args.history_every or DEFAULT_HISTORY_EVERY
            ),
            forecast_steps=args.forecast,
        )
        if args.predict:
            run_prediction(
                model, args.sequence_length, mean, std, args.predict, run,
                args.forecast
            )


if __name__ == "__main__":
    main()
