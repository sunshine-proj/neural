"""
LSTM and GRU time-series example
================================

Train either an LSTM or a GRU to predict the next value of a time series
from the previous N values. The series is read from a CSV file (default
data/timeseries.csv, see common/timeseries.py). Values are normalized with
the training mean and standard deviation, so the MSE shown is in normalized
units and predictions are in the file's units.

Requirements:
    pip install torch numpy matplotlib

Examples:
    python lstm_gru.py --model lstm
    python lstm_gru.py --model gru
    python lstm_gru.py --model both

    python lstm_gru.py --model both --hidden-size 32 --sequence-length 50 --epochs 100
    python lstm_gru.py --data other.csv --train-ratio 0.8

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

from common.cli import positive_int  # noqa: E402
from common.timeseries import (  # noqa: E402
    DEFAULT_DATA_FILE,
    load_series,
    normalize_series,
)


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


def make_windows(
    values: np.ndarray,
    sequence_length: int,
    start: int,
    stop: int,
):
    """
    Create input windows and next-value targets.

    Purpose: turn a series into supervised samples; each target is preceded by
    sequence_length observations.

    Args:
        values: 1-D float32 series
        sequence_length: input length
        start: first target index
        stop: one past the last target index

    Returns:
        (x, y) tensors of shapes (samples, sequence_length, 1) and (samples,
        1).
    """

    x_list, y_list = [], []

    for target_index in range(start, stop):
        if target_index - sequence_length < 0:
            continue

        x_list.append(values[target_index - sequence_length:target_index])
        y_list.append(values[target_index])

    x = np.asarray(x_list, dtype=np.float32).reshape(-1, sequence_length, 1)
    y = np.asarray(y_list, dtype=np.float32).reshape(-1, 1)

    return torch.from_numpy(x), torch.from_numpy(y)


def create_datasets(series, split, sequence_length):
    """
    Build the training and test datasets.

    Purpose: split the samples chronologically.

    Args:
        series: normalized 1-D series
        split: index of the first test value
        sequence_length: input length

    Returns:
        (train_dataset, test_dataset).
    """

    series = series.astype(np.float32)

    # Training targets are before split. Test targets are at/after split.
    x_train, y_train = make_windows(
        series, sequence_length, sequence_length, split
    )
    x_test, y_test = make_windows(
        series, sequence_length, split, len(series)
    )

    return TensorDataset(x_train, y_train), TensorDataset(x_test, y_test)


def train_one_model(
    model_type: str,
    data_path: Path = DEFAULT_DATA_FILE,
    train_ratio: float = 0.9,
    epochs: int = 30,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    hidden_size: int = 8,
    sequence_length: int = 20,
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

    Returns:
        The trained model.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    series, split, mean, std = normalize_series(
        load_series(data_path), train_ratio, sequence_length
    )
    train_dataset, test_dataset = create_datasets(
        series, split, sequence_length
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

    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()

            predictions = model(x_batch)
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
                predictions = model(x_batch)
                loss = loss_function(predictions, y_batch)
                total_test_loss += loss.item() * x_batch.size(0)

        average_test_loss = total_test_loss / len(test_dataset)

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"train MSE: {average_train_loss:.6f} | "
                f"test MSE: {average_test_loss:.6f}"
            )

    # Show a few predictions.
    model.eval()
    x_all = torch.stack([test_dataset[i][0] for i in range(min(5, len(test_dataset)))])
    y_actual = torch.stack([test_dataset[i][1] for i in range(min(5, len(test_dataset)))])
    with torch.no_grad():
        y_predicted = model(x_all.to(device)).cpu()

    print("\nExample predictions:")
    for actual, predicted in zip(y_actual, y_predicted):
        print(
            f"  target = {actual.item() * std + mean: .4f} | "
            f"prediction = {predicted.item() * std + mean: .4f}"
        )

    return model


def main():
    """
    Parse options and train the chosen models.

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
    args = parser.parse_args()

    set_seed()

    model_types = ["lstm", "gru"] if args.model == "both" else [args.model]

    for model_type in model_types:
        train_one_model(
            model_type=model_type,
            data_path=args.data,
            train_ratio=args.train_ratio,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            hidden_size=args.hidden_size,
            sequence_length=args.sequence_length,
        )


if __name__ == "__main__":
    main()
