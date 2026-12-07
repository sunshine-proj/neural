"""
LSTM and GRU time-series example
================================

Train either an LSTM or a GRU to predict the next value in a sine-wave
time series from the previous N values.

Requirements:
    pip install torch numpy matplotlib

Examples:
    python lstm_gru.py --model lstm
    python lstm_gru.py --model gru
    python lstm_gru.py --model both

    python lstm_gru.py --model both --hidden-size 32 --sequence-length 50 --epochs 100

Input shape:
    (batch_size, sequence_length, input_features)

Output shape:
    (batch_size, output_features)

PyTorch autograd calculates BPTT gradients automatically.
"""

import argparse
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int = 42) -> None:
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
    Create windows where values[start:stop] are target positions.
    The preceding sequence_length observations form each input.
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


def create_datasets(sequence_length: int = 20):
    # A slightly more interesting signal than a single perfect sine wave.
    count = 1200
    t = np.arange(count, dtype=np.float32)
    values = (
        np.sin(0.035 * t)
        + 0.25 * np.sin(0.11 * t + 0.5)
    ).astype(np.float32)

    split = 900

    # Training targets are before split. Test targets are at/after split.
    x_train, y_train = make_windows(
        values, sequence_length, sequence_length, split
    )
    x_test, y_test = make_windows(
        values, sequence_length, split, count
    )

    return TensorDataset(x_train, y_train), TensorDataset(x_test, y_test)


def train_one_model(
    model_type: str,
    epochs: int = 30,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    hidden_size: int = 8,
    sequence_length: int = 20,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dataset, test_dataset = create_datasets(sequence_length)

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
            f"  target = {actual.item(): .4f} | "
            f"prediction = {predicted.item(): .4f}"
        )

    return model


def main():
    parser = argparse.ArgumentParser(
        description="Train an LSTM or GRU for next-step time-series prediction."
    )
    parser.add_argument(
        "--model",
        choices=["lstm", "gru", "both"],
        default="both",
        help="Which recurrent architecture to train (default: both).",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--hidden-size", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=20)
    args = parser.parse_args()

    set_seed()

    model_types = ["lstm", "gru"] if args.model == "both" else [args.model]

    for model_type in model_types:
        train_one_model(
            model_type=model_type,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            hidden_size=args.hidden_size,
            sequence_length=args.sequence_length,
        )


if __name__ == "__main__":
    main()
