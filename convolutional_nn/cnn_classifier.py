"""
A small Convolutional Neural Network (CNN) for 3-class image classification.

Architecture:
    Input:       3 x 32 x 32 RGB image
    Conv2d:      16 filters, 3x3, padding=1
    ReLU
    MaxPool2d:   2x2
    Conv2d:      32 filters, 3x3, padding=1
    ReLU
    MaxPool2d:   2x2
    Flatten:     8 * 8 * 32 = 2048 values
    Linear:      2048 -> 64
    ReLU
    Linear:      64 -> 3 output logits

Dataset layout (three class folders are required):
    dataset/
        train/
            class_1/
                image001.jpg
                ...
            class_2/
            class_3/
        validation/
            class_1/
            class_2/
            class_3/

Install:
    python -m pip install torch torchvision pillow

Run:
    python cnn_classifier.py --data-dir ./dataset --epochs 15

The script uses CrossEntropyLoss. Do NOT apply softmax before this loss:
PyTorch combines the required log-softmax and negative log likelihood internally.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class CNN(nn.Module):
    """CNN matching the 32x32x3 -> 16 -> 32 -> 64 -> 3 architecture."""

    def __init__(self, num_classes: int = 3):
        super().__init__()

        self.features = nn.Sequential(
            # Input: 3 x 32 x 32
            nn.Conv2d(
                in_channels=3,
                out_channels=16,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Output: 16 x 16 x 16

            nn.Conv2d(
                in_channels=16,
                out_channels=32,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Output: 32 x 8 x 8
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),              # 32 * 8 * 8 = 2048
            nn.Linear(32 * 8 * 8, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),  # Three output logits
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def make_loaders(data_dir: Path, batch_size: int, workers: int):
    """Load images from train/ and validation/ class subdirectories."""
    image_transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),  # Converts pixels to float values in [0, 1]
        transforms.Normalize(
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
        ),
    ])

    train_dir = data_dir / "train"
    val_dir = data_dir / "validation"

    if not train_dir.is_dir() or not val_dir.is_dir():
        raise FileNotFoundError(
            f"Expected these directories:\n  {train_dir}\n  {val_dir}"
        )

    train_set = datasets.ImageFolder(train_dir, transform=image_transform)
    val_set = datasets.ImageFolder(val_dir, transform=image_transform)

    if len(train_set.classes) != 3:
        raise ValueError(
            f"Expected exactly 3 class folders, found {len(train_set.classes)}: "
            f"{train_set.classes}"
        )

    if train_set.class_to_idx != val_set.class_to_idx:
        raise ValueError(
            "Training and validation folders must contain the same class names."
        )

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader, train_set.classes


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """Run one training epoch if optimizer is supplied; otherwise evaluate."""
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = loss_fn(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        predictions = logits.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += batch_size

    return total_loss / max(total, 1), correct / max(total, 1)


def main():
    parser = argparse.ArgumentParser(description="Train a small 3-class CNN.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("cnn_model.pth"))
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive.")

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, class_names = make_loaders(
        args.data_dir, args.batch_size, args.workers
    )
    print("Class mapping:", {i: name for i, name in enumerate(class_names)})

    model = CNN(num_classes=3).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
    )

    best_val_accuracy = -1.0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(
            model, train_loader, loss_fn, device, optimizer
        )
        val_loss, val_accuracy = run_epoch(
            model, val_loader, loss_fn, device
        )

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss: {train_loss:.4f} | "
            f"train accuracy: {train_accuracy:.1%} | "
            f"validation loss: {val_loss:.4f} | "
            f"validation accuracy: {val_accuracy:.1%}"
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "input_size": (32, 32),
            }
            torch.save(checkpoint, args.output)
            print(f"  Saved best model to {args.output}")

    print(f"Best validation accuracy: {best_val_accuracy:.1%}")
    print("Training complete.")


@torch.no_grad()
def predict_image(image_path: Path, model_path: Path):
    """Example prediction helper; can also be imported and called separately."""
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    class_names = checkpoint["class_names"]

    model = CNN(num_classes=len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
        ),
    ])

    from PIL import Image

    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0)
    logits = model(tensor)
    probabilities = torch.softmax(logits, dim=1)[0]

    ranked = sorted(
        zip(class_names, probabilities.tolist()),
        key=lambda item: item[1],
        reverse=True,
    )
    for name, probability in ranked:
        print(f"{name}: {probability:.2%}")


if __name__ == "__main__":
    main()
