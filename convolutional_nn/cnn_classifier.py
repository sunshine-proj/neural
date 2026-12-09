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

The learned parameters and predictions are saved in the results folder (see
common/results.py). --predict classifies an image or a folder of images, and
--load uses saved parameters instead of training. With --history FILE,
training is also recorded for the viewer (see common/history.py); only the
convolution filters are recorded, because the dense layers are too large.

Install:
    python -m pip install torch torchvision pillow

Run:
    python cnn_classifier.py --data-dir ./dataset --epochs 15
    python cnn_classifier.py --data-dir ./dataset \\
        --history ../results/cnn_history.jsonl
    python cnn_classifier.py --load ../results/cnn_py_dataset_params.pth \\
        --predict image.jpg

The script uses CrossEntropyLoss. Do NOT apply softmax before this loss:
PyTorch combines the required log-softmax and negative log likelihood internally.
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import results  # noqa: E402
from common.cli import (  # noqa: E402
    add_history_options,
    add_model_options,
    check_history_options,
    check_load_options,
)
from common.history import History  # noqa: E402

IMAGE_EXTENSIONS = {".ppm", ".jpg", ".jpeg", ".png", ".bmp"}

# Aim for about this many snapshots when --history-every is not given.
HISTORY_SNAPSHOTS = 50
# Positions of the two convolution layers in CNN.features.
CONVOLUTION_POSITIONS = (0, 3)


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


def make_transform():
    """
    Build the image preprocessing.

    Purpose: training and prediction must prepare images identically.

    Returns:
        Transform from a PIL image to a 3 x 32 x 32 tensor in [-1, 1].
    """
    return transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),  # Converts pixels to float values in [0, 1]
        transforms.Normalize(
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
        ),
    ])


def make_loaders(data_dir: Path, batch_size: int, workers: int):
    """
    Load images from train/ and validation/ class subdirectories.

    Purpose: provide the training and validation batches.

    Args:
        data_dir: folder holding train/ and validation/.
        batch_size: images per batch.
        workers: loader processes.

    Returns:
        (train_loader, val_loader, class_names).
    """
    image_transform = make_transform()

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


def record_history(history, model, epoch, epochs, scores):
    """
    Write a snapshot of the training to the history file, if one is due.

    Purpose: record the convolution filters and the scores after an epoch.
    The dense layers hold 131 thousand weights, too many for a file the
    browser opens, so only the filters are recorded.

    Args:
        history: History to write to; may be disabled.
        model: network with the current parameters.
        epoch: epochs trained so far, 0 before training.
        epochs: epochs the run trains.
        scores: (train loss, train accuracy, validation loss, validation
            accuracy) of that epoch.
    """
    if not history.wanted(epoch, epochs):
        return
    convolutions = []
    for position in CONVOLUTION_POSITIONS:
        layer = model.features[position]
        # Row i is one input value of a filter, column j is filter j.
        matrix = layer.weight.detach().cpu().flatten(1).T
        convolutions.append({
            "weights": matrix.numpy(),
            "biases": layer.bias.detach().cpu().numpy(),
        })
    history.write({
        "epoch": epoch,
        "loss": scores[0],
        "accuracy": scores[1],
        "validation_loss": scores[2],
        "validation_accuracy": scores[3],
        "convolutions": convolutions,
    })


def history_header(model):
    """
    Describe the convolution layers for the history header.

    Purpose: the viewer needs the shape of each layer to draw its filters.

    Args:
        model: the CNN.

    Returns:
        List of {channels, filters, size} per convolution layer.
    """
    layers = [model.features[p] for p in CONVOLUTION_POSITIONS]
    return [
        {"channels": layer.in_channels, "filters": layer.out_channels,
         "size": layer.kernel_size[0]}
        for layer in layers
    ]


def train(args, output):
    """
    Train the network, saving the parameters of the best epoch.

    Purpose: the --data-dir mode.

    Args:
        args: parsed command-line options.
        output: file for the best model.
    """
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
    output.parent.mkdir(parents=True, exist_ok=True)

    # Opened only now, so a bad dataset does not leave an empty file.
    history = History(
        args.history,
        args.history_every or -(-args.epochs // HISTORY_SNAPSHOTS),
    )
    history.write_header(
        network="cnn", language="py", task="images", activation="relu",
        epochs=args.epochs, convolutions=history_header(model),
    )
    # Epoch 0: how the untrained network scores.
    if history.file:
        record_history(history, model, 0, args.epochs, (
            *run_epoch(model, train_loader, loss_fn, device),
            *run_epoch(model, val_loader, loss_fn, device),
        ))

    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(
            model, train_loader, loss_fn, device, optimizer
        )
        val_loss, val_accuracy = run_epoch(
            model, val_loader, loss_fn, device
        )

        record_history(history, model, epoch, args.epochs,
                       (train_loss, train_accuracy, val_loss, val_accuracy))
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
            torch.save(checkpoint, output)
            print(f"  Saved best model to {output}")

    print(f"Best validation accuracy: {best_val_accuracy:.1%}")
    print("Training complete.")
    history.close()


def load_model(model_path: Path):
    """
    Load a model saved by train.

    Purpose: classify without training.

    Args:
        model_path: checkpoint file.

    Returns:
        (model, class_names).
    """
    try:
        # weights_only stops a model file from running code.
        checkpoint = torch.load(
            model_path, map_location="cpu", weights_only=True
        )
        class_names = checkpoint["class_names"]
        model = CNN(num_classes=len(class_names))
        model.load_state_dict(checkpoint["model_state_dict"])
    except Exception as error:  # torch raises many kinds for bad files
        raise SystemExit(f"{model_path}: not a valid model file: {error}")

    model.eval()
    return model, class_names


def find_images(path: Path):
    """
    List the images to classify.

    Purpose: accept one image or a whole new data set.

    Args:
        path: image file, or folder searched with its subfolders.

    Returns:
        List of image paths.
    """
    if not path.is_dir():
        return [path]

    images = sorted(
        p for p in path.rglob("*")
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise SystemExit(f"{path}: no supported images")
    return images


def print_ranking(class_names, probabilities):
    """
    Print the classes of one image from most to least likely.

    Purpose: answer on the screen when a single image was asked about.

    Args:
        class_names: names of the classes.
        probabilities: one per class.
    """
    ranked = sorted(
        zip(class_names, probabilities),
        key=lambda item: item[1],
        reverse=True,
    )
    for name, probability in ranked:
        print(f"{name}: {probability:.2%}")


@torch.no_grad()
def predict(input_path: Path, model_path: Path, csv_path: Path):
    """
    Classify an image or a folder of images and save the results.

    Purpose: the --predict option, also used for the validation images after
    training. An image inside a folder named after a class counts towards the
    accuracy.

    Args:
        input_path: image file or folder.
        model_path: saved parameters.
        csv_path: results file to write.
    """
    model, class_names = load_model(model_path)
    transform = make_transform()
    rows = []
    labelled = correct = 0

    for path in find_images(input_path):
        try:
            image = Image.open(path).convert("RGB")
        except OSError as error:
            raise SystemExit(f"{path}: {error}")

        logits = model(transform(image).unsqueeze(0))
        probabilities = torch.softmax(logits, dim=1)[0].tolist()
        predicted = class_names[int(logits.argmax())]
        actual = next(
            (part for part in reversed(path.parent.parts)
             if part in class_names), ""
        )
        if actual:
            labelled += 1
            correct += predicted == actual
        rows.append(
            [path, actual, predicted]
            + [f"{p:.6f}" for p in probabilities]
        )

    if not input_path.is_dir():
        print_ranking(class_names, probabilities)
    results.save_csv(
        csv_path, ["image", "real_class", "predicted_class", *class_names], rows
    )
    if labelled:
        print(f"Accuracy on {labelled} images: {correct / labelled:.1%}")


def parse_arguments():
    """
    Read the command-line options.

    Purpose: choose between training and loading.

    Returns:
        The parsed options.
    """
    parser = argparse.ArgumentParser(description="Train a small 3-class CNN.")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--output", type=Path)
    add_model_options(parser)
    add_history_options(parser)
    parser.add_argument(
        "--model", dest="load", type=Path, help="older name of --load"
    )
    args = parser.parse_args()

    check_load_options(parser, args, aliases=("--model",))
    check_history_options(parser, args)
    if not args.load and not args.data_dir:
        parser.error("give --data-dir to train, or --load and --predict")

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive.")
    return args


def main():
    """
    Train or load a network, then classify new images if asked.

    Purpose: program entry point.
    """
    args = parse_arguments()

    if args.load:
        model_path = args.load
        run = results.loaded_run_name(model_path)
    else:
        run = results.run_name("cnn", args.data_dir.resolve())
        model_path = args.output or results.RESULTS_DIR / f"{run}_params.pth"
        train(args, model_path)
        # Record how the best model classifies the validation images.
        predict(
            args.data_dir / "validation", model_path,
            results.predictions_path(run)
        )

    if args.predict:
        predict(args.predict, model_path,
                results.predictions_path(run, args.predict))


if __name__ == "__main__":
    main()
