"""
Truth tables of two-input logic gates, shared by the Python networks.

File format: CSV with an optional header line and one row "x1,x2,target" per
line, every field 0 or 1. Blank lines are ignored.

New data for a trained model (--predict) is more flexible: inputs may be any
number from 0 to 1, and the targets may be left out. A model with several
outputs takes one target column per output.
"""

import numpy as np

from common.results import save_csv

INPUTS = 2


def load_logic(path):
    """
    Read a truth table from a CSV file.

    Purpose: load the samples of the --logic option.

    Args:
        path: file to read; see the module docstring for the format.

    Returns:
        (inputs, targets): float arrays of shapes (rows, 2) and (rows,).

    Raises:
        SystemExit: with the file name and line if the file is unusable.
    """
    rows = []
    try:
        with open(path, encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    row = [float(field) for field in line.split(",")]
                except ValueError:
                    if line_number == 1 and line[0] not in "01":
                        continue  # header
                    row = []
                if len(row) != 3 or any(v not in (0, 1) for v in row):
                    raise SystemExit(
                        f"{path}:{line_number}: "
                        "expected x1,x2,target of 0 or 1"
                    )
                rows.append(row)
    except (OSError, UnicodeError) as error:
        raise SystemExit(f"{path}: {error}")

    if not rows:
        raise SystemExit(f"{path}: no rows could be read")

    table = np.asarray(rows)
    return table[:, :2], table[:, 2]


def load_new_samples(path, outputs):
    """
    Read new data for a trained model.

    Purpose: load the file of the --predict option.

    Args:
        path: file to read; see the module docstring for the format.
        outputs: number of outputs of the model.

    Returns:
        (inputs, targets): arrays of shapes (rows, 2) and (rows, outputs);
        targets is None if the file has none.

    Raises:
        SystemExit: with the file name and line if the file is unusable.
    """
    rows = []
    try:
        with open(path, encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                if line_number == 1 and line[0].isalpha():
                    continue  # header
                try:
                    row = [float(field) for field in line.split(",")]
                except ValueError:
                    row = []

                # Every row must look like the first one.
                widths = ([len(rows[0])] if rows
                          else [INPUTS, INPUTS + outputs])
                if (len(row) not in widths
                        or not all(0 <= v <= 1 for v in row)
                        or any(v not in (0, 1) for v in row[INPUTS:])):
                    raise SystemExit(
                        f"{path}:{line_number}: expected x1,x2 from 0 to 1 "
                        f"and optionally {outputs} target(s) of 0 or 1"
                    )
                rows.append(row)
    except (OSError, UnicodeError) as error:
        raise SystemExit(f"{path}: {error}")

    if not rows:
        raise SystemExit(f"{path}: no rows could be read")

    table = np.asarray(rows)
    targets = table[:, INPUTS:] if table.shape[1] > INPUTS else None
    return table[:, :INPUTS], targets


def save_predictions(path, inputs, values, classes, targets):
    """
    Save the results of a logic model as CSV.

    Purpose: keep inputs, real classes (if known), predicted classes and raw
    outputs together.

    Args:
        path: file to write.
        inputs: shape (rows, 2).
        values: raw model outputs, shape (rows, outputs).
        classes: predicted classes, shape (rows, outputs).
        targets: shape (rows, outputs), or None.
    """
    outputs = values.shape[1]
    suffixes = [""] if outputs == 1 else range(1, outputs + 1)
    kinds = ([] if targets is None else ["real_class"])
    kinds += ["predicted_class", "output"]
    header = ["x1", "x2"] + [f"{kind}{s}" for kind in kinds for s in suffixes]

    rows = []
    for i, x in enumerate(inputs):
        row = [f"{v:g}" for v in x]
        if targets is not None:
            row += [int(t) for t in targets[i]]
        row += [int(c) for c in classes[i]]
        row += [f"{v:.6f}" for v in values[i]]
        rows.append(row)
    save_csv(path, header, rows)


def print_accuracy(classes, targets):
    """
    Print the accuracy on new data, if its targets are known.

    Purpose: tell how well a model does on data it was not trained on.

    Args:
        classes: predicted classes, shape (rows, outputs).
        targets: shape (rows, outputs), or None.
    """
    if targets is None:
        print(f"Classified {len(classes)} rows (no targets given)")
        return
    print(f"Accuracy on {len(classes)} rows: "
          f"{np.mean(classes == targets):.2%}")
