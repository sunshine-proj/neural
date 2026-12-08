"""
Truth tables of two-input logic gates, shared by the Python networks.

File format: CSV with an optional header line and one row "x1,x2,target" per
line, every field 0 or 1. Blank lines are ignored.
"""

import numpy as np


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
