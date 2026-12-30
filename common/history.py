"""
Training history files, shared by the Python networks.

A history records how a network changed while it learned, so the viewer in
the viewer folder can replay it. The file is JSON Lines: one JSON object per
line. The first line is the header, every following line a snapshot taken
after some number of epochs. The fields are described in AGENTS.md, and the C
programs write the same format (see history.h).
"""

import json
import math

import numpy as np

HISTORY_FORMAT = "neural-history"
HISTORY_VERSION = 1


def _json_ready(value):
    """
    Convert a value into something json can write.

    Purpose: accept NumPy arrays and scalars. JSON has no NaN or infinity, so
    such numbers become None, which is written as null.

    Args:
        value: number, array, or list or dict of them.

    Returns:
        The same structure of plain Python types.
    """
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


class History:
    """A history file being written; with no path it does nothing."""

    def __init__(self, path=None, every=1):
        """
        Start a history file.

        Purpose: enable history for one training run.

        Args:
            path: file to create, or None to disable history.
            every: snapshot interval in epochs, at least 1.
        """
        self.every = every
        self.path = path
        self.file = None
        if path:
            try:
                # Write line by line, so the dashboard can follow along.
                self.file = open(path, "w", encoding="utf-8", buffering=1)
            except OSError as error:
                raise SystemExit(f"{path}: {error}")

    def wanted(self, epoch, epochs):
        """
        Tell whether a snapshot is due.

        Purpose: keep files small by recording only some epochs. The state
        before training (epoch 0) and after the last epoch are always
        recorded.

        Args:
            epoch: number of epochs trained so far, 0 before training.
            epochs: number of epochs the run will train.

        Returns:
            True if a snapshot should be written now.
        """
        return self.file is not None and (
            epoch % self.every == 0 or epoch == epochs
        )

    def write_header(self, **fields):
        """
        Write the first line of the file.

        Purpose: describe the network and the task for the viewer.

        Args:
            **fields: header fields; the format name and version are added.
        """
        self.write({
            "format": HISTORY_FORMAT, "version": HISTORY_VERSION, **fields
        })

    def write(self, record):
        """
        Write one line.

        Purpose: add a snapshot, or the header.

        Args:
            record: dict of the fields of the line.
        """
        if self.file is None:
            return
        try:
            self.file.write(
                json.dumps(_json_ready(record), separators=(",", ":")) + "\n"
            )
        except OSError as error:
            raise SystemExit(f"{self.path}: {error}")

    def close(self):
        """
        Finish the file.

        Purpose: detect write errors and tell the user where the file is.
        """
        if self.file is None:
            return
        try:
            self.file.close()
        except OSError as error:
            raise SystemExit(f"{self.path}: {error}")
        print(f"Saved {self.path}")
        self.file = None
