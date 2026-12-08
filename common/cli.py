"""Command-line helpers shared by the Python networks."""

import argparse


def positive_int(text):
    """
    Parse a command-line value that must be a whole number of at least 1.

    Purpose: argparse type that rejects meaningless sizes and counts.

    Args:
        text: argument as typed by the user.

    Returns:
        The parsed integer.

    Raises:
        argparse.ArgumentTypeError: if the value is not a positive integer.
    """
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"not a positive integer: {text}")
    return value
