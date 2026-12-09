"""Command-line helpers shared by the Python networks."""

import argparse
import sys
from pathlib import Path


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


def add_model_options(parser):
    """
    Add the --load and --predict options.

    Purpose: every network offers them in the same way.

    Args:
        parser: argparse parser of the program.
    """
    parser.add_argument(
        "--load", type=Path,
        help="parameter file to use instead of training"
    )
    parser.add_argument(
        "--predict", type=Path,
        help="new data set for the trained or loaded model"
    )


def add_history_options(parser):
    """
    Add the --history and --history-every options.

    Purpose: every network that can be replayed in the viewer offers them in
    the same way.

    Args:
        parser: argparse parser of the program.
    """
    parser.add_argument(
        "--history", type=Path,
        help="file to record training in, for the viewer"
    )
    parser.add_argument(
        "--history-every", type=positive_int,
        help="epochs between recorded snapshots (default depends on the task)"
    )


def check_history_options(parser, args):
    """
    Reject --history-every without --history.

    Purpose: an interval with nothing to record would be silently ignored.

    Args:
        parser: argparse parser of the program.
        args: its parsed options.
    """
    if args.history_every and not args.history:
        parser.error("--history-every needs --history")


def check_load_options(parser, args, aliases=()):
    """
    Reject options that make no sense with --load.

    Purpose: a loaded model is not trained, so training options would be
    silently ignored.

    Args:
        parser: argparse parser of the program.
        args: its parsed options.
        aliases: other names the program accepts for --load.
    """
    if not args.load:
        return
    options = {word.split("=")[0] for word in sys.argv[1:]
               if word.startswith("--")}
    if options - {"--load", "--predict", *aliases} or not args.predict:
        parser.error("use --load together with --predict only")
