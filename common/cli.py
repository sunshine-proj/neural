"""Command-line helpers shared by the Python networks."""

import argparse
import sys
from pathlib import Path

# Largest number of values the --forecast option may ask for.
MAX_FORECAST_STEPS = 100_000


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


def forecast_steps(text):
    """
    Parse the value of --forecast.

    Purpose: argparse type that accepts 1 to MAX_FORECAST_STEPS values.

    Args:
        text: argument as typed by the user.

    Returns:
        The number of values to forecast.

    Raises:
        argparse.ArgumentTypeError: if the value is out of range.
    """
    steps = positive_int(text)
    if steps > MAX_FORECAST_STEPS:
        raise argparse.ArgumentTypeError(
            f"at most {MAX_FORECAST_STEPS} values: {text}"
        )
    return steps


def add_forecast_option(parser):
    """
    Add the --forecast option.

    Purpose: every next-value predictor offers it in the same way.

    Args:
        parser: argparse parser of the program.
    """
    parser.add_argument(
        "--forecast", type=forecast_steps, metavar="N",
        help="forecast N values after the end of the data, each from the "
             "ones before"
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
    silently ignored. --forecast is allowed: it continues the --predict data.

    Args:
        parser: argparse parser of the program.
        args: its parsed options.
        aliases: other names the program accepts for --load.
    """
    if not args.load:
        return
    options = {word.split("=")[0] for word in sys.argv[1:]
               if word.startswith("--")}
    allowed = {"--load", "--predict", "--forecast", *aliases}
    if options - allowed or not args.predict:
        parser.error("use --load together with --predict only")
