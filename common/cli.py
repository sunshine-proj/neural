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


# Limits of the options of the block predictors (mlp_optimized,
# tcn_optimized, transformer); the C programs use the same.
MAX_BLOCK_WINDOW = 1000
MAX_AHEAD = 1000
MAX_HORIZON = 1000
MAX_EPOCHS = 1_000_000


def int_up_to(maximum):
    """
    Make an argparse type for whole numbers from 1 to a maximum.

    Purpose: reject sizes and counts the programs cannot handle.

    Args:
        maximum: largest accepted value.

    Returns:
        A function that parses the text of an option.
    """
    def parse(text):
        """
        Parse one option value.

        Purpose: the argparse type made by int_up_to.

        Args:
            text: argument as typed by the user.

        Returns:
            The parsed integer.

        Raises:
            argparse.ArgumentTypeError: if the value is out of range.
        """
        value = positive_int(text)
        if value > maximum:
            raise argparse.ArgumentTypeError(f"at most {maximum}: {text}")
        return value
    return parse


def add_ahead_option(parser):
    """
    Add --ahead.

    Purpose: shared by the classifiers of a time series.

    Args:
        parser: argparse parser.
    """
    parser.add_argument(
        "--ahead", type=int_up_to(MAX_AHEAD), metavar="K",
        help="classify the value K steps ahead instead of the next one, "
             f"1 to {MAX_AHEAD} (default: 1)")


def add_block_options(parser, default_window, minimum_window=1,
                      with_history=True):
    """
    Add the options shared by the networks that predict a block of values.

    Purpose: mlp_optimized, tcn_optimized and transformer offer the same
    data, training and model options; each adds its own size options.

    Args:
        parser: argparse parser of the program.
        default_window: default of --window.
        minimum_window: smallest accepted --window.
        with_history: False for a network the viewer cannot draw, which then
            has no --history options.
    """
    def window_size(text):
        """
        Parse the value of --window.

        Purpose: argparse type with the network's own minimum.

        Args:
            text: argument as typed by the user.

        Returns:
            The window length.

        Raises:
            argparse.ArgumentTypeError: if the value is out of range.
        """
        value = int_up_to(MAX_BLOCK_WINDOW)(text)
        if value < minimum_window:
            raise argparse.ArgumentTypeError(
                f"at least {minimum_window}: {text}")
        return value

    parser.add_argument(
        "--data", type=Path,
        help="time series to learn (default: data/timeseries.csv)")
    parser.add_argument(
        "--train-ratio", type=float, default=0.9,
        help="fraction used for training (default: 0.9)")
    parser.add_argument(
        "--window", type=window_size, default=default_window, metavar="N",
        help=f"past values per prediction, {minimum_window} to "
             f"{MAX_BLOCK_WINDOW} (default: {default_window})")
    parser.add_argument(
        "--horizon", type=int_up_to(MAX_HORIZON), default=10, metavar="H",
        help=f"values predicted at once, 1 to {MAX_HORIZON} (default: 10)")
    parser.add_argument(
        "--epochs", type=int_up_to(MAX_EPOCHS), default=30,
        help="passes over the training data (default: 30)")
    parser.add_argument(
        "--batch-size", type=positive_int, default=32,
        help="samples per update (default: 32)")
    parser.add_argument(
        "--learning-rate", type=float, default=0.001,
        help="Adam step size (default: 0.001)")
    parser.add_argument(
        "--seed", type=int, default=42,
        help="seed of the random initialization and order (default: 42)")
    parser.add_argument(
        "--grad-check", action="store_true",
        help="compare the backward pass with numerical gradients, no "
             "training")
    add_model_options(parser)
    add_forecast_option(parser)
    if with_history:
        add_history_options(parser)
    else:
        parser.set_defaults(history=None, history_every=None)


def check_block_options(parser, args):
    """
    Reject option combinations the block predictors cannot honour.

    Purpose: shared checks of mlp_optimized, tcn_optimized and transformer.

    Args:
        parser: argparse parser of the program.
        args: its parsed options.
    """
    check_load_options(parser, args)
    check_history_options(parser, args)
    if not 0.0 < args.learning_rate <= 10.0:
        parser.error("--learning-rate must be above 0 and at most 10")
    if args.grad_check and (args.predict or args.forecast or args.history):
        parser.error("--grad-check does not train a model to predict or "
                     "record")
