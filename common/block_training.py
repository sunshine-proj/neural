"""
Training and gradient checking for the NumPy networks that predict a block
of values at once (mlp_optimized, tcn_optimized, transformer).

A model offers:
    params           dict from name to parameter array
    trainable        names of the parameters that gradient descent changes
    predict(windows) predictions of shape (samples, block) for windows of
                     shape (samples, window)
    gradients(windows, blocks)
                     (loss, grads): the mean squared error over all values
                     of the blocks, and its gradient for every trainable
                     parameter
    history_fields() the network's own fields of a history snapshot:
                     "weights" and "biases", or "convolutions"; needed only
                     when training is recorded

The C networks use block_training.c.
"""

import numpy as np

from common.history import History
from common.optimizer import Adam, clip_gradients

# Largest overall gradient norm, against a rare huge gradient.
CLIP_NORM = 1.0
# Progress is printed after the first epoch, every PRINT_EVERY epochs and
# after the last.
PRINT_EVERY = 5

GRAD_CHECK_SAMPLES = 4
GRAD_CHECK_EPSILON = 1e-5
GRAD_CHECK_TOLERANCE = 1e-5


def mean_error(model, windows, blocks):
    """
    Mean squared error of a model's predictions.

    Purpose: training and test error, and the loss of the gradient check.

    Args:
        model: a block model, see the module docstring.
        windows: shape (samples, window).
        blocks: the real values after each window, shape (samples, block).

    Returns:
        The mean squared error over all predicted values.
    """
    return np.mean((model.predict(windows) - blocks) ** 2)


def record_history(history, model, epoch, epochs, train_samples,
                   test_samples):
    """
    Write a snapshot of the model to the history file, if one is due.

    Purpose: let the viewer replay training. The loss is the mean squared
    error over all training samples with the weights being saved, and the
    validation loss the same over the test samples; the model adds its
    weights.

    Args:
        history: History to write to; may be disabled.
        model: a block model, see the module docstring.
        epoch: number of epochs trained so far.
        epochs: number of epochs the run will train.
        train_samples: (windows, blocks) the model learns from.
        test_samples: (windows, blocks) it does not learn from.
    """
    if not history.wanted(epoch, epochs):
        return
    history.write({
        "epoch": epoch,
        "loss": mean_error(model, *train_samples),
        "validation_loss": mean_error(model, *test_samples),
        **model.history_fields(),
    })


def train(model, train_samples, test_samples, epochs, batch_size,
          learning_rate, rng, history=None):
    """
    Train with shuffled mini-batches, Adam and gradient clipping.

    Purpose: shared training loop. The printed training error is the average
    over the epoch while the weights changed; the test error is measured with
    the weights at the end of the epoch. Snapshots go to the history, which
    the network has opened and given its header, and which is closed at the
    end.

    Args:
        model: a block model, see the module docstring.
        train_samples: (windows, blocks) to learn from.
        test_samples: (windows, blocks) to report the error on.
        epochs: passes over the training samples.
        batch_size: samples per update.
        learning_rate: Adam step size.
        rng: NumPy random generator for the order of the samples.
        history: History to record training in, or None.
    """
    windows, blocks = train_samples
    adam = Adam({name: model.params[name] for name in model.trainable},
                learning_rate)
    history = history or History()
    record_history(history, model, 0, epochs, train_samples, test_samples)

    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(windows))
        total_loss = 0.0

        for first in range(0, len(order), batch_size):
            batch = order[first:first + batch_size]
            loss, grads = model.gradients(windows[batch], blocks[batch])
            clip_gradients(grads, CLIP_NORM)
            adam.step(grads)
            total_loss += loss * len(batch)

        if epoch == 1 or epoch % PRINT_EVERY == 0 or epoch == epochs:
            print(f"Epoch {epoch:3d}/{epochs} | "
                  f"train MSE: {total_loss / len(windows):.6f} | "
                  f"test MSE: {mean_error(model, *test_samples):.6f}")
        record_history(history, model, epoch, epochs, train_samples,
                       test_samples)
    history.close()


def gradient_check(model, samples):
    """
    Compare the backward pass with numerical gradients.

    Purpose: verify a hand-written backward pass. Each trainable parameter
    is moved by a small step in both directions, and the change of the loss
    is compared with the gradient the model computed.

    Args:
        model: a block model, see the module docstring, with weights that
            make every gradient non-zero.
        samples: (windows, blocks); the first GRAD_CHECK_SAMPLES are used.

    Returns:
        True if the largest relative error is below GRAD_CHECK_TOLERANCE.
    """
    windows = samples[0][:GRAD_CHECK_SAMPLES]
    blocks = samples[1][:GRAD_CHECK_SAMPLES]
    _, grads = model.gradients(windows, blocks)
    worst, count = 0.0, 0

    for name in model.trainable:
        values = model.params[name]
        for index in np.ndindex(values.shape):
            saved = values[index]
            values[index] = saved + GRAD_CHECK_EPSILON
            plus = mean_error(model, windows, blocks)
            values[index] = saved - GRAD_CHECK_EPSILON
            minus = mean_error(model, windows, blocks)
            values[index] = saved

            numeric = (plus - minus) / (2.0 * GRAD_CHECK_EPSILON)
            analytic = grads[name][index]
            scale = max(abs(numeric) + abs(analytic), 1e-4)
            worst = max(worst, abs(numeric - analytic) / scale)
            count += 1

    passed = worst < GRAD_CHECK_TOLERANCE
    print(f"Gradient check over {count} parameters: max relative error "
          f"{worst:.3e} ({'PASS' if passed else 'FAIL'})")
    return passed
