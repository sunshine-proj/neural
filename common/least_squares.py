"""
Linear least squares, shared by the Python networks.

The C networks solve the same problem by hand in least_squares.c.
"""

import numpy as np


def fit_linear(inputs, targets, ridge=0.0):
    """
    Find the weights and bias with the least squared error.

    Purpose: train a linear model, targets = inputs @ weights + bias, in one
    step. NumPy's lstsq uses a stable decomposition: the normal equations
    would square the condition number, which for a smooth series is too much
    for double precision. Directions in which the inputs are linearly
    dependent get no weight, so a constant series still gives a usable model.

    With ridge > 0 the quantity minimized is the mean squared error plus
    ridge times the sum of the squared weights (not the bias). That keeps the
    weights small: an exact fit can need huge weights that cancel each other
    and amplify any error in the inputs. The penalty is added as one extra
    equation per weight, sqrt(ridge * samples) * weight = 0.

    Args:
        inputs: shape (samples, features).
        targets: shape (samples,) or (samples, outputs).
        ridge: penalty on the squared weights, at least 0.

    Returns:
        (weights, bias): weights of shape (features,) or (features,
        outputs), bias a number or shape (outputs,).
    """
    samples, features = inputs.shape
    equations = np.column_stack([inputs, np.ones(samples)])
    if ridge > 0.0:
        penalty = np.sqrt(ridge * samples) * np.eye(features + 1)[:features]
        equations = np.vstack([equations, penalty])
        targets = np.concatenate(
            [targets, np.zeros((features,) + targets.shape[1:])])
    solution = np.linalg.lstsq(equations, targets, rcond=None)[0]
    return solution[:-1], solution[-1]
