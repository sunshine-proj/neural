"""
Adam optimizer and gradient clipping, shared by the NumPy networks.

Parameters and gradients are dictionaries from name to array, so these work
for any network. The C networks use optimizer.c.
"""

import numpy as np

ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPSILON = 1e-8


class Adam:
    """Adam: gradient steps scaled by the running size of each gradient."""

    def __init__(self, params, learning_rate):
        """
        Prepare Adam for a set of parameters.

        Purpose: create the running averages before training.

        Args:
            params: dict from name to parameter array, updated in place.
            learning_rate: step size.
        """
        self.params = params
        self.learning_rate = learning_rate
        self.m = {name: np.zeros_like(value) for name, value in params.items()}
        self.v = {name: np.zeros_like(value) for name, value in params.items()}
        self.step_count = 0

    def step(self, grads):
        """
        Apply one Adam step.

        Purpose: move every parameter against its gradient, so all
        parameters learn at a similar pace.

        Args:
            grads: dict from name to gradient, shaped like the parameters.
        """
        self.step_count += 1
        correction1 = 1.0 - ADAM_BETA1 ** self.step_count
        correction2 = 1.0 - ADAM_BETA2 ** self.step_count

        for name, value in self.params.items():
            g = grads[name]
            self.m[name] = ADAM_BETA1 * self.m[name] + (1.0 - ADAM_BETA1) * g
            self.v[name] = (ADAM_BETA2 * self.v[name]
                            + (1.0 - ADAM_BETA2) * g * g)
            value -= (self.learning_rate * (self.m[name] / correction1)
                      / (np.sqrt(self.v[name] / correction2) + ADAM_EPSILON))


def clip_gradients(grads, max_norm):
    """
    Limit the overall gradient norm.

    Purpose: prevent a rare huge gradient from wrecking the weights.

    Args:
        grads: dict from name to gradient array, scaled in place.
        max_norm: largest allowed L2 norm over all gradients together.
    """
    norm = np.sqrt(sum(np.sum(g * g) for g in grads.values()))
    scale = max_norm / (norm + 1e-6)
    if scale < 1.0:
        for g in grads.values():
            g *= scale
