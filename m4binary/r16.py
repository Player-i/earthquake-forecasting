import numpy as np


def shift(x, p):
    """Shrink weekly M4+ log odds toward zero with a bounded, symmetric shift."""
    prob = np.clip(np.asarray(p, dtype=float).reshape(-1), 1e-12, 1 - 1e-12)
    log_odds = np.log(prob) - np.log1p(-prob)
    return -np.tanh(log_odds / 3.0)
