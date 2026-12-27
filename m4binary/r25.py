import numpy as np


def shift(x, p):
    """Halve M4+ odds at full weight using a constant log-odds adjustment."""
    return np.full(len(p), -np.log(2.0))
