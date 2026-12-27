import numpy as np


def shift(x, p):
    """Boost weekly M4+ odds for complete, active sequences short of b=1 expectations."""
    n3 = np.asarray(x["n3"], dtype=float)
    n4 = np.asarray(x["n4"], dtype=float)
    mcat = np.asarray(x["mcat"], dtype=float)

    # One in ten M3+ events reaches M4 under Gutenberg–Richter with b=1.
    expected = 0.1 * n3
    shortfall = np.maximum(expected - n4, 0.0)
    deficit = shortfall**2 / (1.0 + 0.9 * expected + shortfall**2)
    completeness = 0.5 * (1.0 - np.tanh((mcat - 3.1) / 0.3))
    activity = n3 / (n3 + 5.0)
    boost = completeness * activity * deficit / np.sqrt(1.0 + n4)
    return np.where(np.isfinite(boost), boost, 0.0)
