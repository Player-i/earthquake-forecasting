import numpy as np


def shift(x, p):
    """Sharpen weekly M4+ odds around a fixed 10% risk via symmetric beta calibration."""
    q = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    return np.log(q) - np.log1p(-q) - np.log(0.1 / 0.9)
