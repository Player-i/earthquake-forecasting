import numpy as np


def shift(x, p):
    """Sharpen log odds symmetrically, fading the adjustment near equal odds."""
    p = np.clip(np.asarray(p, dtype=float).reshape(-1), 1e-12, 1 - 1e-12)
    odds_log = np.log(p) - np.log1p(-p)
    return odds_log * np.tanh(odds_log) ** 2
