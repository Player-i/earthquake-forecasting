import numpy as np


def shift(x, p):
    """Sharpen weekly M4+ odds with an odd, Gaussian-damped logit kernel."""
    p = np.clip(np.asarray(p, dtype=float).reshape(-1), 1e-15, 1 - 1e-15)
    logit = np.log(p) - np.log1p(-p)
    return logit * np.exp(-0.5 * logit**2)
