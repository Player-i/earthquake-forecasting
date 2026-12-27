import numpy as np
from scipy.special import logit


def shift(x, p):
    """Sharpen weekly M4+ odds by doubling log odds at full weight."""
    return logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6))
