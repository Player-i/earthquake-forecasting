import numpy as np


def shift(x, p):
    """Discount incomplete M4 detection and credit rich catalogs with few M3+ events."""
    mc, n3, count = x[["mcat", "n3", "cat_count"]].to_numpy(float).T
    gap = 0.15 * np.logaddexp(0.0, (mc - 3.95) / 0.15)
    richness = np.log1p(count / (10.0 * (n3 + 1.0)))
    hidden = 1.5 * np.tanh(richness) / (1.0 + n3 / 4.0)
    return hidden - np.log(10.0) * gap
