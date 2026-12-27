import numpy as np


def forecast(x):
    """Pool M4+ probabilities with Cauchy weights around the median log odds."""
    p = x[["climbed4", "etas4", "v34", "v5294"]].to_numpy(dtype=float)
    p = np.clip(p, 1e-8, 1.0 - 1e-8)
    logits = np.log(p) - np.log1p(-p)
    center = np.median(logits, axis=1, keepdims=True)
    # A factor of three in odds halves a model's influence.
    weights = 1.0 / (1.0 + ((logits - center) / np.log(3.0)) ** 2)
    pooled = np.average(logits, axis=1, weights=weights)
    return 1.0 / (1.0 + np.exp(-pooled))
