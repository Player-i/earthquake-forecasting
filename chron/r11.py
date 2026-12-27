import numpy as np
from scipy.special import expit


def forecast(x):
    """Adjust weekly M4+ hazard for recovering detection near the magnitude cutoff."""
    p = np.clip(np.asarray(x["climbed4"], dtype=float), 0.0, 1.0 - 1e-15)
    mc = np.clip(np.asarray(x["mcat"], dtype=float), 0.0, 9.0)
    age = np.clip(np.asarray(x["age"], dtype=float), 0.01, 1e6)

    # Integrate a smooth detection curve over M4+ magnitudes with GR b=1.
    offsets = np.arange(0.05, 4.0, 0.1)
    weights = 10.0 ** (-offsets)
    weights /= weights.sum()
    # Assume detection is 95% at completeness and recovers as coda fades.
    midpoint = mc - 0.3
    recovery = np.minimum(0.5, 0.3 * np.log10(1.0 + 3.5 / age))
    delta = 4.0 + offsets - midpoint[:, None]
    current = expit(delta / 0.1) @ weights
    future = expit((delta + recovery[:, None]) / 0.1) @ weights

    # Shrink the correction because the learned transfer can absorb some bias.
    scale = np.sqrt(np.clip(future / np.maximum(current, 1e-12), 1.0, 4.0))
    return -np.expm1(scale * np.log1p(-p))
