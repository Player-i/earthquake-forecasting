import numpy as np

from m4.model import combine, separate


def propose(x, p):
    """Restore learned M3-only risk when incomplete reporting may explain low counts."""
    small, big = separate(p)
    learned, _ = separate(x[["climbed3", "climbed4"]].to_numpy(float))
    mc, n = x[["mcat", "n3"]].to_numpy(float).T

    # For b=1, estimate the fraction of M3–4 shocks below completeness.
    missing = (1 - 10.0 ** (-np.clip(mc - 3, 0, 1))) / 0.9
    weight = missing * 4 / (4 + n)
    return combine(small + weight * np.maximum(learned - small, 0), big)
