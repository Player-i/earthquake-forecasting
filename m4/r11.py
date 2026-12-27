import numpy as np

from m4.model import combine, separate


def propose(x, p):
    """Scale M4+ hazard by anomalous ETAS productivity in persistent sequences."""
    small, big = separate(p)
    n, m, mc, age, start = x[["n3", "n4", "mcat", "age", "start"]].to_numpy(float).T

    # Expected M4+ share under b=1 and smooth detection as in round 2.
    share = np.arctan(10.0 ** (mc - 4)) / np.arctan(10.0 ** (mc - 3))
    # Two ETAS source bins with alpha=0.8, holding the M3+ count fixed.
    extra = 10.0 ** 0.8 - 1
    ratio = (n + extra * m) / (n + extra * n * share)

    # Shrink toward the incumbent when Omori projects few shocks next week.
    expected = n * np.log1p(7 / (start + 0.01)) / np.log1p(age / 0.01)
    scale = 1 + expected / (1 + expected) * (ratio - 1)
    with np.errstate(divide="ignore"):
        adjusted = -np.expm1(scale * np.log1p(-big))
    return combine(small, adjusted)
