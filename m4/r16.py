import numpy as np

from m4.model import combine, separate


def propose(x, p):
    """Raise M4+ risk after large mainshocks when smaller reports may be missing."""
    small, big = separate(p)
    mag, mc, n, m = x[["mag", "mcat", "n3", "n4"]].to_numpy(float).T
    mc = np.where(np.isfinite(mc), np.clip(mc, 3, 6), 3)

    # Two prior marks from b=1 with detection odds 10**(2*(M-Mcat)).
    share = np.arctan(10.0 ** (mc - 4)) / np.arctan(10.0 ** (mc - 3))
    fraction = (m + 2 * share) / (n + 2)

    # Apply at most half the log hazard correction relative to complete
    # reporting. The weight peaks for a lone M4+ report after M6+.
    weight = (m > 0) * np.clip(mc - 3, 0, 1) * np.clip(mag - 5, 0, 1) / (n + 1)
    scale = np.maximum(fraction / 0.1, 1) ** weight
    with np.errstate(divide="ignore"):
        adjusted = -np.expm1(scale * np.log1p(-big))
    return combine(small, adjusted)
