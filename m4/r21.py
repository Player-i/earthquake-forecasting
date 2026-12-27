"""Mix slow and fast Omori decay for conditional M3-only persistence."""

import numpy as np

from m4.model import combine, separate


def propose(x, p):
    small, big = separate(p)
    mag, n, age, start = x[["mag", "n3", "age", "start"]].to_numpy(float).T
    past = np.log1p(age / 0.01)
    future = np.log1p(7 / (start + 0.01))

    # Slow-decay odds are the harmonic mean of self-similar rupture area
    # relative to M6 and the p=1 projection of reported M3+ events.
    area = 10.0 ** (mag - 6)
    count = n * future / past
    odds = 2 * area * count / (area + count)

    # Compare future/past exposure with p=1 for p=0.95 and p=1.05.
    d = np.array([0.05, -0.05])[:, None]
    ratio = np.exp(d * np.log1p(start / 0.01)) * np.expm1(d * future) / np.expm1(d * past)
    scale = ratio * past / future
    with np.errstate(divide="ignore"):
        slow, fast = -np.expm1(scale * np.log1p(-np.clip(small, 0, 1)))
    return combine((odds * slow + fast) / (1 + odds), big)
