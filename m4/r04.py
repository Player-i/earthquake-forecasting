"""Scale M4+ odds by rupture length, shrinking the adjustment as M3+ counts grow."""

import numpy as np

from m4.model import combine, separate


def propose(x, p):
    small, big = separate(p)
    mag, radius, count = x[["mag", "radius", "n3"]].to_numpy(float).T
    # Wells & Coppersmith (1994) subsurface length in km, capped at the
    # forecast diameter. Use an M5.5 rupture as the neutral reference.
    length = np.minimum(10.0 ** (0.59 * mag - 2.44), 2 * radius)
    reference = 10.0 ** (0.59 * 5.5 - 2.44)
    weight = 5.0 / (5.0 + count)
    factor = (length / reference) ** weight
    adjusted = big * factor / ((1 - big) + big * factor)
    return combine(small, adjusted)
