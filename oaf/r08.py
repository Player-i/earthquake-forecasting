"""Raise weekly hazards for sequences with near-mainshock-sized companions.

Estimate the number of reported M4+ events within half a magnitude of
the mainshock or larger. Such events can trigger their own aftershocks
later in the sequence. The incumbent already uses the total count, so
allow one expected companion to raise both hazards by 25%, with a 50%
upper bound even for a swarm.
"""

import numpy as np


def propose(x, p):
    counts = x[["mag", "n4", "n5"]].to_numpy(dtype=float, na_value=np.nan)
    mag, n4, n5 = counts.T
    use = np.isfinite(counts).all(axis=1) & (n4 > 0) & (n4 >= n5) & (n5 >= 0)
    cutoff = np.maximum(4., mag[use] - .5)

    # Gutenberg–Richter b=1 tail fractions conditional on each disjoint bin.
    frac4 = np.maximum(0., (10. ** (4. - cutoff) - .1) / .9)
    frac5 = 10. ** (5. - np.maximum(5., cutoff))
    near = (n4[use] - n5[use]) * frac4 + n5[use] * frac5
    scale = 1. + .5 * near / (1. + near)
    q = np.array(p, dtype=float, copy=True)
    with np.errstate(divide="ignore"):
        q[use] = -np.expm1(np.log1p(-q[use]) * scale[:, None])
    return q
