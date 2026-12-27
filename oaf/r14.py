"""Marginalize regular and burst productivity for each reported M3+ event.

Give each event half or twice its nominal future hazard with probabilities
2/3 and 1/3 so the mean stays fixed. Independent contributions make the
relative uncertainty shrink as counts grow. Apply the same mixture to both
learned hazards, leaving the depth-adjusted prior contribution unchanged.
"""

import numpy as np


def propose(x, p):
    n, depth = x[["n3", "depth"]].to_numpy(dtype=float, na_value=np.nan).T
    q = np.array(p, dtype=float, copy=True)
    use = np.isfinite(n) & (n > 0)
    z = np.where(np.isfinite(depth[use]), depth[use], 0.)
    prior = .25 * (1. - .75 * np.clip((z - 35.) / 35., 0., 1.))[:, None]
    count = n[use, None]

    # Average each event's survival probability before taking the product.
    with np.errstate(divide="ignore"):
        unit = np.log1p(-q[use]) / (count + prior)
        mixed = np.log1p((2. * np.expm1(.5 * unit) + np.expm1(2. * unit)) / 3.)
        q[use] = -np.expm1(prior * unit + count * mixed)
    return q
