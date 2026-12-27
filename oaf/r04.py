"""Reduce prior aftershock productivity for deeper mainshocks.

Use a linear transition from typical crustal thickness (35 km) to the
intermediate-depth boundary (70 km), where the productivity prior is
one quarter as large. Only the V5.29 prior count changes, so observed
M3+ events quickly outweigh depth. Apply the resulting hazard multiplier
to both thresholds to retain the learned relative hazards.
"""

import numpy as np


def propose(x, p):
    depth, n3 = x[["depth", "n3"]].to_numpy(dtype=float, na_value=np.nan).T
    use = np.isfinite(depth) & (depth > 35)
    prior_fraction = 1. - .75 * np.clip((depth[use] - 35.) / 35., 0., 1.)
    scale = (n3[use] + .25 * prior_fraction) / (n3[use] + .25)
    q = np.array(p, dtype=float, copy=True)
    with np.errstate(divide="ignore"):
        q[use] = -np.expm1(np.log1p(-q[use]) * scale[:, None])
    return q
