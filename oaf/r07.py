"""Scale the M3+ productivity prior by mainshock magnitude while holding M4+ fixed.

Use the square root of the b=1 productivity ratio relative to M5. Bound
the change to a factor of two and apply it only to the depth-adjusted
pseudo-count. The reported M3+ count then controls the amount of shrinkage.
"""

import numpy as np


def propose(x, p):
    mag, n3, depth = x[["mag", "n3", "depth"]].to_numpy(
        dtype=float, na_value=np.nan
    ).T
    q = np.array(p, dtype=float, copy=True)
    use = np.isfinite(mag) & np.isfinite(n3) & (n3 >= 0) & (q[:, 1] < 1.)
    z = np.where(np.isfinite(depth[use]), depth[use], 0.)
    prior = .25 * (1. - .75 * np.clip((z - 35.) / 35., 0., 1.))
    factor = np.clip(10. ** (.5 * (mag[use] - 5.)), .5, 2.)
    scale = (n3[use] + prior * factor) / (n3[use] + prior)

    # Adjust the hazard conditional on no M4+ event. Recombining the
    # two disjoint classes keeps the unchanged learned M4+ risk nested.
    p3, p4 = q[use].T
    small = (p3 - p4) / (1. - p4)
    with np.errstate(divide="ignore"):
        adjusted = -np.expm1(scale * np.log1p(-small))
    q[use, 0] = p4 + (1. - p4) * adjusted
    return q
