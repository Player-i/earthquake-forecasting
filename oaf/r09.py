"""Adjust the productivity prior for the fraction of a rupture's aftershocks in the circle.

Approximate the spatial cloud by an isotropic 2D Cauchy distribution
centered on the forecast circle with scale half the Wells & Coppersmith
(1994) subsurface rupture length. If the local rate is a fraction f of a
Gamma-distributed total rate, its prior rate parameter becomes 2/f.
The reported count and elapsed exposure are already local. Change only
the prior rate in the V5.29 prediction, preserving the learned hazard ratio.
"""

import numpy as np


def propose(x, p):
    data = x[["mag", "radius", "age", "start"]].to_numpy(
        dtype=float, na_value=np.nan
    )
    mag, radius, age, start = data.T
    use = np.isfinite(data).all(axis=1) & (radius > 0) & (age > 0) & (start >= age)
    half_length = .5 * 10. ** (.59 * mag[use] - 2.44)  # km
    fraction = -np.expm1(-.5 * np.log1p((radius[use] / half_length) ** 2))

    elapsed = np.log1p(age[use] / .05)
    week = np.log1p(7. / (start[use] + .05))
    scale = np.log1p(week / (2. / fraction + elapsed)) / np.log1p(week / (2. + elapsed))
    q = np.array(p, dtype=float, copy=True)
    with np.errstate(divide="ignore"):
        q[use] = -np.expm1(np.log1p(-q[use]) * scale[:, None])
    return q
