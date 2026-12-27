"""Blend active-week M4+ risk with a Gutenberg–Richter prior for incomplete catalogs."""

import numpy as np


def propose(x, p):
    n3, mc = x[["n3", "mcat"]].to_numpy(dtype=float, na_value=np.nan).T
    q = np.array(p, dtype=float, copy=True)
    use = (n3 >= 1) & np.isfinite(mc) & (mc > 3.)

    # Below Mcat let detection fall as 10**(2*(M-Mcat)), so observed
    # density mirrors the b=1 falloff above Mcat. Integrate each tail
    # in units of the rate above Mcat.
    def tail(threshold):
        offset = threshold - mc[use]
        decay = 10. ** (-np.abs(offset))
        return np.where(offset >= 0, decay, 2. - decay)

    fraction = tail(4.) / tail(3.)
    # Poisson thinning of the weekly M3+ hazard gives a second M4+
    # forecast. Give equal weight to the learned branching forecast.
    with np.errstate(divide="ignore"):
        prior = -np.expm1(fraction * np.log1p(-q[use, 0]))
    q[use, 1] = .5 * (q[use, 1] + prior)
    return q
