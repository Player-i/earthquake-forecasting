"""Blend learned M4+ risk with a detection-adjusted Gutenberg–Richter forecast."""

import numpy as np

from m4.model import combine, separate


def propose(x, p):
    small, big = separate(p)
    mc = x.mcat.to_numpy(float)
    use = np.isfinite(mc) & (mc > 3.5)
    # With b=1 and detection odds 10**(2*(M-Mcat)), the recorded
    # rate above t is proportional to atan(10**(Mcat-t)).
    fraction = (np.arctan(10. ** (mc[use] - 4.)) /
                np.arctan(10. ** (mc[use] - 3.)))
    with np.errstate(divide="ignore"):
        prior = -np.expm1(fraction * np.log1p(-p[use, 0]))
    adjusted = big.copy()
    adjusted[use] = .5 * (big[use] + prior)
    return combine(small, adjusted)
