"""Shrink conditional M3-only hazard for unusually close mainshock pairs."""

import numpy as np

from m4.model import combine, separate


def propose(x, p):
    small, big = separate(p)
    mag, peak, mc, n, m = x[["mag", "cat_maxmag", "mcat", "n3", "n4"]].to_numpy(float).T
    # Under b=1, how often would n recorded marks all miss this peak?
    floor = np.clip(np.nan_to_num(mc, nan=3.0), 3.0, 4.0)
    eligible = (m >= 1) & np.isfinite(peak) & (peak >= 4)
    peak = np.where(eligible, peak, 4.0)
    miss = (1 - 10.0 ** (floor - peak)) ** n

    # Weight by the pair's seismic moment ratio to the power 1/3.
    close = 10.0 ** (-0.5 * np.abs(mag - peak))
    shrink = np.where(eligible, 0.45 * close * miss, 0.0)
    adjusted = np.where(shrink > 0, 1 - (1 - small) ** (1 - shrink), small)
    return combine(adjusted, big)
