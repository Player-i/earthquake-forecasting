import numpy as np
from scipy.stats import ncx2

from m4.model import combine, separate
from oaf.panel import angle


def propose(x, p):
    """Scale M3-only hazard by the change in circle retention as aftershocks spread."""
    small, big = separate(p)
    mag, radius, age, start = x[["mag", "radius", "age", "start"]].to_numpy(float).T
    offset = 111.12 * angle(*x[["lat", "lon", "reg_lat", "reg_lon"]].to_numpy(float).T)
    length = 10.0 ** (0.59 * mag - 2.44)

    def retained(t):
        # Isotropic Gaussian with day-one RMS radius of one rupture length.
        sigma = length * t**0.1 / np.sqrt(2)
        return ncx2.cdf((radius / sigma)**2, 2, (offset / sigma)**2)

    # Evaluate at the Omori median times (t + 0.01 days). Observations
    # already lie inside the circle, so only relative leakage matters.
    past = retained(np.sqrt(0.01 * (age + 0.01)))
    future = retained(np.sqrt((start + 0.01) * (start + 7.01)))
    ratio = np.divide(future, past, out=np.ones_like(past), where=past > 0)
    return combine(1 - (1 - small)**np.minimum(ratio, 1), big)
