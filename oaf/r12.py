"""Add independent background earthquakes to the weekly sequence forecast.

Use the SCEDC M3+ immigrant rate per square km per day and Gutenberg–Richter
slope from results/stockman/fits/30_2014.json. The Poisson hazard grows
with circle area. Multiplying no-event probabilities leaves the learned
sequence component intact and has the largest relative effect in quiet weeks.
"""

import numpy as np


def propose(x, p):
    radius = x["radius"].to_numpy(dtype=float, na_value=np.nan)
    use = np.isfinite(radius) & (radius > 0.)
    mu = 10. ** -6.59960339055393
    beta = 2.367138682229099
    weekly = 7. * np.pi * radius[use] ** 2 * mu
    background = weekly[:, None] * np.array([1., np.exp(-beta)])

    q = np.array(p, dtype=float, copy=True)
    with np.errstate(divide="ignore"):
        q[use] = -np.expm1(np.log1p(-q[use]) - background)
    return q
