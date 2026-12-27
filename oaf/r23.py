"""Add weekly children of unobserved gap parents to V5.29 exposure.

Average the chance of a direct M3+ child over gap times and magnitudes.
Scale both incumbent hazards by the Gamma–Poisson hazard ratio, keeping
the learned relative M4+ risk.
"""

import numpy as np


def propose(x, p):
    data = x[["age", "start", "radius"]].to_numpy(dtype=float, na_value=np.nan)
    q = np.array(p, dtype=float, copy=True)
    use = (np.isfinite(data).all(axis=1) & (data[:, 0] > 0.)
           & (data[:, 1] > data[:, 0]) & (data[:, 2] > 0.))
    age, start, radius = data[use].T

    # Equal Omori exposure bins between cat_end and t0.
    gap = np.log1p((start - age) / (age + .05))
    lag = (start[:, None] + .05) * -np.expm1(-gap[:, None] * (np.arange(16) + .5) / 16.)

    # Rounded SCEDC 2014 ETAS parameters, central parents as in transfer.branch.
    # Approximate the short-lag time kernel by exponent one without taper.
    m = np.arange(30, 91) / 10.
    weight = np.exp(-2.36714 * (m - 3.))
    d = 10. ** -.31969 * np.exp(.74829 * (m - 2.95))
    amp = 10. ** -2.37312 * np.exp(1.50071 * (m - 2.95)) * np.pi / (.58924 * d ** .58924)
    local = amp * (1. - (1. + radius[:, None] ** 2 / d) ** -.58924)
    exposure = np.log1p(7. / (lag + 10. ** -2.70691))
    hit = -np.expm1(-exposure[:, :, None] * local[:, None, :])
    extra = gap * (hit @ (weight / weight.sum())).mean(axis=1)

    rate = 2. + np.log1p(age / .05)
    week = np.log1p(7. / (start + .05))
    scale = np.log1p((week + extra) / rate) / np.log1p(week / rate)
    with np.errstate(divide="ignore"):
        q[use] = -np.expm1(np.log1p(-q[use]) * scale[:, None])
    return q
