"""Discount early Omori exposure for transient incompleteness after M6+ shocks."""

import numpy as np


def propose(x, p):
    data = x[["age", "start", "mag", "mcat"]].to_numpy(dtype=float, na_value=np.nan)
    age, start, mag, mc = data.T
    q = np.array(p, dtype=float, copy=True)
    # Mc(t) = Mmain - 4.5 - 0.75 log10(t in days). Require recovery
    # to the local M3+ completeness floor before the forecast starts.
    recovery = 10. ** ((mag - 4.5 - np.maximum(3., mc)) / .75)
    use = (np.isfinite(data).all(axis=1) & (mag >= 6.) & (age > 0.)
           & (start >= age) & (recovery <= start))

    # Integrate the missed fraction under b=1 in equal Omori exposure bins.
    duration = recovery[use]
    early = np.log1p(np.minimum(age[use], duration) / .05)
    t = .05 * np.expm1(early[:, None] * ((np.arange(32) + .5) / 32.))
    lost = early * (1. - (t / duration[:, None]) ** .75).mean(axis=1)

    # Discount half the estimated loss in the V5.29 posterior rate.
    # Use the same multiplier for both learned hazards.
    rate = 2. + np.log1p(age[use] / .05)
    week = np.log1p(7. / (start[use] + .05))
    scale = np.log1p(week / (rate - .5 * lost)) / np.log1p(week / rate)
    with np.errstate(divide="ignore"):
        q[use] = -np.expm1(np.log1p(-q[use]) * scale[:, None])
    return q
