"""Extend the Omori continuation adjustment to overlapping, revised search regions.

Require a majority overlap, unchanged depth limits and no losses in
either magnitude bin. Shrink the day-two rate ratio by one event plus
the count expected outside the shared area under uniform density.
Scale both hazards together to retain the learned M4+ hazard ratio.
"""

import numpy as np


def propose(x, p):
    fields = ["age", "prior_age", "n3", "prior_n3", "n4", "prior_n4",
              "prior_match", "prior_overlap", "min_depth", "prior_min_depth",
              "max_depth", "prior_max_depth", "min_mag", "prior_min_mag"]
    data = x[fields].to_numpy(dtype=float, na_value=np.nan)
    (age, early, n, n0, m, m0, match, overlap, low, low0, high, high0,
     mag, mag0) = data.T
    use = (np.isfinite(data).all(axis=1) & (match == 0)
           & (overlap > .5) & (overlap <= 1)
           & (age >= 1.5) & (age <= 2.5) & (early >= .5) & (early <= 1.1)
           & (low == low0) & (high == high0) & (mag <= 3) & (mag0 <= 3)
           & (n > 0) & (m0 >= 0) & (m >= m0) & (n0 >= m0)
           & (n - m >= n0 - m0))
    share = 1. - np.log1p(early[use] / .05) / np.log1p(age[use] / .05)
    shrink = 1. + n[use] * (1. - overlap[use])
    ratio = (n[use] - n0[use] + shrink) / (n[use] * share + shrink)
    scale = np.clip(ratio, .5, 2.)
    q = np.array(p, dtype=float, copy=True)
    with np.errstate(divide="ignore"):
        q[use] = -np.expm1(np.log1p(-q[use]) * scale[:, None])
    return q
