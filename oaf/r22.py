"""Raise weekly hazards for new small-shock reports in otherwise quiet sequences."""

import numpy as np


def propose(x, p):
    fields = ["age", "prior_age", "prior_match", "n3", "prior_n3",
              "cat_count", "prior_count"]
    data = x[fields].to_numpy(dtype=float, na_value=np.nan)
    age, early, match, n, n0, total, total0 = data.T
    q = np.array(p, dtype=float, copy=True)

    # Difference matched catalogs to cancel persistent foreshocks. Require
    # stable M3+ silence and positive growth in the remaining reports.
    small, small0 = total - n, total0 - n0
    use = (np.isfinite(data).all(axis=1) & (match == 1)
           & (age >= 1.5) & (age <= 2.5) & (early >= .5) & (early <= 1.1)
           & (n == 0) & (n0 == 0) & (small0 >= 0) & (small > small0))

    # At b=1, nine M2–3 events correspond to one M3+ event. Saturate
    # this proxy at half an event to limit revisions and unknown thresholds.
    proxy = (small[use] - small0[use]) / 9.
    scale = 1. + (proxy / (1. + 2. * proxy)) / .25
    with np.errstate(divide="ignore"):
        q[use] = -np.expm1(np.log1p(-q[use]) * scale[:, None])
    return q
