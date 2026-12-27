"""Raise conditional M4+ odds for recent excess M4+ activity.

The incumbent already adjusts for M3+ arrivals. Under random magnitude
assignment the expected share of M4+ arrivals in the later interval
equals the observed M3+ share. Shrink that share toward Omori decay
with the same two pseudo-events as r02, then allow one pseudo-M4+
to damp the odds update. Require nondecreasing counts in both bins.
"""

import numpy as np


def propose(x, p):
    fields = ["age", "prior_age", "prior_match", "n3", "prior_n3", "n4", "prior_n4"]
    data = x[fields].to_numpy(dtype=float, na_value=np.nan)
    age, early, match, n, n0, m, m0 = data.T
    q = np.array(p, dtype=float, copy=True)
    use = (np.isfinite(data).all(axis=1) & (match == 1)
           & (age >= 1.5) & (age <= 2.5) & (early >= .5) & (early <= 1.1)
           & (m > m0) & (m0 >= 0) & (n0 >= m0) & (n - m >= n0 - m0)
           & (q[:, 0] > 0))
    omori = 1. - np.log1p(early[use] / .05) / np.log1p(age[use] / .05)
    share = (n[use] - n0[use] + 2. * omori) / (n[use] + 2.)
    expected = m[use] * share
    tilt = np.clip((m[use] - m0[use] + 1.) / (expected + 1.), 1., 2.)

    activity, large = q[use].T
    weighted = large * tilt
    q[use, 1] = activity * (weighted / (weighted + (activity - large)))
    return q
