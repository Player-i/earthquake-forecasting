"""Adjust weekly hazards for excess M3+ activity since the earlier release.

Under Omori decay with exponent one and the V5.29 offset of 0.05 days,
the share of events expected after the first release is the share of
integrated exposure in that interval. Shrink the observed/expected ratio
toward one with two pseudo-events and bound it to limit catalog revisions.
Scaling both hazards equally preserves the learned M4/M3 hazard ratio.
"""

import numpy as np


def propose(x, p):
    age, n, first_age, first_n, match = x[
        ["age", "n3", "prior_age", "prior_n3", "prior_match"]
    ].to_numpy(dtype=float, na_value=np.nan).T
    use = ((match == 1) & (age >= 1.5) & (age <= 2.5)
           & (first_age >= .5) & (first_age <= 1.1)
           & (first_n >= 0) & (first_n <= n) & (n > 0))
    share = 1 - np.log1p(first_age[use] / .05) / np.log1p(age[use] / .05)
    observed = n[use] - first_n[use]
    expected = n[use] * share
    scale = np.clip((observed + 2) / (expected + 2), .5, 2.)

    q = np.array(p, dtype=float, copy=True)
    q[use] = 1 - (1 - q[use]) ** scale[:, None]
    return q
