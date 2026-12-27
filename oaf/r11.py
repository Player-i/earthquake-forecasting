"""Blend V3 and climbed conditional M4+ odds within active weeks.

The incumbent starts with V3 magnitude odds. Move halfway toward climbed
on the log-odds scale, retaining subsequent corrections and weekly M3+
activity. Skip saturated forecasts where relative odds are undefined.
"""

import numpy as np


def propose(x, p):
    v3, v4, c3, c4 = x[["v33", "v34", "climbed3", "climbed4"]].to_numpy(float).T
    q = np.array(p, dtype=float, copy=True)
    use = (v3 > v4) & (v4 > 0) & (c3 > c4) & (c4 > 0) & (q[:, 0] > 0)
    activity, large = q[use].T

    # Conditional odds are P(M4+) / P(M3+ only). Split the square root
    # of the odds ratio across the two classes before renormalizing.
    big = large * np.sqrt(c4[use] * (v3[use] - v4[use]))
    small = (activity - large) * np.sqrt(v4[use] * (c3[use] - c4[use]))
    q[use, 1] = activity * (big / (big + small))
    return q
