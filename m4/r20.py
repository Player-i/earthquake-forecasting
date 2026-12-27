"""Mix in a quiet week for intermediate Omori productivity after an early burst."""

import numpy as np


def propose(x, p):
    mag, mc, n, age, start = x[["mag", "mcat", "n3", "age", "start"]].to_numpy(float).T
    # Integrated p=1 Omori rate with c=0.01 day. Allow at most one
    # chance in four of extinction, peaking at one expected weekly report.
    expected = n * np.log1p(7 / (start + 0.01)) / np.log1p(age / 0.01)
    quiet = expected / (1 + expected) ** 2

    # A larger parent or a rich sequence supports continuation. Under
    # b=1, correct the count for missing reports below completeness.
    mc = np.where(np.isfinite(mc), mc, 3.0)
    count = n * 10.0 ** np.clip(mc - 3, 0, 2)
    quiet /= (1 + 10.0 ** (mag - 6)) * (1 + count / 10)
    return p * (1 - quiet[:, None])
