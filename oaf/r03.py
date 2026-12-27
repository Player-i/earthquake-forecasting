"""Update learned conditional M4+ odds after at least two reported M4+ events.

For b=1 the expected M4+ fraction among detected M3+ events rises with
the completeness threshold. Two prior M4+ events shrink the observed to
expected ratio toward one. At Mcat >= 4 the counts cannot identify a tilt.
"""

import numpy as np


def propose(x, p):
    n3, n4, mc = x[["n3", "n4", "mcat"]].to_numpy(float).T
    q = np.array(p, dtype=float, copy=True)
    use = (n4 >= 2) & (mc < 4) & (q[:, 0] > 0)
    expected = n3[use] * 10. ** (np.maximum(3., mc[use]) - 4.)
    tilt = (n4[use] + 2.) / (expected + 2.)

    # Reweight the two active-week classes while preserving total activity.
    p3, p4 = q[use].T
    big = p4 * tilt
    q[use, 1] = p3 * (big / (big + (p3 - p4)))
    return q
