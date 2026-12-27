"""Pool active M3+ probabilities with V3 while preserving conditional M4+ risk."""

import numpy as np


def propose(x, p):
    n, v3 = x[["n3", "v33"]].to_numpy(dtype=float, na_value=np.nan).T
    q = np.array(p, dtype=float, copy=True)
    use = (np.isfinite(n) & (n >= 1) & (v3 >= 0.) & (v3 <= 1.) & (q[:, 0] > 0.))

    # Give V3 at most a quarter of the weight. Reconstructed histories
    # carry less weight as direct evidence of local productivity grows.
    activity, large = q[use].T
    pooled = activity + (v3[use] - activity) / (3. + n[use])
    q[use, 0] = pooled
    q[use, 1] = pooled * (large / activity)
    return q
