"""Shrink M4+ risk when many detected M3+ events have yielded no M4+.

Center a beta prior on the detectable Gutenberg–Richter fraction (b=1)
with two prior M4+ events, as in r03. With zero successes, the posterior
mean divided by the prior mean is 2 / (2 + expected). Average this tilt
with unity to retain half the learned conditional hazard even in swarms.
"""

import numpy as np


def propose(x, p):
    data = x[["n3", "n4", "mcat"]].to_numpy(dtype=float, na_value=np.nan)
    n3, n4, mc = data.T
    q = np.array(p, dtype=float, copy=True)
    use = (np.isfinite(data).all(axis=1) & (n3 > 0) & (n4 == 0)
           & (mc < 4.) & (q[:, 0] > q[:, 1]))
    expected = n3[use] * 10. ** (np.maximum(3., mc[use]) - 4.)
    scale = .5 + 1. / (2. + expected)
    active, large = q[use].T
    q[use, 1] = active * -np.expm1(scale * np.log1p(-large / active))
    return q
