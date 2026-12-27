"""Pool conditional M4+ hazards when multiple M5+ parents exceed Gutenberg–Richter expectations."""

import numpy as np


def propose(x, p):
    data = x[["n4", "n5", "mcat"]].to_numpy(dtype=float, na_value=np.nan)
    n4, n5, mc = data.T
    q = np.array(p, dtype=float, copy=True)
    use = (np.isfinite(data).all(axis=1) & (n4 >= n5) & (n5 >= 2)
           & (mc < 5.) & (q[:, 0] > q[:, 1]))

    # For b=1, condition on the M4+ count above the completeness floor.
    # One prior M5+ parent shrinks the relative abundance toward unity.
    expected = n4[use] * 10. ** (np.maximum(4., mc[use]) - 5.)
    ratio = np.maximum(1., (n5[use] + 1.) / (expected + 1.))

    # Harmonic mean of the learned and parent-scaled hazards limits the
    # increase to a factor of two. Condition on activity to retain nesting.
    scale = 2. * ratio / (1. + ratio)
    active, large = q[use].T
    q[use, 1] = active * -np.expm1(scale * np.log1p(-large / active))
    return q
