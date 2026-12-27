"""Shrink the local magnitude tail toward a completeness-adjusted b=1 law."""

import numpy as np


def shift(x, p):
    """Return a bounded weekly M4+ log-odds increment from nested mark ratios."""
    n3, n4, n5, n6 = (
        x[name].fillna(0).to_numpy(dtype=float).clip(min=0)
        for name in ("n3", "n4", "n5", "n6")
    )
    mc = x["mcat"].fillna(3).to_numpy(dtype=float)

    def tail(total, large, threshold):
        span = np.clip(threshold - mc, 0.0, 1.0)
        expected = 10.0 ** (-span)
        # Add 30 equivalent observations to damp isolated large events.
        ratio = (large + 30.0 * expected) / ((total + 30.0) * expected)
        return span * np.log(ratio)

    score = tail(n3, n4, 4) + 0.5 * tail(n4, n5, 5) + 0.25 * tail(n5, n6, 6)
    return 0.85 * np.tanh(score / 0.85)
