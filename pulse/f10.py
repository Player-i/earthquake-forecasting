"""A late dominant moment pulse or several closely spaced pulses may
signal renewed triggering even when the aftershock count is ordinary.
"""

import math

import numpy as np


NAMES = ("moment_excess", "pulse_phase", "moment_lag", "pulse_packing")


def features(obs, env, radius):
    """Measure aftershock moment release on a conditional Omori clock."""
    m = obs[1:, 1]
    n = m.size
    w = np.power(10.0, 1.5 * (m - m.max()))
    w /= w.sum()

    # Given the count in (0, 2] days, a p=1, c=0.01 day Omori process
    # has uniform event phases. Its mean phase is 1/2.
    u = np.log1p(100.0 * obs[1:, 0]) / math.log1p(200.0)
    h = float(w @ w)
    excess = (n * h - 1.0) / (n - 1) if n > 1 else 0.0
    center = float(w @ u)
    phase = h * (center - 0.5)
    # Conditional on actual times, shuffling marks gives mean lag zero.
    lag = center - float(u.mean())

    # Mean absolute phase gap of two independent moment-weighted draws.
    # Each gap separates cumulative mass F from mass 1-F. Distinct events
    # have expected gap 1/3 under Omori, and self-pairs have gap zero.
    f = np.cumsum(w[:-1])
    gap = 2.0 * float(np.diff(u) @ (f * (1.0 - f)))
    packing = (1.0 - h) / 3.0 - gap
    return excess, phase, lag, packing
