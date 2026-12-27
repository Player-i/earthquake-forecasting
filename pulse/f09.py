"""Missed small shocks should change the magnitude mix during short reporting
gaps. Renewed seismicity should also lift the better detected upper band.
"""

import math

import numpy as np


NAMES = ("shadow_hardening", "clear_hardening", "joint_renewal")


def _hardening(high_a, low_a, high_b, low_b):
    # Shrink both odds toward a common b ~ 1 magnitude distribution.
    a, b = high_a + low_a, high_b + low_b
    support = math.sqrt(a / (a + 2) * b / (b + 2))
    return support * math.log((high_a + 1) * (low_b + 3)
                              / ((low_a + 3) * (high_b + 1)))


def _shift(first, second, exposure_first, exposure_total):
    if exposure_first <= 0 or exposure_total <= exposure_first:
        return 0.0
    p = 1.0 - exposure_first / exposure_total
    n = first + second
    return math.asinh((second - n * p) / math.sqrt(1 + n * p * (1 - p)))


def features(obs, env, radius):
    t = obs[1:, 0]
    high = obs[1:, 1] >= 3.45
    late = t > 1.0

    # Approximate recovery to M2.95 from Mc = M - 4.5 - 0.75 log10(days).
    # Bound the proxy between two minutes and six hours per parent.
    parents = np.flatnonzero(obs[:, 1] >= 4.0)
    if not parents.size or parents[0] != 0:
        parents = np.r_[0, parents]
    onset = obs[parents, 0]
    span = 10.0 ** ((obs[parents, 1] - 7.45) / 0.75)
    end = np.maximum.accumulate(onset + np.clip(span, 1 / 720, 0.25))
    # Only earlier reports cast a shadow. Equal-time rows are exchangeable.
    shadow = t <= end[np.searchsorted(onset, t, side="left") - 1]
    clear = ~shadow
    low = ~high
    count = np.count_nonzero
    h1, h2 = count(high & clear & ~late), count(high & clear & late)
    l1, l2 = count(low & clear & ~late), count(low & clear & late)
    deficit = _hardening(count(high & shadow), count(low & shadow),
                         h1 + h2, l1 + l2)
    change = _hardening(h2, l2, h1, l1)

    # Compare day two to day one in Omori time. Remove the union of the
    # shadows from lower-band exposure, keeping all upper-band reports.
    start = np.maximum(onset, np.r_[0.0, end[:-1]])
    c = 0.01

    def exposure(day):
        total = math.log1p(day / c)
        hidden = np.log((np.minimum(end, day) + c)
                        / (np.minimum(start, day) + c)).sum()
        return total, max(0.0, total - hidden)

    full1, clear1 = exposure(1.0)
    full2, clear2 = exposure(2.0)
    upper = _shift(count(high & ~late), count(high & late), full1, full2)
    lower = _shift(l1, l2, clear1, clear2)
    joint = max(0.0, min(upper, lower)) + min(0.0, max(upper, lower))
    return deficit, change, joint
