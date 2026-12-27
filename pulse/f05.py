"""An unusually high or isolated maximum and persistent late records may
signal a changing magnitude distribution even at fixed aftershock count.
"""

import math

import numpy as np


NAMES = ("gr_max_excess", "gr_top_gap", "record_surplus", "peak_delay")


def _record_surplus(times, mags):
    # A simultaneous batch gets one chance at a record. Under exchangeable
    # marks its chance of owning the running maximum is its share of the prefix.
    if times[0] == times[-1]:
        return 0.0
    if np.all(times[1:] != times[:-1]):
        chance = 1.0 / np.arange(1, mags.size + 1)
        peaks = mags
        ties = 1
    else:
        starts = np.r_[0, np.flatnonzero(times[1:] != times[:-1]) + 1]
        ends = np.r_[starts[1:], mags.size]
        sizes = ends - starts
        chance = sizes / ends
        peaks = np.maximum.reduceat(mags, starts)
        ties = np.add.reduceat(mags == np.repeat(peaks, sizes), starts)

    # Share credit among tied maxima, resetting the tie count at each increase.
    running = np.maximum.accumulate(peaks)
    credit = ties * (peaks == running)
    total = np.cumsum(credit)
    new_high = np.r_[True, running[1:] > running[:-1]]
    offset = np.maximum.accumulate(np.where(new_high, total - credit, 0))
    records = credit / (total - offset)
    variance = np.sum(chance * (1.0 - chance))
    return float(np.sum(records - chance) / math.sqrt(1.0 + variance))


def features(obs, env, radius):
    """Compare aftershock extremes with a fixed b=1 Gutenberg-Richter law."""
    times, mags = obs[1:, 0], obs[1:, 1]
    n = mags.size
    # In exponential units the expected maximum is H_n and the expected
    # gap between the two largest marks is one, independent of n.
    scale = math.log(10.0)
    if n == 1:
        return (scale * (float(mags[0]) - 2.95) - 1.0, 0.0, 0.0, 0.0)

    second, peak = np.partition(mags, -2)[-2:]
    harmonic = np.sum(1.0 / np.arange(1, n + 1))
    excess = scale * (peak - 2.95) - harmonic
    gap = scale * (peak - second) - 1.0
    # Center on observed event times to account for front-loaded activity.
    delay = times[mags == peak].mean() - times.mean()
    return (float(excess), float(gap), _record_surplus(times, mags), float(delay))
