"""Excess short gaps may signal secondary triggering, especially near issue time."""

import math

import numpy as np


NAMES = ("short_gaps", "short_gap_trend", "gap_imbalance", "burst_recency")


def features(obs, env, radius):
    """Compare internal spacings with independent Omori arrivals at fixed count."""
    n = len(obs) - 1
    if n < 2:
        return (0.0,) * len(NAMES)

    # A p=1 Omori process with a 0.02 day offset is uniform on this clock.
    clock = np.log1p(obs[1:, 0] / 0.02)
    last = clock[-1]
    gaps = np.diff(clock) / last
    k = n - 1

    # Given the last arrival, the k earlier times are uniform up to it.
    # Each rescaled gap has Beta(1,k) law, so its survival probability
    # is uniform. Its fourth power emphasizes close pairs and has mean 1/5.
    excess = (1.0 - gaps) ** (4 * k) - 0.2
    scale = math.sqrt(k + 3)
    short = float(excess.sum()) / scale
    # Centered rank weights contrast late pairs with early ones.
    rank = (2.0 * np.arange(k) - (k - 1)) / k
    trend = float(np.sum(rank * excess)) / scale

    # The share of either gap in an adjacent pair is uniform even when
    # conditioning on their sum. Treat two zero gaps as uninformative.
    total = gaps[1:] + gaps[:-1]
    contrast = np.divide(np.diff(gaps), total, out=np.zeros_like(total), where=total > 0)
    imbalance = (float(np.sum(contrast**2)) - np.count_nonzero(total) / 3.0) / scale

    # The maximum's CDF is uniform and independent of the rescaled gaps.
    # This separates ongoing clustering from bursts followed by quiescence.
    recency = (last / math.log1p(2.0 / 0.02)) ** n
    return short, trend, imbalance, short * (2.0 * recency - 1.0)
