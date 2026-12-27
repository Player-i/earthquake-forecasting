"""A second Omori cascade can sustain risk after the seed's activity wanes."""

import numpy as np


NAMES = ("reset_evidence", "reset_recency", "reset_productivity", "reset_week")


def features(obs, env, radius):
    """Compare a single clock with a second clock starting at each aftershock."""
    t = obs[1:, 0]
    n = t.size
    if n < 2 or t[0] == t[-1]:
        return (0.0,) * len(NAMES)

    end, c = 2.0, 0.01  # days
    age = end - t
    seed_mass = np.log1p(end / c)
    reset_mass = np.log1p(age / c)

    # Condition on the other n-1 observations. Under the alternative add
    # a second p=1 Omori stream of half the seed amplitude. Count followers
    # in three bins to distinguish a fresh decay from a sustained high rate.
    # The normalizer also accounts for events before the proposed onset.
    score = -(n - 1) * np.log1p(0.5 * reset_mass / seed_mass)
    start = np.searchsorted(t, t, side="right")  # ties cannot be followers
    left = start
    lo = 0.0
    for horizon in (1.0 / 24.0, 0.25, end):
        hi = np.minimum(age, horizon)
        right = n if horizon == end else np.searchsorted(t, t + horizon, side="right")
        base = np.log1p((hi - lo) / (c + t + lo))
        extra = np.log1p((hi - lo) / (c + lo))
        ratio = np.divide(extra, base, out=np.zeros_like(base), where=base > 0)
        score += (right - left) * np.log1p(0.5 * ratio)
        lo, left = hi, right

    # Average likelihood ratios over possible triggers, giving each equal
    # prior mass. Gate the summaries by evidence above the single-clock null.
    peak = score.max()
    weights = np.exp(score - peak)
    total = weights.sum()
    evidence = max(0.0, peak + np.log(total / n))
    if evidence == 0.0:
        return (0.0,) * len(NAMES)
    weights *= -np.expm1(-evidence) / total

    # Estimate surplus followers over the null conditional count. A second
    # stream displaces a fraction p of its own count under that comparison.
    # Shrink weakly identified starts and very short follow-up intervals.
    p = np.log1p(age / (c + t)) / seed_mass
    excess = np.maximum(0.0, n - start - (n - 1) * p)
    amplitude = excess / ((1.0 - p) * reset_mass + 1.0)
    relative = amplitude * seed_mass * 10.0 ** (-0.8 * (obs[1:, 1] - 2.95))
    future = amplitude * np.log1p(7.0 / (c + age))
    return (
        np.log1p(evidence),
        weights @ np.exp(-age / 0.5),
        weights @ np.log1p(relative),
        weights @ np.log1p(future),
    )
