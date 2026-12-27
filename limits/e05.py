"""Marked aftershock renewal versus direct decay, with pooled residual slopes."""

import numpy as np
from scipy.special import expit, logit, logsumexp


def _evidence(frame):
    counts = frame[[f"tBin{i}" for i in range(8)]].to_numpy(dtype=float)
    peaks = frame[[f"peakBin{i}" for i in range(8)]].to_numpy(dtype=float)
    seed = np.asarray(frame["mag"], float)
    n = counts.sum(axis=1)
    edges = np.arange(9) * 0.25
    c = 0.03
    normalizer = np.log1p(2 / c)
    direct = np.diff(np.log1p(edges / c)) / normalizer

    # Integrate out a common Gamma(shape=.5, rate=.05) productivity.
    # Terms depending only on counts cancel in the evidence ratio.
    def log_mass(rate):
        return (counts * np.log(rate)).sum(axis=1) - (n + 0.5) * np.log(
            0.05 + rate.sum(axis=-1)
        )

    # Allow slower and faster ordinary decay, including some background.
    slow = np.diff((edges + c) ** 0.3)
    fast = -np.diff((edges + c) ** -0.3)
    ordinary = logsumexp(
        [log_mass(direct), log_mass(slow / slow.sum()),
         log_mass(fast / fast.sum()), log_mass(0.7 * direct + 0.3 / 8)],
        b=np.array([0.4, 0.2, 0.2, 0.2])[:, None], axis=0
    )

    # Each occupied bin may restart the Omori clock for subsequent bins.
    # Approximate its productivity using the largest mark plus modest
    # contributions for the remaining events. Only earlier bins contribute.
    strength = np.where(counts > 0, 10 ** (0.7 * (peaks - seed[:, None])), 0)
    strength += np.maximum(counts - 1, 0) * 10 ** (0.7 * (3.25 - seed[:, None]))
    lag = edges[:-1][None, :] - edges[:-1][:, None] - 0.125
    kernel = np.where(lag > 0, np.log1p(0.25 / (c + np.maximum(lag, 0))), 0)
    secondary = np.einsum("ij,jk->ik", strength, kernel / normalizer)
    renewal = np.logaddexp(log_mass(direct + 0.35 * secondary),
                           log_mass(direct + 1.2 * secondary)) - np.log(2)
    return np.tanh((renewal - ordinary) / 2), peaks, n


def _features(frame):
    def col(name):
        return np.asarray(frame[name], dtype=float)

    evidence, peaks, n = _evidence(frame)
    # Under direct decay the maximum of n uniform Omori times has CDF u**n.
    last_u = np.log1p(np.clip(col("last"), 0, 2) / 0.03) / np.log1p(2 / 0.03)
    drought = np.tanh(-0.55 * n * np.log(np.maximum(last_u, 1e-8)))
    late = peaks[:, 4:].max(axis=1)
    early = np.maximum(col("mag"), peaks[:, :4].max(axis=1))
    growth = np.where(late > 0, np.tanh((late - early + 0.25) / 0.6), 0)
    trend = np.tanh(col("trendM") * np.sqrt(n) / 1.5)
    rising = np.tanh(col("growthErr") / 2)
    quiet = col("coreQuiet")
    return np.column_stack([
        evidence, drought, rising, growth, trend,
        evidence * (1 - 2 * drought), growth * np.maximum(rising, 0),
        quiet * 2 - 1, (quiet * 2 - 1) * (rising - drought) / 2,
    ])


def _prior(frame):
    p = frame[["r4", "r5", "r6"]].to_numpy(dtype=float)
    maximum = np.maximum(np.asarray(frame["mag"]), np.asarray(frame["maxmag"]))
    return np.clip(p, 1e-10, 1 - 1e-10), maximum


def predict(train, y, test):
    p, previous = _prior(train)
    baseline, observed = _prior(test)
    if len(train) == 0 or len(test) == 0:
        return np.minimum.accumulate(baseline, axis=1)

    x = _features(train)
    xt = _features(test)
    _, groups = np.unique(np.asarray(train["net"]), return_inverse=True)
    y = np.asarray(y)
    # One regularized Fisher step around the incumbent logits. Project out
    # a separate nuisance intercept per training network and threshold.
    # Neither intercepts nor network identities are used at prediction time.
    fisher = np.diag(np.array([6, 6, 7, 7, 8, 8, 9, 9, 10], float) ** 2)
    score = np.zeros(x.shape[1])
    center = np.zeros((3, x.shape[1]))
    for k, cutoff in enumerate((3.95, 4.95, 5.95)):
        first = previous < cutoff
        prob = p[:, k]
        weight = prob * (1 - prob) * first
        totals = np.bincount(groups, weights=weight)
        sums = np.column_stack([
            np.bincount(groups, weights=weight * col) for col in x.T
        ])
        means = sums / np.maximum(totals[:, None], 1e-12)
        centered = x - means[groups]
        score += np.einsum("ij,i->j", centered, ((y >= cutoff) - prob) * first)
        fisher += np.einsum("ij,ik->jk", centered, centered * weight[:, None])
        center[k] = sums.sum(axis=0) / max(totals.sum(), 1e-12)

    beta = np.linalg.solve(fisher, score)
    delta = np.einsum("ij,j->i", xt, beta)[:, None] - center @ beta
    first = observed[:, None] < np.array([3.95, 4.95, 5.95])
    result = expit(logit(baseline) + first * 0.32 * np.tanh(delta / 0.32))
    return np.minimum.accumulate(result, axis=1)
