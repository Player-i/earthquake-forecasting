"""One regularized scoring step from the blended odds, pooled over M4-M6."""

import numpy as np
from scipy.linalg import solve
from scipy.special import expit, logit


def _features(frame):
    def col(name):
        return np.asarray(frame[name], dtype=float)

    n = col("n3")
    day1 = col("d1")
    day2 = n - day1
    clock = np.clip((col("zClock") + col("scanUp") - col("scanDown")) / 2, -3, 3)
    burst = np.minimum(np.log1p(np.maximum(col("switchBF"), 0)), 3)
    fresh = np.clip(np.log(1.25 / (0.25 + col("lastClockGap"))), -2, 2)
    pulse = np.log((0.5 + col("last6")) / (0.5 + (day2 - col("last6")) / 3))

    # Separate changes in the magnitude distribution from changes in counts.
    marks = col("splitEnergy") - np.log1p(2.5 * day2) + np.log1p(2.5 * day1)
    marks = np.clip(marks, -2, 2)
    trend = np.tanh(col("trendM") / 0.5) * np.sqrt(n / (n + 3))
    growth = trend + 0.4 * marks
    rival = expit((col("maxmag") - col("mag") + 0.15) / 0.35)
    peak = rival * np.log(2.08 / (0.08 + np.maximum(2 - col("peakday"), 0)))
    shift = col("recenter") * col("follow") / (col("follow") + 2)
    shell = np.log1p(col("shellLate")) - 0.5 * (
        np.log1p(col("shellEarly")) + np.log1p(col("shellPrior") / 730)
    )

    # Column scales are prior standard deviations in log odds per unit.
    common = np.column_stack((
        0.060 * clock, 0.075 * burst, 0.070 * fresh,
        0.070 * np.clip(pulse, -2, 2), 0.085 * peak, 0.110 * shift,
        0.095 * trend, 0.055 * marks, 0.050 * np.clip(shell, -2, 2),
        0.055 * clock * (rival - 0.5), 0.055 * clock * growth,
        0.055 * fresh * growth,
    ))
    tail = np.column_stack((
        0.035 * clock, 0.050 * growth, 0.110 * np.clip(col("localSlope") - 1, -0.6, 0.6)
    ))
    return common, tail, np.maximum(col("mag"), col("maxmag"))


def _design(features, threshold, odds):
    common, tail, largest = features
    gap = threshold - largest
    distance = np.clip(gap, 0, 2) - 0.5
    return np.column_stack((common, tail * distance[:, None], 0.030 * odds)), (gap > 0).astype(int)


def _means(x, weights, groups, size):
    totals = np.bincount(groups, weights, minlength=size)
    sums = np.column_stack([np.bincount(groups, weights * c, minlength=size) for c in x.T])
    return sums / np.maximum(totals[:, None], 1e-12)


def _profile(odds, target, groups, size):
    # Profile out each network's intercept within each crossing status.
    # In a stratum with only cases or only controls there is no rank signal.
    cases = np.bincount(groups, target, minlength=size)
    counts = np.bincount(groups, minlength=size)
    lo, hi = np.full(size, -48.0), np.full(size, 48.0)
    for _ in range(32):
        mid = (lo + hi) / 2
        fitted = np.bincount(groups, expit(odds + mid[groups]), minlength=size)
        lo, hi = np.where(fitted < cases, mid, lo), np.where(fitted < cases, hi, mid)
    p = expit(odds + mid[groups])
    return np.where((cases[groups] == 0) | (cases[groups] == counts[groups]), target, p)


def predict(train, y, test):
    keys = ["r4", "r5", "r6"]
    prior = np.clip(np.asarray(test[keys], dtype=float), 1e-10, 1 - 1e-10)
    if not len(train) or not len(test):
        return np.minimum.accumulate(prior, axis=1)

    fitting, forecast = _features(train), _features(test)
    networks, network = np.unique(np.asarray(train["net"]), return_inverse=True)
    size = 2 * len(networks)
    score, info = 0.0, 0.0
    designs = []
    for k, key in enumerate(keys, 4):
        target = (np.asarray(y) >= k - 0.05).astype(float)
        r = np.clip(np.asarray(train[key], dtype=float), 1e-10, 1 - 1e-10)
        odds = logit(r)
        x, first = _design(fitting, k - 0.05, odds)
        xt, first_t = _design(forecast, k - 0.05, logit(prior[:, k - 4]))
        v = r * (1 - r)
        center = _means(x, v, first, 2)
        x = np.column_stack((x - center[first], np.full(len(x), 0.055)))
        designs.append(np.column_stack((xt - center[first_t], np.full(len(xt), 0.055))))

        groups = 2 * network + first
        p = _profile(odds, target, groups, size)
        u = p * (1 - p)
        within = x - _means(x, u, groups, size)[groups]
        # Mix within-stratum discrimination and ordinary Bernoulli log loss.
        weight = 0.25 + 0.55 * first
        for fraction, design, mean, variance in ((0.7, within, p, u), (0.3, x, r, v)):
            w = fraction * weight
            score += np.einsum("ni,n->i", design, w * (target - mean))
            info += np.einsum("ni,nj->ij", design, design * (w * variance)[:, None])

    beta = solve(info + np.eye(len(score)), score, assume_a="pos")
    delta = np.column_stack([np.einsum("ni,i->n", design, beta) for design in designs])
    result = expit(logit(prior) + 0.45 * np.tanh(delta / 0.45))
    return np.minimum.accumulate(result, axis=1)
