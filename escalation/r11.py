"""Depth- and completeness-dependent recalibration of Omori forecasts.

Fit the three exceedance logits jointly, starting at the supplied prior odds.
Most departures from the prior are shared productivity effects. A smaller
correction per magnitude step allows the magnitude distribution to vary by
sequence while borrowing information from M4 and M5 for the rare M6 tail.
Column scales are prior standard deviations on log-odds coefficients.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def _design(frame, full):
    def get(name, default=0.0):
        return np.nan_to_num(np.asarray(frame[name], dtype=float),
                             nan=default, posinf=default, neginf=default)

    prob = np.column_stack([get("p" + str(k), 0.2 * 10.0 ** (4-k))
                            for k in (4, 5, 6)])
    offset = logit(np.clip(prob, 1e-6, 0.999))
    n3, n4, n5, n6 = [np.maximum(get("n" + str(k)), 0)
                      for k in (3, 4, 5, 6)]
    mag = get("mag", 5.5)
    m = np.clip(mag - 5.5, -2.5, 3)
    depth = np.maximum(get("depth", 20), 0)
    radius = np.log(np.clip(get("radius", 50) / 50, 0.05, 20))
    age = np.maximum(get("age", 2), 0.05)
    start = np.maximum(get("start", 2), age)
    lag = np.log((start + 0.05) / (age + 0.05))
    crust = expit((15 - depth) / 6)
    deep = expit((np.log1p(depth) - np.log(71)) / 0.32)
    very_deep = expit((depth - 275) / 55)

    # For a Gutenberg-Richter slope of one, the share above M4 among
    # detections is about 10**(Mc-4) if 3 <= Mc <= 4. Two pseudo-events
    # stabilize this proxy for small samples. It can also reflect local
    # slope differences, so keep both raw count bands in the regression.
    small = np.maximum(n3 - n4, 0)
    mc = np.clip(4 + np.log10((n4 + 0.5) / (n3 + 2)), 3, 4) - 3.5
    ls = np.log1p(small)
    l4 = np.log1p(n4)
    l5 = np.log1p(n5)
    missing_small = (small == 0).astype(float)
    no4 = (n4 == 0).astype(float)
    activity = np.clip(offset[:, 0] + 1, -4, 5)
    one = np.ones_like(m)
    common = [
        1.3 * one, 0.28 * activity, 0.18 * np.maximum(activity - 2, 0),
        0.45 * m, 0.24 * np.maximum(m - 0.5, 0), 0.35 * radius,
        0.23 * np.log(age / 2), 0.30 * lag,
        0.34 * crust, 0.64 * deep, 0.4 * very_deep, 0.22 * m * deep,
        0.50 * ls, 0.48 * l4, 0.36 * l5, 0.22 * np.log1p(n6),
        0.36 * no4, 0.28 * missing_small, 0.55 * mc,
        0.19 * ls * no4, 0.15 * m * no4, 0.15 * m * mc,
        0.23 * ls * deep, 0.23 * l4 * deep, 0.33 * mc * deep,
        0.23 * (n5 > 0) * np.clip(5.5 - mag, 0, 2),
    ]
    tail = [
        0.40 * one, 0.11 * m, 0.08 * activity, 0.19 * deep,
        0.08 * ls, 0.10 * l4, 0.14 * l5, 0.22 * mc,
    ]

    if full:
        # Late arrivals relative to an approximately Omori-like decay
        # distinguish continuing sequences from an early burst.
        day2 = np.maximum(n3 - get("d1"), 0)
        day2_4 = np.maximum(n4 - get("d1_4"), 0)
        recent = np.maximum(get("recent"), 0)
        last6 = np.maximum(get("last6"), 0)
        late = np.log((day2 + 0.6) / (0.19 * n3 + 0.6))
        surge = np.log((recent + 0.4) / (0.04 * n3 + 0.4))
        last = np.clip(get("last") / age, 0, 1)
        maximum = get("maxmag", 4)
        avg = np.clip(get("avgmag", 3.7) - 3.7, -1, 2)
        excess = np.clip(maximum - mag + 0.5, 0, 2)
        energy = np.log((np.maximum(get("energy"), 0) + 0.5) /
                        (0.5 * n3 + 0.5))
        radial = get("radial", 0.5) - 0.5
        outer = get("outer", 0.5) - 0.5
        common.extend([
            0.42 * late, 0.33 * np.log1p(day2_4), 0.38 * surge,
            0.26 * np.log1p(last6), 0.53 * last, 0.16 * deep * late,
            0.31 * (maximum - 4), 0.38 * excess, 0.43 * avg,
            0.20 * energy, 0.20 * avg * deep, 0.24 * avg * no4,
            0.70 * radial, 0.32 * outer, 0.26 * radial * deep,
            0.22 * radial * ls,
        ])
        tail.extend([0.10 * late, 0.08 * surge, 0.14 * avg, 0.11 * excess,
                     0.10 * (maximum - 4), 0.15 * radial])

    # A threshold-specific effect for prior crossings, with one coefficient
    # shared across all three magnitudes for each type of evidence.
    counts = np.column_stack([n4, n5, n6])
    repeated = np.stack([0.28 * (counts > 0), 0.17 * np.log1p(counts)], axis=2)
    return offset, np.column_stack(common), np.column_stack(tail), repeated


def predict(train, y, test):
    """Return probabilities of one or more M4+, M5+, and M6+ events."""
    full = "recent" in train
    inputs = _design(train, full)
    _, x, z, repeated = inputs
    a, b = x.shape[1], x.shape[1] + z.shape[1]
    step = np.array([0., 1., 2.])
    target = np.asarray(y, dtype=float)

    def logits(data, w):
        base, main, slope, crossed = data
        level = np.einsum("ij,j->i", main, w[:a])
        trend = np.einsum("ij,j->i", slope, w[a:b])
        history = np.einsum("ijk,k->ij", crossed, w[b:b+2])
        return (base + level[:, None] + trend[:, None] * step +
                history + 0.18 * w[b+2:])

    def objective(w):
        score = logits(inputs, w)
        loss = np.logaddexp(0., score).sum() - np.sum(target * score)
        error = expit(score) - target
        grad = np.empty_like(w)
        grad[:a] = np.einsum("ij,i->j", x, error.sum(axis=1))
        grad[a:b] = np.einsum("ij,i->j", z, error[:, 1] + 2 * error[:, 2])
        grad[b:b+2] = np.einsum("ijk,ij->k", repeated, error)
        grad[b+2:] = 0.18 * error.sum(axis=0)
        return loss + 0.5 * np.dot(w, w), grad + w

    weights = minimize(objective, np.zeros(b + 5), method="L-BFGS-B",
                       jac=True, options={"maxiter": 65, "ftol": 1e-9}).x
    p = expit(logits(_design(test, full), weights))
    return np.minimum.accumulate(np.clip(p, 1e-8, 1 - 1e-8), axis=1)
