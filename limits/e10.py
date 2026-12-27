"""Partially pooled log-odds corrections to the incumbent forecasts."""

import numpy as np
from scipy.special import expit, logit


def _design(frame):
    def col(name):
        return np.asarray(frame[name], dtype=float)

    def context(field):
        return .7 * col("loc" + field) + .3 * col("area" + field)

    def bounded(x):
        return np.clip(x, -2.5, 2.5)

    r = np.clip(np.column_stack([col("r%d" % k) for k in (4, 5, 6)]),
                1e-10, 1 - 1e-10)
    odds = logit(r)
    rates = -np.log1p(-r)
    implied_b = np.log10(rates[:, 0] / rates[:, 1])
    tail_gap = bounded((implied_b - context("TailB")) / .25)

    n, high, first = col("n3"), col("n35"), col("d1")
    second = n - first
    # shiftLow is also the day-two minus day-one smoothed high fraction.
    # Recover the day-two high count and compare with a random split of
    # the same magnitudes across the observed times.
    frac2 = (high + 2 + (first + 3) * col("shiftLow")) / (n + 6)
    high2 = np.clip(frac2 * (second + 3) - 1, 0, second)
    p = high / np.maximum(n, 1)
    split = (high2 - second * p) / np.sqrt(
        .5 + first * second * p * (1 - p) / np.maximum(n - 1, 1))
    capture = context("Capture")
    excess = (high - n * (1 - capture)) / np.sqrt(1 + .22 * n)
    peak = np.maximum(col("mag"), col("maxmag"))

    # Fixed scales are prior standard deviations in log-odds units.
    shared = [
        .070 * bounded((capture - .68) / .15),
        .065 * bounded(context("Drift") / .10),
        .055 * bounded((context("OldB") - context("NewB")) / .20),
        .075 * bounded(excess),
        .085 * bounded(split),
        .060 * bounded(col("decayErr")),
        .065 * bounded(np.log1p(col("lastClockGap")) - .6),
        .055 * tail_gap,
    ]
    blocks, weights = [], []
    for j in range(3):
        margin = 3.95 + j - peak
        crossing = margin > 0
        level = bounded((odds[:, j] + 2.8 + j * np.log(10)) / 2)
        blocks.append(np.column_stack([
            np.full(len(n), .125), np.full(len(n), .095 * j),
            .115 * (~crossing), .090 * level, .050 * j * level,
            .075 * np.where(crossing, np.exp(-2 * np.maximum(margin, 0)), 0),
            .075 * j * tail_gap, *shared,
        ]))
        weights.append(np.where(crossing, 1., .35))
    return odds.T.ravel(), np.vstack(blocks), np.concatenate(weights)


def predict(train, y, test):
    offset, x, weight = _design(train)
    target = (np.asarray(y)[None, :] >= np.array([3.95, 4.95, 5.95])[:, None])
    target = target.ravel().astype(float)
    networks = np.tile(np.asarray(train["net"]), 3)
    groups = []
    for net in np.unique(networks):
        mask = networks == net
        groups.append((x[mask], offset[mask], weight[mask], target[mask]))

    # Each network's coefficients have a unit Gaussian prior around the
    # common coefficients, which in turn have a unit prior around zero.
    # Eliminate the network parameters from each Newton step.
    eye = np.eye(x.shape[1])
    local = np.zeros((len(groups), len(eye)))
    for _ in range(5):
        precision = eye.copy()
        score = np.zeros(len(eye))
        solutions = []
        for coef, (a, base, w, t) in zip(local, groups):
            delta = np.einsum("ij,j->i", a, coef)
            prob = expit(base + delta)
            curvature = w * prob * (1 - prob)
            h = np.einsum("ni,nj->ij", a, curvature[:, None] * a)
            rhs = np.einsum("ni,n->i", a, w * (t - prob) + curvature * delta)
            inv = np.linalg.solve(eye + h, eye)
            center = inv @ rhs
            precision += eye - inv
            score += center
            solutions.append((center, inv))
        common = np.linalg.solve(precision, score)
        for i, (center, inv) in enumerate(solutions):
            local[i] = center + inv @ common

    base, features, _ = _design(test)
    update = np.einsum("ij,j->i", features, common)
    prob = expit(base + .70 * np.tanh(update / .70)).reshape(3, -1).T
    return np.minimum.accumulate(prob, axis=1)
