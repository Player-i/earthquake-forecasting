"""Corrections for the concentration and order of large seismic releases."""

import numpy as np


def _features(frame):
    def column(key):
        return np.asarray(frame[key], dtype=float)

    seed = column("mag")
    count = np.stack([column(f"tBin{i}") for i in range(8)], axis=1)
    peak = np.stack([column(f"peakBin{i}") for i in range(8)], axis=1)
    active = count > 0
    # Six-hour maxima give a proxy for the energy in distinct bursts.
    # A common magnitude reference cancels out in all the ratios.
    energy = np.where(active, 10.0 ** (1.5 * (peak - 4)), 0.0)
    initial = 10.0 ** (1.5 * (seed - 4))
    after = energy.sum(axis=1)
    total = after + initial

    # A single dominant shock and several comparable bursts can have
    # the same peak magnitude. Include the seed in the effective count.
    diversity = np.log(total**2 / (initial**2 + (energy**2).sum(axis=1)))
    secondary = after / total

    # Locate each burst by its midpoint rank among *reports*. Under
    # random ordering the largest report has mean rank one half, even
    # for a rapidly decaying sequence. Ties within a bin are unresolved.
    n = np.maximum(count.sum(axis=1), 1.0)
    rank = (count.cumsum(axis=1) - 0.5 * count) / n[:, None]
    order = (energy * (2 * rank - 1)).sum(axis=1) / np.maximum(after, 1e-12)
    marks = np.column_stack([diversity, secondary, order])

    # Remove simple effects of multiplicity, time resolution, magnitudes
    # and prior risk before attributing any residual to the marks.
    p = np.clip(column("base5"), 1e-9, 1 - 1e-9)
    controls = np.column_stack([
        np.ones_like(seed), seed - 4, column("maxmag") - 4, np.log(n),
        np.log(np.maximum(active.sum(axis=1), 1)), np.log(p / (1 - p)),
    ])
    return marks, controls


def predict(train, y, test):
    """Estimate a shared, strongly regularized change in exceedance odds."""
    prior = np.clip(np.asarray(test["base5"], dtype=float), 1e-9, 1 - 1e-9)
    if not len(train) or not len(test):
        return prior

    marks, controls = _features(train)
    future, future_controls = _features(test)
    p = np.clip(np.column_stack([train["base4"], train["base5"]]),
                1e-9, 1 - 1e-9)
    # Borrow fractional information from M4 under a common change in
    # activity rate. Retain full weight on the rarer target threshold.
    weights = np.array([0.2, 1.0])
    info = (p * (1 - p)) @ weights
    weighted = controls.T * info
    penalty = np.diag([0., 1., 1., 1., 1., 1.])
    projection = np.linalg.solve(weighted @ controls + penalty, weighted @ marks)
    residual = marks - controls @ projection
    scale = np.maximum(np.sqrt(info @ (residual**2) / info.sum()), 0.08)
    x = np.clip(residual / scale, -3, 3)
    z = np.clip((future - future_controls @ projection) / scale, -3, 3)

    # One Fisher scoring step at the prior odds. Center separately at
    # both thresholds so a fold's overall hit rate cannot drive a slope.
    score = np.zeros(3)
    fisher = np.eye(3) / 0.18**2
    for j, weight in enumerate(weights):
        variance = p[:, j] * (1 - p[:, j])
        centered = x - (variance @ x) / variance.sum()
        score += weight * (centered.T @ (y[:, j] - p[:, j]))
        fisher += weight * ((centered.T * variance) @ centered)
    shift = (z - (info @ x) / info.sum()) @ np.linalg.solve(fisher, score)
    return prior / (prior + (1 - prior) * np.exp(-np.clip(shift, -0.55, 0.55)))
