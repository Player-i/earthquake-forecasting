"""Calibrate Omori odds, then partially pool residuals within matched strata.

The three magnitude thresholds share regression slopes with smaller
threshold-specific deviations. Each stratification estimates a remaining
log-odds variance from pairs of training examples in the same cell. A
cell's score is shrunk toward zero using this variance and its information.
No prior crossing and prior crossing cases have separate cells.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def _design(frame, full):
    def col(key):
        return np.nan_to_num(np.asarray(frame[key], dtype=float), nan=0.0)

    mag, depth = col("mag"), col("depth")
    n3, n4, n5 = col("n3"), col("n4"), col("n5")
    age = np.maximum(col("age"), .05)
    prior = np.column_stack([col("p4"), col("p5"), col("p6")])
    odds = logit(np.clip(prior, 1e-9, 1 - 1e-7))
    l3, l4 = np.log1p(n3), np.log1p(n4)
    features = [
        .45 * (mag - 5), .33 * np.maximum(mag - 6, 0),
        .38 * np.log((10 + np.maximum(depth, 0)) / 25),
        .42 * np.log((col("radius") + 5) / 60),
        .35 * np.log(age / 2), .35 * np.log(np.maximum(col("start") / age, 1)),
        .55 * (l3 - 1.5), .42 * l4, .34 * np.log1p(n5),
        .26 * np.log1p(col("n6")), .34 * (n4 == 0), .28 * (n5 == 0),
        .3 * np.log((1 + n4) / (1 + .1 * n3)),
    ]
    # Coarse activity classes are stable even when individual counts are noisy.
    activity = np.digitize(n3, [2, 5, 12, 32, 100])
    large = np.digitize(n4, [1, 2, 5, 15])
    size = np.digitize(mag, [4.45, 4.95, 5.45, 5.95, 6.45])
    risk = np.digitize(odds[:, 0], [-3, -2, -1, 0, 1, 2])
    cells = [6 * size + activity, 5 * activity + large,
             3 * risk + np.digitize(depth, [20, 70])]
    if full:
        recent, last = col("recent"), col("last")
        later = np.maximum(n3 - col("d1"), 0)
        features.extend([
            .45 * np.log1p(recent), .34 * np.log1p(col("last6")),
            .51 * (last / age - .5), .45 * np.log1p(later),
            .44 * np.log1p(np.maximum(n4 - col("d1_4"), 0)),
            .30 * (col("maxmag") - 4), .46 * (col("avgmag") - 3.5),
            .21 * np.log1p(col("energy")), .85 * (col("radial") - .5),
            .52 * (col("outer") - .5),
        ])
        cells.extend([4 * activity + np.digitize(last / age, [.25, .65, .875]),
                      3 * risk + np.digitize(col("radial"), [.25, .55])])
    crossed = np.column_stack([n4, n5, col("n6")]) > 0
    return odds, np.clip(np.column_stack(features), -3, 3), cells, crossed


def _calibrate(x, offset, y):
    # Unit normal penalties on scaled shared and threshold-specific effects.
    def objective(params):
        b = params.reshape(-1, 4)
        slopes = b[1:, :1] + .45 * b[1:, 1:]
        z = offset + b[0, 0] + .65 * b[0, 1:] + np.einsum("ij,jk->ik", x, slopes)
        loss = (np.logaddexp(0, z) - y * z).sum() + .5 * np.sum(b * b)
        r = expit(z) - y
        grad = np.vstack([r.sum(axis=0), np.einsum("ij,ik->jk", x, r)])
        combined = np.column_stack([grad.sum(axis=1), .45 * grad])
        combined[0, 1:] = .65 * grad[0]
        return loss, (combined + b).ravel()

    fit = minimize(objective, np.zeros(4 * (x.shape[1] + 1)), jac=True,
                   method="L-BFGS-B", options={"maxiter": 65, "ftol": 1e-9})
    b = fit.x.reshape(-1, 4)
    return b[0, 0] + .65 * b[0, 1:], b[1:, :1] + .45 * b[1:, 1:]


def _pool(ids, query, residual, info):
    def sums(w):
        return np.bincount(ids, weights=w, minlength=128)

    score, precision = sums(residual), sums(info)
    # Remove diagonal terms to measure within-cell covariance. Regularize
    # the variance toward .04 when very few informative pairs are available.
    pairs = precision ** 2 - sums(info ** 2)
    weight = 1 / (1 + .04 * precision) ** 2
    variance = (40 + weight @ (score ** 2 - sums(residual ** 2))) / (1000 + weight @ pairs)
    variance = np.clip(variance, .01, .5)
    shift = score / (precision + 1 / variance)
    return np.clip(shift[query], -1.2, 1.2)


def predict(train, y, test):
    full = "recent" in train
    offset, x, cells, crossed = _design(train, full)
    future, xt, groups, seen = _design(test, full)
    y = np.asarray(y, dtype=float).reshape(-1, 3)
    intercept, slopes = _calibrate(x, offset, y)
    p = expit(offset + intercept + np.einsum("ij,jk->ik", x, slopes))
    z = future + intercept + np.einsum("ij,jk->ik", xt, slopes)
    for j in range(3):
        residual, info = y[:, j] - p[:, j], p[:, j] * (1 - p[:, j])
        for cell, group in zip(cells, groups):
            shift = _pool(2 * cell + crossed[:, j], 2 * group + seen[:, j],
                          residual, info)
            z[:, j] += shift / len(cells)
    return np.minimum.accumulate(np.clip(expit(z), 1e-10, 1 - 1e-9), axis=1)
