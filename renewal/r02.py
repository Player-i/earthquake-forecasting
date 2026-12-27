"""Fit weekly maximum exceedance logits jointly at 0.2-magnitude intervals.

The odds start at a Gutenberg–Richter extrapolation of the prior rate.
Feature effects have separate linear slopes below M4, from M4 to M5 and
above M5. Stronger shrinkage on the last slope borrows information from M5.
"""

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import expit


def _features(frame):
    def get(name):
        return np.nan_to_num(frame[name].to_numpy(dtype=float), nan=0.0)

    log = np.log1p
    mag, age, start, lag = map(get, ("mag", "age", "start", "lag"))
    n3, n4, n5, n6, n7 = map(get, ("n3", "n4", "n5", "n6", "n7"))
    i3, i4, i5 = map(get, ("inc3", "inc4", "inc5"))
    rate = np.log(-10 * np.log1p(-np.clip(get("p5"), 1e-8, 1 - 1e-10)))
    # Expected share of cumulative counts in the latest Omori interval.
    share = log(lag / (0.1 + np.maximum(age - lag, 0))) / log(10 * age)
    lat, lon = np.radians(get("lat")), np.radians(get("lon"))
    x, y, z = np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)
    depth = log(np.maximum(get("depth"), 0) / 10)
    columns = [
        rate, np.maximum(rate, 0), mag, np.maximum(mag - 5, 0),
        depth, np.maximum(depth - 1.7, 0), log(get("radius")),
        log(age), log(start), log(start - np.minimum(age, start)),
        log(n3), log(n4), log(n5 + 2 * n6 + 4 * n7), n3 == 1, n4 > 0, n5 > 0,
        n4 / np.maximum(n3, 1), log(n3 - np.minimum(n4, n3)),
        np.log((n5 + 0.4) / (0.1 * n4 + 0.4)),
        lag > 0, log(lag), log(i3), log(i4), log(i5), i3 > 0, i4 > 0,
        np.log((0.5 + i3) / (0.5 + n3 * share)),
        np.log((0.5 + i4) / (0.5 + n4 * share)),
        x, y, z, x * y, x * z, y * z, z * z, x * x - y * y,
    ]
    if "recent" in frame:
        recent, largest = get("recent"), get("maxmag")
        columns.extend([
            log(10 * recent), log(get("last6")), get("last"), get("avgmag"),
            largest, np.maximum(largest - mag, 0), log(get("energy")),
            get("radial"), get("outer"), recent / np.maximum(n3, 1),
        ])
    return np.column_stack(columns), rate


def predict(train, y, test):
    raw, rate = _features(train)
    center = raw.mean(axis=0)
    scale = np.maximum(raw.std(axis=0), 0.25)

    def design(a):
        return np.column_stack((np.ones(len(a)), np.clip((a - center) / scale, -5, 5)))

    X = design(raw)
    # Integer hundredths keep equality at the reporting boundaries exact.
    cuts = np.arange(335, 616, 20) / 100
    delta = (np.arange(len(cuts)) - 3) * 0.2
    B = np.column_stack((np.ones_like(delta), np.minimum(delta, 0),
                         np.clip(delta, 0, 1), np.maximum(delta - 1, 0)))
    weights = np.array([1, 1, 2, 9, 2, 2, 2, 2, 6, 1, 1, 1, 1, 3, 1], float)
    weights /= weights.sum()
    hit = np.asarray(y)[:, None] >= cuts
    offset = rate[:, None] - np.log(10) * delta
    sd = np.repeat(np.array([0.36, 0.28, 0.14, 0.045])[:, None], X.shape[1], axis=1)
    sd[:, 0] = [2.0, 1.5, 0.85, 0.42]
    ridge = 1 / sd.ravel() ** 2

    # Approximate the initial Hessian by a separable moment to condition
    # the optimization even when cumulative and recent counts are collinear.
    p = expit(offset)
    curvature = p * (1 - p) * weights
    mass = curvature.sum(axis=1)
    scatter = X.T @ (X * (mass / mass.sum())[:, None])
    moment = B.T @ (B * curvature.sum(axis=0)[:, None])
    L = np.linalg.cholesky(np.kron(moment, scatter) + np.diag(ridge))

    def unpack(v):
        return solve_triangular(L, v, lower=True, trans="T")

    def objective(v):
        coef = unpack(v)
        logits = offset + (X @ coef.reshape(4, -1).T) @ B.T
        residual = (expit(logits) - hit) * weights
        loss = np.sum((np.logaddexp(0, logits) - logits * hit) * weights)
        grad = ((residual @ B).T @ X).ravel() + ridge * coef
        return loss + 0.5 * np.dot(coef * ridge, coef), solve_triangular(L, grad, lower=True)

    result = minimize(objective, np.zeros_like(ridge), jac=True, method="L-BFGS-B",
                      options={"maxiter": 30, "ftol": 1e-8})
    values, rate_test = _features(test)
    effects = design(values) @ unpack(result.x).reshape(4, -1).T
    logits = rate_test[:, None] - np.log(10) * np.arange(3) + effects @ B[[3, 8, 13]].T
    return np.minimum.accumulate(np.clip(expit(logits), 1e-8, 1 - 1e-8), axis=1)
