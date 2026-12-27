"""Rank-two calibration of the prior odds across nested magnitude thresholds.

One shared score corrects sequence productivity. A more strongly regularized
second score lets the upper tail have a different magnitude distribution.
M6 borrows most of this correction from M5. Fit both by penalized marginal
Bernoulli likelihood, with Gaussian priors centered on zero correction.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def _features(frame, history):
    def col(key):
        return np.nan_to_num(frame[key].to_numpy(dtype=float), nan=0.0)

    n = np.maximum(col("n3"), 1.)
    k = col("n4")
    m = col("mag") - 5.
    # Scales represent prior standard deviations in log odds per unit.
    x = [
        .53 * np.log(n),
        .55 * np.log1p(k),
        .23 * np.log1p(col("n5")),
        .16 * np.log1p(col("n6")),
        .24 * (k > 0),
        .21 * (col("n5") > 0),
        .54 * m,
        .32 * np.maximum(m - 1., 0.),
        .24 * np.log1p(col("depth") / 15.0).clip(-1., 4.),
        .36 * np.log1p(col("radius") / 30.),
        .37 * np.log1p(col("age")),
        .55 * np.log((1. + col("start")) / (1. + col("age"))),
        # A smoothed estimate of the proportion reaching M4.
        .32 * np.log((1. + k) / (10. + n)),
    ]
    if history:
        x.extend([
            .36 * np.log1p(col("last6")),
            .53 * np.log1p(col("recent")),
            .46 * col("last") / np.maximum(col("age"), .1),
            .40 * np.log1p(np.maximum(n - col("d1"), 0.)),
            .34 * np.log1p(np.maximum(k - col("d1_4"), 0.)),
            .25 * (col("maxmag") - 4.),
            .40 * (col("avgmag") - 3.5),
            .22 * np.log1p(col("energy")),
            .65 * col("radial"),
            .38 * col("outer"),
        ])
    return np.nan_to_num(np.column_stack(x)).clip(-6., 6.)


def _odds(frame):
    p = frame[["p4", "p5", "p6"]].to_numpy(dtype=float)
    p = np.clip(np.nan_to_num(p, nan=.01), 1e-9, 1. - 1e-9)
    # Temper saturated prior probabilities in very productive sequences.
    z = np.log(p) - np.log1p(-p)
    return np.minimum(z, 3.) + .22 * np.maximum(z - 3., 0.)


def predict(train, y, test):
    history = "recent" in train
    a = _features(train, history)
    center = a.mean(axis=0) if len(a) else np.zeros(a.shape[1])
    x = np.column_stack((np.ones(len(a)), a - center))
    offsets = _odds(train)
    y = np.asarray(y, dtype=float)
    # Two fixed loadings avoid estimating a full coefficient vector from
    # a handful of positive M6 outcomes. Intercepts can move separately.
    loading = np.array([[1., 1., 1.], [0., .42, .62]])
    intercept_sd = np.array([.25, .31, .37])

    def logits(params, design, offset):
        w = params[:-3].reshape(-1, 2)
        beta = w @ loading
        return offset + np.einsum("ij,jk->ik", design, beta) + params[-3:] * intercept_sd

    def objective(params):
        z = logits(params, x, offsets)
        loss = (np.logaddexp(0., z) - y * z).sum() + .5 * (params @ params)
        residual = expit(z) - y
        gradient = params.copy()
        scores = np.einsum("ij,ik->jk", x, residual)
        gradient[:-3] += (scores @ loading.T).ravel()
        gradient[-3:] += intercept_sd * residual.sum(axis=0)
        return loss, gradient

    fit = minimize(objective, np.zeros(x.shape[1] * 2 + 3), jac=True,
                   method="L-BFGS-B", options={"maxiter": 75, "ftol": 1e-9})
    b = _features(test, history)
    design = np.column_stack((np.ones(len(b)), b - center))
    p = expit(logits(fit.x, design, _odds(test)))
    # Pool any adjacent violations of nesting by isotonic regression.
    mean = p.mean(axis=1)
    upper = np.maximum.reduce((p[:, 0], .5 * (p[:, 0] + p[:, 1]), mean))
    lower = np.minimum.reduce((p[:, 2], .5 * (p[:, 1] + p[:, 2]), mean))
    middle = np.clip(p.sum(axis=1) - upper - lower, lower, upper)
    return np.column_stack((upper, middle, lower)).clip(1e-8, 1. - 1e-8)
