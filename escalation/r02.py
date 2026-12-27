"""Continuation-ratio calibration of the Omori / Gutenberg-Richter forecast.

Each logistic regression starts from the prior conditional odds. A ridge
penalty shrinks its correction toward zero, more strongly for rarer thresholds.
The risk set for a higher threshold is the set of positives at the previous
threshold. Multiplying the three fitted conditional probabilities therefore
gives nested marginal probabilities without any post-fit sorting.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def _design(frame, full):
    def col(name, fallback=0.0):
        a = np.asarray(frame[name], dtype=float)
        return np.where(np.isfinite(a), a, fallback)

    def count(name):
        return np.maximum(col(name), 0.0)

    p4 = np.clip(col("p4", 0.1), 1e-8, 1 - 1e-8)
    p5 = np.clip(col("p5", p4 / 10), 1e-10, p4 * (1 - 1e-8))
    p6 = np.clip(col("p6", p5 / 10), 1e-12, p5 * (1 - 1e-8))
    q = np.column_stack((p4, p5 / p4, p6 / p5))
    offsets = np.log(q) - np.log1p(-q)

    n3, n4, n5, n6 = (count("n" + str(k)) for k in range(3, 7))
    age = np.maximum(col("age", 2), 0.01)
    # Weights encode prior standard deviations for the M4 log-odds
    # correction per transformed unit. Keep correlated proxies conservative.
    features = [
        0.30 * np.clip(offsets[:, 0], -6, 5),
        0.40 * col("mag", 5.5),
        0.32 * np.log(10 + count("depth")),
        0.20 * np.log(1 + count("radius")),
        0.25 * np.log(age),
        0.35 * np.log1p(np.maximum(col("start", age) - age, 0)),
        0.50 * np.log1p(n3),
        0.45 * np.log1p(n4),
        0.30 * np.log1p(n5),
        0.20 * np.log1p(n6),
        0.32 * (n4 > 0),
        0.22 * (n5 > 0),
    ]
    if full:
        # Recent activity relative to earlier activity helps distinguish
        # decaying sequences from sequences still accelerating at issuance.
        features.extend([
            0.55 * np.log1p(count("recent")),
            0.25 * np.log1p(count("last6")),
            0.50 * np.clip(count("last") / age, 0, 1),
            0.42 * np.log1p(np.maximum(n3 - count("d1"), 0)),
            0.42 * np.log1p(np.maximum(n4 - count("d1_4"), 0)),
            0.30 * col("maxmag", 4),
            0.34 * col("avgmag", 3.5),
            0.23 * np.log1p(count("energy")),
            0.65 * col("radial", 0.5),
            0.35 * col("outer", 0.5),
        ])
    return offsets, np.column_stack(features)


def _fit(x, offset, target):
    # Penalize the intercept as well, so even a single-class risk set
    # has a finite estimate. An empty risk set recovers the prior.
    initial = np.zeros(x.shape[1])
    if not len(target):
        return initial

    def objective(beta):
        z = offset + np.einsum("ij,j->i", x, beta)
        loss = np.logaddexp(0, (1 - 2 * target) * z).sum()
        grad = np.einsum("ij,i->j", x, expit(z) - target)
        return loss + 0.5 * beta.dot(beta), grad + beta

    return minimize(objective, initial, jac=True, method="L-BFGS-B",
                    options={"maxiter": 70, "ftol": 1e-10}).x


def predict(train, y, test):
    """Return seven-day marginal exceedance probabilities for M4, M5, M6."""
    full = "recent" in train
    offsets, x = _design(train, full)
    test_offsets, xt = _design(test, full)
    y = np.asarray(y, dtype=float)
    for k, (scale, intercept) in enumerate(((1., 1.2), (.52, .55), (.28, .40))):
        risk = y[:, k - 1] > 0 if k else np.ones(len(y), dtype=bool)
        if not risk.any():
            continue
        center = x[risk].mean(axis=0)

        def design(a):
            return np.column_stack((np.full(len(a), intercept),
                                    scale * np.clip(a - center, -3, 3)))

        beta = _fit(design(x[risk]), offsets[risk, k], y[risk, k])
        test_offsets[:, k] += np.einsum("ij,j->i", design(xt), beta)

    return np.cumprod(np.clip(expit(test_offsets), 1e-8, 1 - 1e-8), axis=1)
