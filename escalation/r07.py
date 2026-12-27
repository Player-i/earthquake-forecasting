"""Partial pooling of logistic corrections to the three Omori forecasts.

A common coefficient, a linear change per magnitude and a smaller independent
deviation give each predictor three correlated slopes.  The Gaussian penalty
below integrates those components into a three-by-three precision matrix.
All feature multipliers encode prior scales in log odds.  No test statistics
or state from previous fits are used.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def _design(frame, full):
    def col(name, default=0.0):
        a = frame[name].to_numpy(dtype=float)
        return np.where(np.isfinite(a), a, default)

    prob = np.column_stack([col("p" + str(k), 10.0 ** (3-k))
                            for k in range(4, 7)])
    prob = np.clip(prob, 1e-8, 1 - 1e-6)
    offset = np.log(prob) - np.log1p(-prob)
    m = col("mag", 5)
    depth = np.maximum(col("depth", 10), 0)
    age = np.maximum(col("age", 2), 0)
    start = np.maximum(age, col("start", 2))
    n3, n4, n5, n6, n7 = [np.maximum(col("n" + str(k)), 0)
                          for k in range(3, 8)]

    # Stabilize the observed M4 fraction toward 1/10 for small samples.
    # Large positive values can indicate missing small earthquakes.
    deficit = np.log((10*n4 + 5) / (n3 + 5))
    high = np.log((10*n5 + 4) / (n4 + 4))
    # Approximate the largest event by its occupied one-unit band when
    # only cumulative counts are available.
    largest = 3.28 + sum((n > 0).astype(float) for n in (n4, n5, n6, n7))
    if full:
        largest = col("maxmag", largest)
    gap = m - largest
    x = [
        np.ones(len(m)),
        .25 * np.clip(offset[:, 0] + 1, -5, 6),
        .30 * np.maximum(offset[:, 0], 0),
        .48 * (m - 5),
        .35 * np.maximum(m - 6, 0),
        .36 * np.log((depth + 10) / 25),
        .38 * np.maximum(np.log((depth + 10) / 60), 0),
        .32 * np.log(np.maximum(col("radius", 50), 1) / 50),
        .32 * np.log((age + .1) / 2.1),
        .38 * np.log((start + .1) / (age + .1)),
        .42 * (np.log1p(n3) - 1.5),
        .46 * np.log1p(n4),
        .37 * np.log1p(n5),
        .32 * np.log1p(n6 + n7),
        .45 * deficit,
        .42 * np.maximum(deficit, 0),
        .31 * high,
        .31 * (gap - 1),
        .57 * np.maximum(.65 - gap, 0),
        .36 * np.maximum(-gap, 0),
    ]
    if full:
        # Recent activity relative to the whole window helps distinguish
        # ongoing bursts and secondary triggers from quickly fading sequences.
        late3 = np.maximum(n3 - col("d1"), 0)
        late4 = np.maximum(n4 - col("d1_4"), 0)
        x.extend([
            .42 * np.log1p(late3),
            .47 * np.log1p(late4),
            .40 * np.log1p(np.maximum(col("recent"), 0)),
            .25 * np.log1p(np.maximum(col("last6"), 0)),
            .40 * (col("last", 1) - 1),
            .54 * (late3 - .2*n3) / (n3 + 1),
            .44 * (col("avgmag", 3.6) - 3.6),
            .30 * np.log1p(np.maximum(col("energy"), 0)),
            .85 * (col("radial", .4) - .4),
            .47 * (col("outer", .3) - .3),
        ])
    return np.clip(np.column_stack(x), -4, 4), offset


def predict(train, y, test):
    """Fit a joint penalized Bernoulli likelihood, then enforce nesting."""
    full = "recent" in train
    x, offset = _design(train, full)
    xt, prior = _design(test, full)
    outcomes = np.asarray(y, dtype=float).reshape(-1, 3)
    # The adjacent thresholds share more information than the endpoints.
    level = np.array([-1., 0., 1.])
    precision = np.linalg.inv(np.ones((3, 3)) + .31**2 * np.outer(level, level)
                              + .19**2 * np.eye(3))

    def objective(flat):
        b = flat.reshape(-1, 3)
        z = offset + np.einsum("ij,jk->ik", x, b)
        penalty_grad = b @ precision
        loss = (np.logaddexp(0., z) - outcomes*z).sum()
        grad = np.einsum("ij,ik->jk", x, expit(z) - outcomes)
        return (loss + .5 * (b * penalty_grad).sum(),
                (grad + penalty_grad).ravel())

    result = minimize(objective, np.zeros(3*x.shape[1]), jac=True,
                      method="L-BFGS-B", options={"maxiter": 100, "ftol": 1e-10})
    b = result.x.reshape(-1, 3)
    logits = prior + np.einsum("ij,jk->ik", xt, b)
    p = np.clip(expit(logits), 1e-8, 1-1e-8)
    # Equal-weight isotonic projection for three decreasing probabilities.
    a, b, c = p.T
    avg = (a + b + c) / 3
    top = np.maximum(np.maximum(a, (a+b)/2), avg)
    bottom = np.minimum(np.minimum(c, (b+c)/2), avg)
    return np.column_stack((top, np.clip(b, bottom, top), bottom))
