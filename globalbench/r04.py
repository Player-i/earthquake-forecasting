"""Regularized correction to Omori odds using the timing of renewals."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expi, expit, logit


def _departure(observed, total, share):
    # Allow both counting noise and variation in decay rates across sequences.
    mean = total * share
    scale = np.sqrt(0.5 + mean * (1.0 - share) + (0.35 * mean) ** 2)
    return np.clip(np.arcsinh((observed - mean) / scale), -2.5, 2.5)


def _design(frame, timing):
    def col(name, default=0.0):
        values = np.asarray(frame[name], dtype=float)
        return np.where(np.isfinite(values), values, default)

    offset = logit(np.clip(col("omori", 0.1), 1e-5, 1.0 - 1e-5))
    n3 = np.maximum(col("n3"), 1.0)
    n4 = np.clip(col("n4"), 0.0, n3)
    # Each multiplier sets the prior standard deviation of a log-odds effect.
    features = [
        np.full_like(offset, 0.8),
        0.35 * (offset + 2.0),
        0.45 * (col("mag", 5.0) - 5.0),
        0.25 * np.log1p(np.maximum(col("depth"), 0.0) / 35.0),
        0.32 * np.log(n3 / 4.0),
        0.28 * (np.log1p(n4) - np.log1p(0.1 * n3)),
    ]
    if timing:
        # With rate proportional to 1/(t+c), event times are uniform on
        # this clock conditional on the number observed in the history.
        c = 0.04
        age = np.clip(col("age", 2.0), 1.001, 30.0)
        horizon = np.log1p(age / c)
        day2 = horizon - np.log1p(1.0 / c)
        late_share = day2 / horizon
        n = np.maximum(col("n"), 1.0)
        late = n - np.clip(col("d1"), 0.0, n)
        late3 = n3 - np.clip(col("d1_3"), 0.0, n3)
        late4 = n4 - np.clip(col("d1_4"), 0.0, n4)
        features.extend([
            0.28 * _departure(late, n, late_share),
            0.24 * _departure(late3, n3, late_share),
            0.20 * _departure(late4, n4, late_share),
        ])

        # Separate acceleration within day two from a generally busy day.
        six_share = -np.log1p(-0.25 / (age + c)) / day2
        six_share = np.minimum(six_share, 1.0)
        features.append(0.24 * _departure(col("last6"), late, six_share))
        # Integrate the exponential recency kernel against the Omori clock.
        end = 4.0 * (age + c)
        recent_share = np.exp(-end) * (expi(end) - expi(4.0 * c)) / horizon
        features.append(0.24 * _departure(col("recent"), n, recent_share))

        # Both endpoint gaps have expected clock length 1/(n+1). A short
        # final gap and a delayed onset both give positive timing signals.
        first = np.clip(col("first"), 0.0, age)
        last = np.clip(col("last"), 0.0, age)
        onset = np.log1p(first / c) / horizon
        idle = np.log1p((age - last) / (last + c)) / horizon
        for gap, weight in ((onset, 0.14), (idle, -0.20)):
            ratio = (0.15 + (n + 1.0) * gap) / 1.15
            features.append(weight * np.clip(np.log(ratio), -2.0, 2.0))
    return offset, np.column_stack(features)


def predict(train, y, test):
    timing = "d1" in train
    offset, x = _design(train, timing)
    sign = 1.0 - 2.0 * np.asarray(y, dtype=float).reshape(-1)

    def loss(beta):
        margin = sign * (offset + x @ beta)
        value = np.logaddexp(0.0, margin).sum() + 0.5 * (beta @ beta)
        grad = x.T @ (sign * expit(margin)) + beta
        return value, grad

    fit = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    beta = fit.x if np.isfinite(fit.x).all() else np.zeros(x.shape[1])
    baseline, features = _design(test, timing)
    return np.clip(expit(baseline + features @ beta), 1e-7, 1.0 - 1e-7)
