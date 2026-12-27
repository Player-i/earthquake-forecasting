"""Partially pooled day-two activity and spatial spread."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def _value(frame, name, default=0.0):
    x = np.asarray(frame[name], dtype=float)
    return np.where(np.isfinite(x), x, default)


def _history(frame):
    n = np.maximum(_value(frame, "n"), 0.0)
    day2 = np.clip(n - _value(frame, "d1"), 0, n)
    radial = np.clip(_value(frame, "radial", 0.4), 0, 1)
    outer = np.clip(_value(frame, "outer", 0.4), 0, 1)
    return n, day2, radial, outer


def _pool(train):
    # Each sequence contributes at most one unit to the common prior.
    n, day2, radial, outer = _history(train)
    weight = n / (n + 6.0)
    denominator = weight.sum() + 2.0
    time_mean = ((day2 / (n + 6.0)).sum() + 0.36) / denominator
    return (np.clip(time_mean, 0.03, 0.9),
            (weight @ radial + 0.8) / denominator,
            (weight @ outer + 0.8) / denominator)


def _design(frame, pool):
    # Scales specify prior standard deviations for log-odds effects.
    offset = logit(np.clip(_value(frame, "omori", 0.1), 1e-5, 1 - 1e-5))
    n3 = np.maximum(_value(frame, "n3"), 1.0)
    n4 = np.clip(_value(frame, "n4"), 0, n3)
    n5 = np.clip(_value(frame, "n5"), 0, n4)
    columns = [
        np.ones(len(frame)),
        0.35 * (offset + 1.5),
        0.45 * (_value(frame, "mag", 5.0) - 5.0),
        0.32 * np.arcsinh(_value(frame, "depth") / 35.0),
        0.35 * np.log1p(n3 / 5.0),
        0.50 * np.log((n4 + 0.7) / (0.1 * n3 + 0.7)),
        0.22 * np.log((n5 + 0.5) / (0.1 * n4 + 0.5)),
    ]
    if pool is not None:
        time_mean, radial_mean, outer_mean = pool
        n, day2, radial, outer = _history(frame)
        second3 = np.clip(n3 - _value(frame, "d1_3"), 0, n3)
        second4 = np.clip(n4 - _value(frame, "d1_4"), 0, n4)
        late = np.clip(_value(frame, "last6"), 0, day2)

        # Six prior events stabilize sparse sequences. For nested magnitude
        # bands, measure additional late activity relative to the enclosing
        # band. Identical bands then contribute exactly zero extra evidence.
        weight = n / (n + 6.0)
        fraction = (day2 + 6.0 * time_mean) / (n + 6.0)
        shift = np.clip(np.log(fraction / time_mean), -2.5, 2.5)
        expected3 = n3 * day2 / np.maximum(n, 1.0)
        expected4 = n4 * second3 / n3
        distance = weight * (radial - radial_mean)
        fringe = weight * (outer - outer_mean)
        columns.extend([
            0.65 * shift,
            0.35 * np.log((second3 + 1.0) / (expected3 + 1.0)),
            0.30 * np.log((second4 + 0.7) / (expected4 + 0.7)),
            0.32 * np.log((late + 1.0) / (0.2 * day2 + 1.0)),
            1.15 * distance,
            0.75 * fringe,
            0.50 * shift * (distance + fringe),
        ])
    return offset, np.column_stack(columns)


def predict(train, y, test):
    pool = _pool(train) if "d1" in train else None
    offset, x = _design(train, pool)
    y = np.asarray(y, dtype=float).reshape(-1)

    def objective(beta):
        eta = offset + x @ beta
        loss = np.logaddexp(0.0, eta).sum() - y @ eta + 0.5 * (beta @ beta)
        return loss, x.T @ (expit(eta) - y) + beta

    initial = np.zeros(x.shape[1])
    fit = minimize(objective, initial, jac=True, method="BFGS")
    beta = fit.x if np.isfinite(fit.x).all() else initial
    offset, x = _design(test, pool)
    return np.clip(expit(offset + np.sum(x * beta, axis=1)), 1e-7, 1 - 1e-7)
