import numpy as np
from scipy.optimize import minimize_scalar


def _renewal(x):
    def col(name):
        return np.asarray(x[name], dtype=float)

    p = np.clip(np.nan_to_num(col("p"), nan=0.5), 1e-6, 1 - 1e-6)
    age, first, total = col("age"), col("d1_3"), col("n3")
    valid = ((col("has_day1") == 1) & np.isfinite(age) & (age > 1)
             & np.isfinite(first) & np.isfinite(total) & (total >= first)
             & (first >= 0))
    # Measure each generation in Omori exposure units, so ordinary
    # time decay corresponds to a reproduction factor of one.
    exposure = np.log((np.where(valid, age, 2.) + 0.05) / 1.05) / np.log(21.)
    expected = np.where(valid, first, 0.) * exposure
    observed = np.where(valid, total - first, 0.)
    # Gamma(4, 4) prior for reproduction relative to ordinary decay.
    log_r = np.log(observed + 4.) - np.log(expected + 4.)
    # Renew daily, halving the log reproduction anomaly each generation.
    # Weight each day's descendants by its share of baseline hazard.
    start = np.where(valid, age, 2.) + 0.05
    day = np.arange(7)
    weights = np.log1p(1. / (start[:, None] + day))
    weights /= weights.sum(axis=1, keepdims=True)
    persistence = np.cumsum(0.5 ** day)
    return -np.log1p(-p), weights @ persistence * log_r


def predict(train, y, test):
    """Estimate a regularized renewal correction to seven-day cumulative hazard."""
    hazard, signal = _renewal(train)
    y = np.asarray(y, dtype=float)

    def loss(beta):
        h = hazard * np.exp(np.clip(beta * signal, -30., 30.))
        return np.where(y == 1, -np.log(-np.expm1(-h)), h).sum() + 0.5 * (beta / 0.2)**2

    fit = minimize_scalar(loss, bounds=(0., 1.), method="bounded")
    beta = fit.x if fit.success and fit.fun < loss(0.) else 0.
    hazard, signal = _renewal(test)
    h = hazard * np.exp(np.clip(beta * signal, -30., 30.))
    return np.clip(-np.expm1(-h), 1e-6, 1 - 1e-6)
