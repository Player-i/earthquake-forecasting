"""Ridge-logistic corrections to the fixed Omori M4+ forecast."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def _offset(frame):
    p = np.asarray(frame["omori"], dtype=float)
    return logit(np.clip(p, 1e-8, 1.0 - 1e-8))


def _features(frame):
    count = np.asarray(frame["n4"], dtype=float)
    mag = np.asarray(frame["mag"], dtype=float)
    depth = np.asarray(frame["depth"], dtype=float)
    return np.column_stack((
        np.log1p(np.maximum(count, 0.0)),
        mag,
        np.log1p(np.maximum(depth, 0.0) / 20.0),
    ))


def predict(train, y, test):
    """Learn residual effects of early activity, magnitude and depth."""
    if len(train) == 0:
        return expit(_offset(test))

    raw = _features(train)
    center = raw.mean(axis=0)
    scale = np.maximum(raw.std(axis=0), [0.7, 0.6, 0.75])

    def design(values):
        z = np.clip((values - center) / scale, -5.0, 5.0)
        return np.column_stack((np.ones(len(values)), z))

    x = design(raw)
    offset = _offset(train)
    y = np.asarray(y, dtype=float).reshape(-1)
    # Zero-centered priors shrink the fitted probabilities toward Omori.
    precision = np.array([4.0, 16.0, 16.0, 16.0])

    def objective(beta):
        eta = offset + x @ beta
        penalty = precision * beta
        loss = np.logaddexp(0.0, eta).sum() - y @ eta + 0.5 * (beta @ penalty)
        grad = x.T @ (expit(eta) - y) + penalty
        return loss, grad

    fit = minimize(objective, np.zeros(4), jac=True, method="BFGS")
    beta = fit.x if np.isfinite(fit.x).all() else np.zeros(4)
    eta = _offset(test) + design(_features(test)) @ beta
    return expit(np.clip(eta, -25.0, 25.0))
