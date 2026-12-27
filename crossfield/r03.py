"""Ridge-regularized Firth logistic calibration with Puhr et al.'s FLIC correction."""

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit


def _features(frame):
    p = np.asarray(frame["p"], dtype=float)
    offset = logit(np.clip(np.where(np.isfinite(p), p, 0.5), 1e-6, 1 - 1e-6))
    count = np.log1p(np.maximum(0, np.asarray(frame["n4"], dtype=float)))
    return offset, np.column_stack((offset, count, frame["mag"])).astype(float)


def predict(train, y, test):
    """Correct incumbent odds using calibration slope, early M4+ count and mainshock magnitude."""
    base, raw = _features(train)
    future, new = _features(test)
    y = np.asarray(y, dtype=float).ravel()
    if not y.size:
        return expit(future)
    if y.min() == y.max():
        return np.full_like(future, np.clip(y[0], 1e-6, 1 - 1e-6))

    valid = np.isfinite(raw)
    center = np.where(valid, raw, 0).sum(0) / np.maximum(valid.sum(0), 1)
    raw = np.where(valid, raw - center, 0)
    scale = raw.std(0)
    scale[scale < 1e-8] = 1
    # Remove unidentifiable directions before computing the information determinant.
    _, s, vt = np.linalg.svd(raw / scale, full_matrices=False)
    basis = vt[s > 1e-8 * s[0]].T
    x = np.column_stack((np.ones(y.size), (raw / scale) @ basis))
    xt = (np.where(np.isfinite(new), new - center, 0) / scale) @ basis
    precision = np.full(x.shape[1], 1 / 0.35**2)
    precision[0] = 0

    def objective(beta):
        eta = base + x @ beta
        mu = expit(eta)
        weighted = x * np.sqrt(mu * expit(-eta))[:, None]
        q, r = np.linalg.qr(weighted, mode="reduced")
        diag = np.abs(np.diag(r))
        if np.any(diag == 0):
            return np.inf, np.zeros_like(beta)
        leverage = np.sum(q * q, axis=1)
        loss = np.logaddexp(0, (1 - 2 * y) * eta).sum() - np.log(diag).sum()
        grad = x.T @ (mu - y + leverage * (mu - 0.5))
        return loss + 0.5 * (precision * beta) @ beta, grad + precision * beta

    initial = np.zeros(x.shape[1])
    fit = minimize(objective, initial, jac=True, method="BFGS")
    beta = fit.x if np.isfinite(fit.fun) and fit.fun <= objective(initial)[0] else initial

    # FLIC holds slopes fixed and matches the observed training event fraction.
    linear = base + x[:, 1:] @ beta[1:]
    rate = y.mean()
    shift = brentq(lambda a: expit(linear + a).mean() - rate,
                   logit(rate) - linear.max() - 1, logit(rate) - linear.min() + 1)
    return np.clip(expit(future + xt @ beta[1:] + shift), 1e-6, 1 - 1e-6)
