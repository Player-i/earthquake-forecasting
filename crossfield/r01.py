import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def _inputs(frame):
    p = np.asarray(frame["p"], dtype=float)
    offset = logit(np.clip(np.nan_to_num(p, nan=0.5), 1e-6, 1 - 1e-6))
    n3 = np.asarray(frame["n3"], dtype=float)
    n4 = np.asarray(frame["n4"], dtype=float)
    counts = np.column_stack((n3, n4))
    roots = np.cbrt(np.where(np.isfinite(counts), np.maximum(counts, 0), 0))
    return offset, np.column_stack((np.ones(len(p)), n4 == 0, roots))


def predict(train, y, test):
    """Adjust incumbent log odds using zero M4+ occurrence and cube-root early counts."""
    offset, x = _inputs(train)
    base, z = _inputs(test)
    if not len(x):
        return expit(base)

    # Sloughter-style occurrence regression separates a dry M4+ window
    # from the continuous count response. Center on training sequences only.
    center = x[:, 1:].mean(axis=0)
    x[:, 1:] -= center
    z[:, 1:] -= center
    # Prior standard deviations on the log-odds scale, per raw feature unit.
    precision = np.array([0.35, 0.30, 0.10, 0.20]) ** -2
    sign = 1.0 - 2.0 * np.asarray(y, dtype=float)

    def objective(beta):
        margin = sign * (offset + x @ beta)
        penalty = precision * beta
        loss = np.logaddexp(0, margin).sum() + 0.5 * beta.dot(penalty)
        return loss, x.T @ (sign * expit(margin)) + penalty

    fit = minimize(objective, np.zeros(4), jac=True, method="BFGS")
    beta = fit.x if np.isfinite(fit.x).all() else np.zeros(4)
    return np.clip(expit(base + z @ beta), 1e-6, 1 - 1e-6)
