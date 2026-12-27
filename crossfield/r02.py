import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def _basis(frame):
    p = np.asarray(frame["p"], dtype=float)
    p = np.clip(np.nan_to_num(p, nan=0.5), 1e-9, 1 - 1e-9)
    return np.column_stack((np.log(p), -np.log1p(-p), np.ones_like(p)))


def predict(train, y, test):
    """Apply monotone beta calibration with a fixed ridge penalty toward identity."""
    x = _basis(train)
    y = np.asarray(y, dtype=float)
    identity = np.array([1., 1., 0.])
    # Independent Gaussian priors with standard deviation 0.2.
    precision = 25.0

    def objective(theta):
        z = x @ theta
        delta = theta - identity
        loss = np.logaddexp(0., (1. - 2. * y) * z).sum()
        grad = x.T @ (expit(z) - y)
        return loss + 0.5 * precision * (delta @ delta), grad + precision * delta

    fit = minimize(objective, identity, jac=True, method="L-BFGS-B",
                   bounds=[(0., None), (0., None), (None, None)])
    theta = fit.x if fit.success and np.isfinite(fit.x).all() else identity
    return np.clip(expit(_basis(test) @ theta), 1e-6, 1 - 1e-6)
