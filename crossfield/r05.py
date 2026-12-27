import numpy as np
from scipy.optimize import minimize


def _hazard(x):
    p = np.asarray(x["p"], dtype=float)
    p = np.nan_to_num(p, nan=0.5)
    return -np.log1p(-np.clip(p, 1e-12, 1 - 1e-12))


def _marginal_hazard(h, params):
    log_scale, variance = params
    h = h * np.exp(log_scale)
    # Laplace transform of unit-mean gamma frailty, including its constant limit.
    return h if variance == 0 else np.log1p(variance * h) / variance


def predict(train, y, test):
    """Fit a hazard multiplier and gamma frailty variance to seven-day event risk."""
    baseline = _hazard(train)
    events = np.asarray(y, dtype=bool)

    def loss(params):
        h = _marginal_hazard(baseline, params)
        nll = h[~events].sum() - np.log(-np.expm1(-h[events])).sum()
        # Normal prior on log scale and half-normal prior on frailty variance.
        return nll + 0.5 * ((params[0] / 0.25)**2 + (params[1] / 0.5)**2)

    origin = np.zeros(2)
    fit = minimize(loss, origin, method="L-BFGS-B",
                   bounds=[(-5, 5), (0, None)])
    params = fit.x if fit.success and np.isfinite(fit.fun) else origin
    risk = -np.expm1(-_marginal_hazard(_hazard(test), params))
    return np.clip(risk, 1e-6, 1 - 1e-6)
