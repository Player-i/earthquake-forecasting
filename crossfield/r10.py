import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def _log_odds(frame):
    probs = np.column_stack([
        np.asarray(frame[name], dtype=float)
        for name in ("p", "learned", "etas", "omori")
    ])
    probs = np.clip(probs, 1e-6, 1 - 1e-6)
    baseline = np.nan_to_num(probs[:, :1], nan=0.5)
    return logit(np.where(np.isnan(probs), baseline, probs))


def predict(train, y, test):
    """Pool Bernoulli forecasts geometrically with weights shrunk toward the incumbent."""
    x = _log_odds(train)
    y = np.asarray(y, dtype=float)
    anchor = np.array([1., 0., 0., 0.])
    # A 0.2 weight scale limits departures when forecasts agree closely.
    precision = 25.

    def objective(weights):
        z = x @ weights
        delta = weights - anchor
        loss = np.sum(np.logaddexp(0., z) - y * z)
        grad = x.T @ (expit(z) - y)
        return loss + 0.5 * precision * (delta @ delta), grad + precision * delta

    fit = minimize(
        objective, anchor, method="SLSQP", jac=True, bounds=[(0., 1.)] * 4,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1.,
                     "jac": lambda w: np.ones_like(w)},
    )
    weights = np.maximum(fit.x, 0.)
    if not fit.success or not np.isfinite(weights).all() or weights.sum() == 0.:
        weights = anchor
    return expit(_log_odds(test) @ (weights / weights.sum()))
