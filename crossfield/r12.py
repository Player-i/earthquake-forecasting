import numpy as np
from scipy.optimize import minimize


def predict(train, y, test):
    """Fit a regularized contamination mixture of p, certain absence and certain occurrence."""
    def baseline(frame):
        p = np.asarray(frame["p"], dtype=float)
        return np.clip(np.nan_to_num(p, nan=0.5), 0.0, 1.0)

    p = baseline(train)
    y = np.asarray(y, dtype=float)
    # Each row gives the likelihood of its observed outcome under each component.
    likelihood = np.column_stack((np.where(y == 1, p, 1 - p), 1 - y, y))
    # A hundred pseudo-observations favor 1% contamination at the training base rate.
    rate = (y.sum() + 0.5) / (y.size + 1)
    prior = np.array([99.0, 1 - rate, rate])

    def loss(tails):
        weights = np.r_[1 - tails.sum(), tails]
        if np.any(weights <= 0):
            return np.inf, np.zeros(2)
        prob = likelihood @ weights
        score = likelihood.T @ (1 / prob) + prior / weights
        return -np.log(prob).sum() - prior @ np.log(weights), score[0] - score[1:]

    initial = prior[1:] / prior.sum()
    fit = minimize(loss, initial, jac=True, method="SLSQP",
                   bounds=[(1e-12, 1)] * 2,
                   constraints={"type": "ineq", "fun": lambda t: 1 - 1e-12 - t.sum()})
    low, high = fit.x if fit.success and np.isfinite(fit.fun) else initial
    return np.clip((1 - low - high) * baseline(test) + high, 1e-6, 1 - 1e-6)
