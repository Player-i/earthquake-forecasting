"""Beta calibration of the frozen M4+ forecast.

An overconfident forecast may need different shrinkage in its two tails.
Allow the overall calibration slope and level to vary modestly with the
availability of nearby, mutually consistent focal mechanisms. All corrections
have zero-centered Gaussian priors, so the reference forecast is the default.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def _features(frame):
    p = frame["p"].to_numpy(dtype=float)
    low, high = np.log(p), -np.log1p(-p)
    distance = frame["fm_dist"].to_numpy(dtype=float)
    coherence = frame["fm_coherence"].to_numpy(dtype=float)
    support = frame["fm_ok"].to_numpy(dtype=float) * (0.5 + 0.5 * coherence)
    support /= 1.0 + (distance / 120.0) ** 2
    # Sum is the logit. Difference permits unequal slopes in the two tails.
    return p, np.column_stack((low + high, low - high, support))


def predict(train, y, test):
    p, raw = _features(train)
    weights = p * (1.0 - p)
    center = np.average(raw, axis=0, weights=weights)
    interaction_center = np.average(
        (raw[:, 0] - center[0]) * (raw[:, 2] - center[2]), weights=weights
    )

    def design(values):
        odds, shape, support = (values - center).T
        # Prior standard deviations in log-odds units. Centering with the
        # baseline information weights separates shifts from slope changes.
        return np.column_stack((
            np.full_like(odds, 0.09),
            0.09 * odds,
            0.07 * shape,
            0.16 * support,
            0.13 * (odds * support - interaction_center),
        ))

    x = design(raw)

    def objective(coef):
        logits = raw[:, 0] + x @ coef
        loss = np.sum(np.logaddexp(0.0, logits) - y * logits)
        gradient = x.T @ (expit(logits) - y) + coef
        return loss + 0.5 * (coef @ coef), gradient

    # The bounds keep both tail slopes positive at every support level.
    fit = minimize(objective, np.zeros(5), jac=True, method="L-BFGS-B",
                   bounds=[(-3.0, 3.0)] * 5)
    _, future = _features(test)
    return expit(future[:, 0] + design(future) @ fit.x)
