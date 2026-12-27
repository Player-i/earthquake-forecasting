"""Historical loading and fault regime may modify the odds of an M4+ event.

Many past sources and large absolute loads can indicate persistent activity
even if their signed stresses cancel. The residual signed load may have a
different effect in different fault regimes. Distant or inconsistent focal
mechanisms provide weaker evidence for these regime-specific corrections.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def _exposure(frame):
    return np.log1p(frame[["stress_count", "stress_abs"]].to_numpy(dtype=float))


def _features(frame, exposure_center):
    # Limit the influence of unusually prolific or nearby historical sources.
    count, load = np.tanh((_exposure(frame) - exposure_center) / [2.0, 2.5]).T

    # One kPa of unresolved load regularizes the signed fraction near zero.
    net = frame["stress_signed"].to_numpy() / (1.0 + frame["stress_abs"].to_numpy())
    net = np.clip(net, -1.0, 1.0)

    coherence = frame["fm_coherence"].to_numpy()
    proximity = frame["fm_ok"].to_numpy() / (1.0 + (frame["fm_dist"].to_numpy() / 150.0) ** 2)
    confidence = proximity * (0.35 + 0.65 * coherence)
    fractions = frame[["fm_thrust", "fm_normal", "fm_strike"]].to_numpy(dtype=float)
    # Symmetric contrasts give all three end members the same prior variance.
    regime = confidence[:, None] * (fractions - 1.0 / 3.0)

    # Column scales set prior standard deviations in log odds.
    return np.column_stack((
        0.15 * count,
        0.20 * load,
        0.22 * net,
        0.18 * proximity * (coherence - 0.5),
        0.23 * regime,
        0.13 * regime * net[:, None],
    ))


def predict(train, y, test):
    p = train["p"].to_numpy(dtype=float)
    offset = logit(p)
    information = p * (1.0 - p)
    center = np.average(_exposure(train), axis=0, weights=information)
    x = _features(train, center)
    # Preserve the baseline event rate to first order in the correction.
    mean = np.average(x, axis=0, weights=information)
    x -= mean

    def objective(beta):
        z = offset + x @ beta
        loss = np.sum(np.logaddexp(0.0, z) - y * z) + 0.5 * (beta @ beta)
        gradient = x.T @ (expit(z) - y) + beta
        return loss, gradient

    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    delta = (_features(test, center) - mean) @ fit.x
    # Bound extrapolation to roughly a factor of two in the original odds.
    return expit(logit(test["p"].to_numpy(dtype=float)) + 0.7 * np.tanh(delta / 0.7))
