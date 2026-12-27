"""A magnitude-relative productivity correction on the cumulative hazard scale.

Excess early activity may persist differently at depth and in thrust-dominated
settings. The M4 share of that activity also gives a noisy indication of the
size distribution. Use a regularized Bernoulli survival model to adjust the
frozen hazard, allowing modest recalibration at the extremes of the forecast.
"""

import numpy as np
from scipy.optimize import minimize


def _exposure(mag):
    # Fixed productivity law, in units of one M5.5 mainshock.
    return np.power(10.0, 0.85 * (mag - 5.5))


def _design(frame, rate, center):
    p = frame["p"].to_numpy(dtype=float)
    hazard = -np.log1p(-p)
    mag, depth, n3, n4 = frame[["mag", "depth", "n3", "n4"]].to_numpy(dtype=float).T
    expected = rate * _exposure(mag)
    # Pseudocounts soften the evidence from quiet sequences. At b=1, about
    # one in ten M3+ events should also reach M4.
    activity = np.tanh(np.log((n3 + 1.5) / (expected + 1.5)) / 1.5)
    large_share = np.tanh(np.log((n4 + 1.0) / (0.1 * n3 + 1.0)))
    deep = np.tanh(np.log((depth.clip(min=0) + 10.0) / 35.0))

    ok, dist, coherence, thrust, normal, strike = frame[
        ["fm_ok", "fm_dist", "fm_coherence", "fm_thrust", "fm_normal", "fm_strike"]
    ].to_numpy(dtype=float).T
    confidence = ok * (0.3 + 0.7 * coherence) / (1.0 + (dist / 150.0) ** 2)
    compression = confidence * (thrust - normal)
    lateral = confidence * (1.5 * strike - 0.5)

    # Column scales are prior standard deviations for log-hazard effects.
    design = np.column_stack((
        np.full_like(p, 0.10),
        0.18 * np.tanh((np.log(hazard) - center) / 2.0),
        0.12 * np.tanh(mag - 5.5),
        0.20 * activity,
        0.14 * large_share,
        0.16 * deep,
        0.14 * compression,
        0.12 * lateral,
        0.10 * activity * deep,
        0.09 * activity * compression,
    ))
    return hazard, design


def predict(train, y, test):
    """Fit one penalized complementary log-log correction to the frozen p."""
    # Downweight large exposures so a few very large shocks do not set
    # the reference rate. Add one prior exposure with three early events.
    exposure = _exposure(train["mag"].to_numpy(dtype=float))
    weights = 1.0 / (1.0 + exposure)
    rate = (3.0 + weights @ train["n3"].to_numpy(dtype=float)) / (1.0 + weights @ exposure)
    center = np.mean(np.log(-np.log1p(-train["p"].to_numpy(dtype=float))))
    base, x = _design(train, rate, center)
    y = np.asarray(y, dtype=float)

    def objective(beta):
        h = np.maximum(base * np.exp(x @ beta), np.finfo(float).tiny)
        prob = -np.expm1(-h)
        loss = (1.0 - y) @ h - y @ np.log(prob) + 0.5 * (beta @ beta)
        score = (1.0 - y) * h - y * (h / prob) * np.exp(-h)
        return loss, x.T @ score + beta

    size = x.shape[1]
    fit = minimize(objective, np.zeros(size), jac=True, method="L-BFGS-B",
                   bounds=[(-4.0, 4.0)] * size)
    base_test, x_test = _design(test, rate, center)
    # Temper uncertain extrapolations and limit hazard changes to a factor of two.
    limit = np.log(2.0)
    change = limit * np.tanh((0.8 / limit) * (x_test @ fit.x))
    result = -np.expm1(-base_test * np.exp(change))
    return np.minimum(result, np.nextafter(1.0, 0.0))
