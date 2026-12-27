"""Omori calibration with shrunk magnitude and timing surprises."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def _column(frame, key, fallback=0.0):
    x = np.asarray(frame[key], dtype=float)
    return np.where(np.isfinite(x), x, fallback)


def _surprise(hits, trials, rate, mass):
    # Posterior departure from a beta prior mean, in prior standard deviations.
    hits = np.clip(hits, 0.0, trials)
    departure = (hits - rate * trials) / (trials + mass)
    return np.arcsinh(departure * np.sqrt((mass + 1) / (rate * (1 - rate))))


def _design(frame, history):
    p = np.clip(_column(frame, "omori", 0.05), 1e-4, 0.999)
    offset = np.log(p) - np.log1p(-p)
    mag = _column(frame, "mag", 5.0)
    depth = np.maximum(_column(frame, "depth", 15.0), 0.0)
    n3, n4, n5, n6, n7 = [
        np.maximum(_column(frame, name), 0.0)
        for name in ("n3", "n4", "n5", "n6", "n7")
    ]
    n3 = np.maximum(n3, 1.0)

    # Under Gutenberg-Richter b=1, each further magnitude unit retains
    # one tenth of the events. Pool the sparse transitions above M4.
    low = _surprise(n4, n3, 0.10, 16.0)
    high = _surprise(n5 + n6 + n7, n4 + n5 + n6, 0.10, 8.0)
    # Compress unusually productive sequences relative to a trigger scaling
    # of 10**(0.8 * mag). The reference is three M3+ events at M5.
    surplus = np.log(n3 / 3.0) - 0.8 * np.log(10.0) * (mag - 5.0)
    fields = [
        np.ones_like(mag),
        0.24 * (offset + 2.0),
        0.36 * (mag - 5.0),
        0.22 * np.log((depth + 15.0) / 30.0),
        0.32 * np.log(n3 / 3.0),
        0.32 * np.tanh(surplus / 1.5),
        0.30 * low,
        0.24 * high,
    ]

    if history:
        maximum = _column(frame, "maxmag", 2.95)
        # One expected exceedance gives the characteristic sample maximum.
        extreme = maximum - 2.95 - np.log10(n3)
        gap = maximum - mag + 1.2
        n = np.maximum(_column(frame, "n"), 1.0)
        cut = np.clip(_column(frame, "cut", 2.95), -2.0, 6.95)
        energy = np.maximum(_column(frame, "energy"), 0.0)
        # Expected energy per event under b=1, integrating up to the cap
        # on 10**(0.7*(M-4)) and including the remaining probability mass.
        cap = 4.0 + 3.0 / 0.7
        mean = 10.0 ** (0.7 * (cut - 4.0)) * (
            1.0 - 0.7 * 10.0 ** (-0.3 * (cap - cut))
        ) / 0.3
        excess = np.log((energy + 1.0) / (n * mean + 1.0))
        # About 13% of a two-day 1/(t+0.01) history falls in day two.
        late3 = _surprise(n3 - _column(frame, "d1_3"), n3, 0.13, 8.0)
        late4 = _surprise(n4 - _column(frame, "d1_4"), n4, 0.13, 4.0)
        fields.extend([
            0.26 * np.tanh(extreme),
            0.22 * np.tanh(gap),
            0.20 * np.tanh(excess),
            0.36 * late3,
            0.28 * late4,
            0.16 * late3 * np.tanh(extreme),
        ])
    return offset, np.column_stack(fields)


def predict(train, y, test):
    history = "maxmag" in train
    offset, x = _design(train, history)
    y = np.asarray(y, dtype=float).reshape(-1)
    # Column scales set independent Gaussian prior widths on log odds.
    penalty = max(1.0, len(y) / 10000.0)

    def objective(beta):
        score = offset + x @ beta
        loss = np.sum(np.logaddexp(0.0, score) - y * score)
        grad = x.T @ (expit(score) - y)
        return loss + 0.5 * penalty * (beta @ beta), grad + penalty * beta

    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    target, design = _design(test, history)
    correction = design @ fit.x
    score = target + np.where(np.isfinite(correction), correction, 0.0)
    return np.clip(expit(score), 1e-7, 1.0 - 1e-7)
