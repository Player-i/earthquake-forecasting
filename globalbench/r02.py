"""Empirical Bayes productivity with Gutenberg–Richter magnitude thinning."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, expit, gammaln


def _history(frame):
    mag = np.asarray(frame["mag"], float) - 5.0
    depth = np.log1p(np.maximum(np.asarray(frame["depth"], float), 0) / 40)
    design = np.column_stack((np.ones(len(frame)), mag, depth))
    counts = np.column_stack([np.asarray(frame[key], float)
                              for key in ("n3", "n4", "n5", "n6", "n7")])
    # Omori p=1, with productivity measured per two-day reference window.
    age = np.maximum(np.asarray(frame["age"], float), 1e-5)
    start = np.maximum(np.asarray(frame["start"], float), age)
    exposure = np.log1p(age / 0.05) / np.log1p(2 / 0.05)
    future = np.log1p(7 / (start + 0.05)) / np.log1p(2 / 0.05)
    return design, counts, exposure, future


def _productivity(history):
    design, counts, exposure, _ = history
    n = counts[:, 0]
    log_exposure = np.log(exposure)
    center = np.array([0.0, 1.7, -0.55, np.log(0.4)])
    precision = max(1, len(n) / 5000) / np.square([1.5, 0.7, 0.6, 1.0])

    def objective(theta):
        # Condition the negative binomial likelihood on n3 >= 1.
        k = np.exp(theta[3])
        eta = design @ theta[:3] + log_exposure - theta[3]
        q = expit(eta)
        t = np.logaddexp(0, eta)
        positive = -np.expm1(-k * t)
        ll = (gammaln(n + k) - gammaln(k) - k * t
              - n * np.logaddexp(0, -eta) - np.log(positive))
        d_mean = n * (1 - q) - k * q / positive
        d_shape = (k * (digamma(n + k) - digamma(k))
                   - n * (1 - q) - k * (t - q) / positive)
        score = np.r_[design.T @ d_mean, d_shape.sum()]
        delta = theta - center
        penalty = precision * delta
        return 0.5 * delta @ penalty - ll.sum(), penalty - score

    return minimize(objective, center, jac=True, method="L-BFGS-B",
                    bounds=[(-7, 6), (0, 3.5), (-3, 1), (-4, 2)]).x


def _forecast(history, theta, pooled):
    design, counts, exposure, future = history
    n = counts[:, 0]
    k = np.exp(theta[3])
    shape = k + n
    rate = k * np.exp(-design @ theta[:3]) + exposure

    # Each full magnitude step is another trial with the same survival
    # probability under Gutenberg–Richter. M7+ observations are censored.
    trials = 45.0 + counts[:, :-1].sum(axis=1)
    alpha = 45.0 * pooled + counts[:, 1:].sum(axis=1)
    q = alpha / trials
    # Match the first two moments of Gamma productivity times Beta survival
    # to a Gamma law, then integrate the Poisson probability of zero events.
    mean = future * shape / rate * q
    cv2_q = (1 - q) / (q * (trials + 1))
    cv2 = (1 + cv2_q) / shape + cv2_q
    hazard = np.log1p(mean * cv2) / cv2
    logit = np.clip(hazard + np.log(-np.expm1(-hazard)), -12, 8)
    adjustment = np.column_stack((design, logit, np.log(q / pooled)))
    return logit, adjustment


def predict(train, y, test):
    history = _history(train)
    counts = history[1]
    pooled = (10 + counts[:, 1:].sum()) / (100 + counts[:, :-1].sum())
    theta = _productivity(history)
    offset, design = _forecast(history, theta, pooled)
    y = np.asarray(y, float).ravel()
    # Shrink the logistic calibration toward the physical forecast.
    precision = max(1, len(y) / 3000) / np.square([1.0, 0.4, 0.35, 0.3, 0.4])

    def objective(beta):
        z = offset + design @ beta
        loss = np.sum(np.logaddexp(0, z) - y * z)
        penalty = precision * beta
        return loss + 0.5 * beta @ penalty, design.T @ (expit(z) - y) + penalty

    beta = minimize(objective, np.zeros(5), jac=True, method="L-BFGS-B",
                    bounds=[(None, None)] * 3 + [(-0.85, 1), (None, None)]).x
    offset, design = _forecast(_history(test), theta, pooled)
    return np.clip(expit(offset + design @ beta), 1e-8, 1 - 1e-8)
