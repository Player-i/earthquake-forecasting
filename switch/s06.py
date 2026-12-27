"""Shared, regularized log-odds correction from marked temporal contrasts."""

import numpy as np
from scipy.special import digamma, expit, logit


def _contrasts(frame):
    counts = frame[[f"tBin{i}" for i in range(8)]].to_numpy(dtype=float)
    peaks = frame[[f"peakBin{i}" for i in range(8)]].to_numpy(dtype=float)
    rate = np.log(10.0) * np.clip(np.asarray(frame["localSlope"]), 0.65, 1.4)
    clock = np.log1p(np.arange(9) * 0.25 / 0.03)

    def block(a, b):
        n = counts[:, a:b].sum(axis=1)
        # The expected maximum of n unit exponential marks is H_n.
        mark = rate * (peaks[:, a:b].max(axis=1) - 2.95)
        residual = mark - (digamma(n + 1.0) + np.euler_gamma)
        return n, np.where(n > 0, np.arcsinh(residual), 0.0)

    # Follow the rightmost branch of a Haar decomposition toward the cutoff.
    _, level = block(0, 8)
    features = [0.055 * level]
    for width in (4, 2, 1):
        a, b = 8 - 2 * width, 8 - width
        left, low = block(a, b)
        right, high = block(b, 8)
        # Rotate square-root counts perpendicular to the Omori expectation.
        p = (clock[8] - clock[b]) / (clock[8] - clock[a])
        detail = 2 * (np.sqrt((1 - p) * right) - np.sqrt(p * left))
        features.extend((0.065 * np.arcsinh(detail), 0.055 * (high - low)))
    return np.column_stack(features)


def predict(train, y, test):
    columns = ["r4", "r5", "r6"]

    def prior(frame):
        return np.clip(frame[columns].to_numpy(dtype=float), 1e-10, 1 - 1e-10)

    base = prior(test)
    if not len(train) or not len(test):
        return np.minimum.accumulate(base, axis=1)

    x = _contrasts(train)
    _, group = np.unique(np.asarray(train["net"]), return_inverse=True)
    seen = np.maximum(np.asarray(train["mag"]), np.asarray(train["maxmag"]))
    score = np.zeros(x.shape[1])
    information = np.eye(x.shape[1])
    center = np.zeros_like(score)
    mass = bias = 0.0

    # One ridge Fisher step about the calibrated prior. Remove regional mean
    # differences separately for each cutoff before estimating shared slopes.
    for cut, p in zip((3.95, 4.95, 5.95), prior(train).T):
        weight = np.where(seen < cut, 1.0, 0.25)
        err = weight * ((np.asarray(y) >= cut) - p)
        w = weight * p * (1 - p)
        sums = np.bincount(group, weights=w)
        means = np.column_stack([
            np.bincount(group, weights=w * col) / sums for col in x.T
        ])
        z = x - means[group]
        score += np.einsum("ij,i->j", z, err)
        information += np.einsum("ij,ik,i->jk", z, z, w)
        center += np.einsum("ij,i->j", x, w)
        mass += w.sum()
        bias += err.sum()

    beta = np.linalg.solve(information, score)
    # Only the pooled center and intercept are used at prediction time.
    shift = np.einsum("ij,j->i", _contrasts(test) - center / mass, beta)
    shift += bias / (mass + 400.0)
    shift = 0.45 * np.tanh(shift / 0.45)
    result = expit(logit(base) + shift[:, None])
    return np.minimum.accumulate(result, axis=1)
