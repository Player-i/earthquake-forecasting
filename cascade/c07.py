"""Use short- and long-term count concentration to weight forecast differences."""

import numpy as np
from scipy.special import expit, logit


def _counts(frame):
    return np.column_stack([np.asarray(frame[f"tBin{i}"], float)
                            for i in range(8)]).reshape(len(frame), 2, 4)


def _concentration(frame, counts, profile):
    # Condition on the total for each day so a change in the day-two rate
    # alone doesn't count as excess within-day clustering.
    totals = counts.sum(axis=2, keepdims=True)
    expected = -np.expm1(totals * np.log1p(-profile)).sum(axis=2)
    occupied = (counts > 0).sum(axis=2)
    excess = np.log((expected + 1) / (occupied + 1))
    burst = (excess[:, 0] + 2 * excess[:, 1]) / 3

    # Compare the historical occupancy with randomly allocating the same
    # reports across 104 weeks. Pseudocounts damp sparse catalogues.
    local = np.asarray(frame["local3"], float)
    expected = -104 * np.expm1(local * np.log1p(-1 / 104))
    occupied = 104 * (1 - np.asarray(frame["locQuiet"], float))
    background = np.log((expected + 3) / (occupied + 3))
    return np.column_stack((burst, background))


def _design(frame, level, contrast):
    def odds(prefix):
        p = np.asarray(frame[prefix + str(level)], float)
        return logit(np.clip(p, 1e-9, 1 - 1e-9))

    offset = odds("base")
    # Robustly cap the influence of extreme disagreements, especially for
    # the uncalibrated temporal forecast.
    ancestry = 0.8 * np.tanh((odds("chain") - offset) / 0.8)
    temporal = 1.5 * np.tanh((odds("et") - offset) / 1.5)
    x = np.column_stack((ancestry, temporal,
                         ancestry * contrast, temporal * contrast))
    return offset, x


def predict(train, y, test):
    counts = _counts(train)
    # Learn the normal decay within each day. Limit each sequence's
    # contribution so that a few very large bursts cannot set the profile.
    mass = (counts / np.maximum(1, counts.sum(axis=2, keepdims=True) / 8)).sum(axis=0)
    profile = (mass + 1) / (mass.sum(axis=1, keepdims=True) + 4)
    concentration = _concentration(train, counts, profile)
    center = np.mean(concentration, axis=0)
    scale = np.maximum(np.std(concentration, axis=0), [0.08, 0.18])

    def contrast(values):
        z = (values - center) / scale
        return np.tanh((z[:, 0] - z[:, 1]) / 2)

    train_contrast = contrast(concentration)
    # Shared log-odds correction. Start with a modest ancestry blend and
    # take one regularized Fisher step. Profile out network intercepts at
    # each level so regional calibration errors don't determine the slopes.
    prior = np.array([0.20, 0., 0., 0.])
    information = np.diag(1 / np.square([0.30, 0.10, 0.30, 0.12]))
    score = np.zeros(4)
    groups = np.unique(np.asarray(train["net"]), return_inverse=True)[1]
    for j, weight in enumerate((0.5, 1., 0.5)):
        offset, x = _design(train, j + 4, train_contrast)
        p = expit(offset + np.sum(x * prior, axis=1))
        variance = p * (1 - p)
        total = np.bincount(groups, weights=variance)
        for col in x.T:
            mean = np.bincount(groups, weights=variance * col) / total
            col -= mean[groups]
        information += weight * (x.T @ (variance[:, None] * x))
        score += weight * np.sum(x * (y[:, j] - p)[:, None], axis=0)

    slopes = prior + np.linalg.solve(information, score)
    test_contrast = contrast(_concentration(test, _counts(test), profile))
    offset, x = _design(test, 5, test_contrast)
    correction = 0.4 * np.tanh(np.sum(x * slopes, axis=1) / 0.4)
    return expit(offset + correction)
