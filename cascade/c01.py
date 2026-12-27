"""Transfer M4 rate corrections to M5 using a local Gutenberg–Richter tail."""

import numpy as np


def _features(rows, cuts):
    # Use the less detection-sensitive historical count for activity strata.
    count = np.maximum(np.nan_to_num(np.asarray(rows["local35"], float)), 0)
    group = np.searchsorted(cuts, count)
    design = np.column_stack((np.ones(len(rows)), np.eye(3)[group]))

    p4 = np.clip(np.asarray(rows["base4"], float), 1e-10, 1 - 1e-10)
    p5 = np.clip(np.asarray(rows["base5"], float), 1e-12, p4)
    h4, h5 = -np.log1p(-p4), -np.log1p(-p5)

    # A unit increase in threshold multiplies the event rate by 10**(-b).
    # Compare the prior's implied b to the historical estimate, borrowing
    # the wider area's slope when the 100 km sample is small.
    implied = np.log(h4 / h5) / np.log(10)
    area = np.asarray(rows["areaTailB"], float)
    area = np.where(np.isfinite(area), area, implied)
    local = np.asarray(rows["locTailB"], float)
    local = np.where(np.isfinite(local), local, area)
    historical = area + count / (count + 50) * (local - area)
    gap = np.clip(np.log(10) * (implied - historical), -1, 1)
    return design, h4, h5, gap


def _fit(x, y, offset, scales, *, rate):
    """Penalized Fisher scoring with a zero-centered Gaussian prior."""
    precision = 1 / np.square(scales)
    coef = np.zeros(x.shape[1])
    for _ in range(5):
        shift = np.einsum("ij,j->i", x, coef)
        if rate:
            h = offset * np.exp(shift)
            p = -np.expm1(-h)
            score = (y - p) * (h / p)
            info = h * h * np.exp(-h) / p
        else:
            # Offset is the prior conditional probability given an M4 hit.
            p = offset / (offset + (1 - offset) * np.exp(-shift))
            score = y - p
            info = p * (1 - p)
        grad = np.einsum("ij,i->j", x, score) - precision * coef
        fisher = np.einsum("ij,i,ik->jk", x, info, x) + np.diag(precision)
        coef += np.linalg.solve(fisher, grad)
        coef = np.clip(coef, -0.4, 0.4)
    return coef


def predict(train, y, test):
    """Return one probability per seed, with all fitting confined to train."""
    if not len(train):
        return np.clip(np.asarray(test["base5"], float), 1e-12, 1 - 1e-12)
    cuts = np.quantile(np.nan_to_num(np.asarray(train["local35"], float)),
                       [1 / 3, 2 / 3])
    x, h4, h5, gap = _features(train, cuts)
    tx, th4, th5, tgap = _features(test, cuts)
    hit = np.asarray(y[:, 0], bool)

    # First fit a shared log-rate correction and three shrunk deviations.
    # The same multiplier applies to both thresholds under a fixed b.
    coef = _fit(x, hit, h4, [0.10, 0.14, 0.14, 0.14], rate=True)

    def transfer(design, lower, upper):
        multiplier = np.exp(np.clip(design @ coef, -0.25, 0.25))
        p4 = -np.expm1(-lower * multiplier)
        p5 = -np.expm1(-upper * multiplier)
        return p4, p5 / p4

    _, ratio = transfer(x, h4, h5)
    tp4, tratio = transfer(tx, th4, th5)

    # The second factor of the nested likelihood uses only M4 hit weeks.
    # Estimate the remaining tail error with strong pooling across strata.
    # Center within activity strata so the slope uses within-stratum variation.
    strata = x[:, 1:]
    centers = (strata.T @ gap) / np.maximum(strata.sum(axis=0), 1)
    z = np.column_stack((x, gap - strata @ centers))
    tz = np.column_stack((tx, tgap - tx[:, 1:] @ centers))
    tail = _fit(z[hit], y[hit, 1], ratio[hit],
                [0.11, 0.14, 0.14, 0.14, 0.20], rate=False)
    shift = np.clip(tz @ tail, -0.30, 0.30)
    conditional = tratio / (tratio + (1 - tratio) * np.exp(-shift))
    return np.clip(tp4 * conditional, 1e-12, 1 - 1e-12)
