"""Depth-two log-odds updates gated by changes in observed activity."""

import numpy as np
from scipy.special import expit, logit


def _features(frame):
    def col(name):
        return frame[name].to_numpy(dtype=float)

    # The first six variables are eligible to split the root of each tree.
    ring = np.log1p(col("shellLate")) - np.log1p(
        0.25 * col("shellEarly") + col("shellPrior") / 730
    )
    return [
        col("growthErr"), col("decayErr"), col("lastClockGap"),
        col("splitEnergy"), col("scanUp") - col("scanDown"), ring,
        col("jumpLate"), col("shiftLow"), col("relTail"), col("branch"),
        col("coreQuiet"), col("coreBurst"), col("coreLast"),
        col("locCapture") - col("areaCapture"), col("locDrift"),
        col("areaNewB") - col("areaOldB"), col("localSlope"),
        col("n3"), col("r4"), np.maximum(col("mag"), col("maxmag")),
    ]


def predict(train, y, test):
    names = ["r4", "r5", "r6"]
    prior = logit(np.clip(test[names].to_numpy(dtype=float), 1e-10, 1 - 1e-10))
    if len(train) < 200 or not len(test):
        return np.minimum.accumulate(expit(prior), axis=1)

    baseline = logit(np.clip(train[names].to_numpy(dtype=float), 1e-10, 1 - 1e-10))
    cut = np.array([3.95, 4.95, 5.95])
    observed = np.asarray(y)[:, None] >= cut
    largest = np.maximum(train["mag"].to_numpy(), train["maxmag"].to_numpy())
    weights = np.where(largest[:, None] < cut, 1.0, 0.35)
    _, groups = np.unique(train["net"].to_numpy(), return_inverse=True)

    # Coarse cuts from training cases only. Equal values always share a bin.
    levels = [0.05, 0.12, 0.22, 0.35, 0.5, 0.65, 0.78, 0.88, 0.95]
    bins = []
    for x, xt in zip(_features(train), _features(test)):
        edges = np.unique(np.quantile(x, levels))
        bins.append(np.searchsorted(edges, np.concatenate((x, xt))))
    rng = np.random.default_rng(707)
    delta = np.zeros(len(train) + len(test))

    for _ in range(20):
        p = expit(baseline + delta[:len(train), None])
        grad = weights * (observed - p)
        info = weights * p * (1 - p)
        # Remove most of the network-wide residual before learning shared
        # slopes. No network identity or network offset enters prediction.
        for j in range(3):
            offset = np.bincount(groups, grad[:, j]) / (
                5.0 + np.bincount(groups, info[:, j])
            )
            grad[:, j] -= info[:, j] * offset[groups]
        g, h = grad.sum(axis=1), info.sum(axis=1)

        def grow(rows, depth):
            fit = rows[rows < len(train)]
            total_g, total_h = g[fit].sum(), h[fit].sum()
            ridge = 24.0
            split = None
            if depth < 2 and total_h >= 16:
                best = total_g**2 / (total_h + ridge) + 1.0
                candidates = rng.choice(6 if depth == 0 else len(bins),
                                        3 if depth == 0 else 7, replace=False)
                for feature in candidates:
                    b = bins[feature][fit]
                    left_g = np.bincount(b, g[fit]).cumsum()
                    left_h = np.bincount(b, h[fit]).cumsum()
                    right_h = total_h - left_h
                    gain = (left_g**2 / (left_h + ridge)
                            + (total_g - left_g)**2 / (right_h + ridge))
                    gain[(left_h < 8) | (right_h < 8)] = -np.inf
                    k = np.argmax(gain)
                    if gain[k] > best:
                        best = gain[k]
                        split = feature, k
            if split is None:
                delta[rows] += 0.07 * np.clip(total_g / (total_h + ridge), -0.4, 0.4)
            else:
                feature, k = split
                left = bins[feature][rows] <= k
                grow(rows[left], depth + 1)
                grow(rows[~left], depth + 1)

        grow(np.arange(len(delta)), 0)

    # A common shift pools the rare outcomes and preserves prior ordering.
    update = np.clip(delta[len(train):], -0.35, 0.35)
    return np.minimum.accumulate(expit(prior + update[:, None]), axis=1)
