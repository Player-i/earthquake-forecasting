"""One Fisher step on matched pair rankings around the calibrated prior."""

import numpy as np
from scipy.linalg import solve
from scipy.special import expit, logit


def _signals(frame):
    def col(name):
        return np.asarray(frame[name], dtype=float)

    n = np.maximum(1.0, col("n3"))
    several = n > 1
    step = col("lastStep")
    avg_step = np.log1p(col("meanStep") / 5)
    gap = (col("lastGap") + 0.01) / (col("last") / n + 0.01)
    energy = col("energy") + 10 ** (0.8 * (col("mag") - 4))
    ongoing = np.log1p(col("recent") * 5) - np.log1p(n)
    stress = np.log1p(8 * col("stress")) - np.log1p(2 * energy)
    return np.column_stack([
        stress,
        np.log1p(12 * col("historyStress")),
        np.log1p(30 / (1 + col("oldMaxAge"))),
        2 * (col("rankMag") - 0.5) * col("near730") / (col("near730") + 4),
        avg_step,
        np.log1p(step / 5) - avg_step,
        several * col("outward") / (step + 3),
        several * (col("axisRatio") - 0.3),
        np.log1p(col("relDepth") / 6),
        np.log(gap),
        np.log1p(col("waitingCV")),
        several * np.log1p(0.1 / (0.001 + col("minGap") * n**2)),
        ongoing,
        (col("ups") - col("downs")) / n,
        (col("upMean") - 0.5) * (col("ups") > 0),
        np.log1p(n),
        col("maxmag") - col("mag"),
    ])


def _ranking_step(x, p, y, group):
    """Score and expected information for within-group logistic comparisons.

    Weight pair (i,j) by its prior probability of discordant labels divided
    by total group variance. For a positive i and negative j the weighted
    score is then (1-p_i)*p_j*(x_i-x_j)/sum(v). Expected information uses
    v_i*v_j instead, so both sums factor without sampling control rows.
    """
    v = p * (1 - p)
    a, b = y * (1 - p), (1 - y) * p
    total = np.bincount(group, weights=v)
    pos = np.bincount(group, weights=a)
    neg = np.bincount(group, weights=b)
    rank = (a * neg[group] - b * pos[group]) / total[group]
    centers = np.column_stack([
        np.bincount(group, weights=v * col) / total for col in x.T
    ])
    # Mix in ordinary Bernoulli loss to retain information across risk bands.
    score = np.einsum("i,ij->j", 0.8 * rank + 0.2 * (y - p), x)
    info = np.einsum("ij,ik->jk", x * v[:, None], x - 0.8 * centers[group])
    return score, info


def _odds(frame, name):
    return logit(np.clip(np.asarray(frame[name], dtype=float), 1e-8, 1 - 1e-8))


def predict(train, y, test):
    x, xt = _signals(train), _signals(test)
    max_obs = np.maximum(np.asarray(train.mag), np.asarray(train.maxmag))
    max_test = np.maximum(np.asarray(test.mag), np.asarray(test.maxmag))
    net = np.asarray(train["net"])
    y = np.asarray(y)
    dim = x.shape[1] + 2
    score, info = np.zeros(dim), 300.0 * np.eye(dim)
    out = np.empty((len(test), 3))
    batches = []

    for k in (4, 5, 6):
        cutoff = k - 0.05
        eta, et = _odds(train, f"r{k}"), _odds(test, f"r{k}")
        out[:, k - 4] = et
        raw = np.column_stack([x, eta, _odds(train, f"q{k}") - eta])
        raw_test = np.column_stack([xt, et, _odds(test, f"q{k}") - et])
        for first, weight in ((True, 1.0), (False, 0.3)):
            rows = (max_obs < cutoff) == first
            if not rows.any():
                continue
            target = (max_test < cutoff) == first
            p = expit(eta[rows])
            label = (y[rows] >= cutoff).astype(float)
            v = p * (1 - p)
            mu = np.average(raw[rows], axis=0, weights=v)
            scale = np.maximum(0.25, np.sqrt(np.average(
                (raw[rows] - mu)**2, axis=0, weights=v)))
            z = np.clip((raw[rows] - mu) / scale, -3, 3)
            zt = np.clip((raw_test[target] - mu) / scale, -3, 3)
            # Match on network and similar prior odds only during fitting.
            bands = np.floor(eta[rows] / 2)
            _, group = np.unique(np.column_stack([net[rows], bands]),
                                 axis=0, return_inverse=True)
            g, h = _ranking_step(z, p, label, group.ravel())
            score += weight * g
            info += weight * h
            batches.append((k - 4, target, zt, eta[rows], z, label))

    beta = solve(info, score, assume_a="pos")
    for j, target, zt, eta, z, label in batches:
        fitted = expit(eta + np.clip(np.einsum("ij,j->i", z, beta), -0.5, 0.5))
        # One pooled, strongly shrunk intercept per threshold and crossing state.
        bias = (label - fitted).sum() / (200 + (fitted * (1 - fitted)).sum())
        out[target, j] += np.clip(np.einsum("ij,j->i", zt, beta), -0.5, 0.5)
        out[target, j] += np.clip(bias, -0.15, 0.15)
    return np.minimum.accumulate(expit(out), axis=1)
