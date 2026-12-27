"""Boost the prior M4+ log odds, then pool the two conditional tail fits.

Depth-two Newton trees use train-only histograms. The tail model predicts
M5+ given M4+ and M6+ given M5+ with a shared ridge correction, allowing
a separate intercept adjustment at M6+. Multiplication enforces nesting.
"""

import numpy as np
from scipy.special import expit, logit


def _features(frame, full):
    def col(name):
        return frame[name].to_numpy(dtype=float)

    m, depth, radius, age, start = map(col, ("mag", "depth", "radius", "age", "start"))
    n, a, b, c, d = map(col, ("n3", "n4", "n5", "n6", "n7"))
    size = np.log1p(n)
    cols = [col("p4"), m, depth, radius, age, start, start - age, n, a, b, c, d,
            n - a, a - b, size - 2 * np.log1p(radius), size - 1.84 * (m - 5),
            np.log1p(a) - np.log1p(0.1 * n)]
    if full:
        recent, last6, last, day1, day14 = map(col, ("recent", "last6", "last", "d1", "d1_4"))
        largest, avg, energy, radial, outer = map(col, ("maxmag", "avgmag", "energy", "radial", "outer"))
        cols += [recent, last6, start - last, day1, n - day1, a - day14,
                 recent / (n + 1), (n - day1) / (n + 2), largest, largest - m,
                 avg, energy, energy / (n + 1), radial, outer]
    return np.nan_to_num(np.column_stack(cols))


def _bins(x, test):
    # Encode all columns into disjoint blocks for one bincount per statistic.
    width = 32
    train_bins, test_bins = [], []
    for j, column in enumerate(x.T):
        cuts = np.unique(column)
        if len(cuts) > width:
            cuts = np.unique(np.quantile(column, np.arange(1, width) / width))
        else:
            cuts = cuts[:-1]
        train_bins.append(j * width + np.searchsorted(cuts, column))
        test_bins.append(j * width + np.searchsorted(cuts, test[:, j]))
    return np.column_stack(train_bins), np.column_stack(test_bins), width


def _boost(train, y, test, p, q):
    full = "recent" in train
    x, z, width = _bins(_features(train, full), _features(test, full))
    dim = x.shape[1]
    offset = logit(np.clip(p, 1e-4, 0.995))
    pred = offset.copy()
    out = np.zeros(len(test))
    penalty = 5.0

    def tree(rows, targets, depth):
        g, h = gradient[rows], curvature[rows]
        G, H = g.sum(), h.sum()
        if depth and len(rows) >= 40 and H >= 3:
            indices = x[rows].ravel()

            def cumulative(values):
                hist = np.bincount(indices, np.repeat(values, dim), minlength=dim * width)
                return hist.reshape(dim, width).cumsum(axis=1)

            left_g, left_h = cumulative(g), cumulative(h)
            gain = (left_g ** 2 / (left_h + penalty)
                    + (G - left_g) ** 2 / (H - left_h + penalty)
                    - G ** 2 / (H + penalty))
            gain[(left_h < 1.5) | (H - left_h < 1.5)] = -np.inf
            split = np.argmax(gain)
            if gain.flat[split] > 1.5:
                j = split // width
                left = x[rows, j] <= split
                new_left = z[targets, j] <= split
                tree(rows[left], targets[new_left], depth - 1)
                tree(rows[~left], targets[~new_left], depth - 1)
                return
        change = 0.11 * np.clip(G / (H + penalty), -1.5, 1.5)
        pred[rows] += change
        out[targets] += change

    for _ in range(40):
        fitted = expit(pred)
        gradient = y - fitted
        curvature = fitted * (1 - fitted)
        tree(np.arange(len(train)), np.arange(len(test)), 2)
    return pred - offset, out, expit(logit(np.clip(q, 1e-4, 0.995)) + out)


def _tail(frame, prior, delta, j):
    lo, hi = prior[:, j - 1], prior[:, j]
    base = logit(np.clip(hi / lo, 1e-4, 0.99))
    # A common shift in marginal log odds would change conditional log
    # odds by log(1 - lo + lo * exp(delta)). Dampen this at saturation.
    shift = np.log1p(lo * np.expm1(delta))
    mag = frame["mag"].to_numpy(dtype=float)
    n4 = frame["n4"].to_numpy(dtype=float)
    n5 = frame["n5"].to_numpy(dtype=float)
    excess = np.log1p(n5) - np.log1p(0.1 * n4)
    design = np.column_stack([np.ones(len(frame)), np.full(len(frame), j - 1),
                              base + np.log(9), mag - 5.5, excess, shift])
    return base + 0.65 * shift, np.clip(np.nan_to_num(design), -4, 4)


def predict(train, y, test):
    """Return seven-day exceedance probabilities for each test seed."""
    def prior(frame):
        return np.clip(frame[["p4", "p5", "p6"]].to_numpy(dtype=float), 1e-8, 1 - 1e-8)

    p, q = prior(train), prior(test)
    if not len(train):
        return np.minimum.accumulate(q, axis=1)
    delta, new_delta, common = _boost(train, y[:, 0], test, p[:, 0], q[:, 0])
    blocks = []
    for j in (1, 2):
        offset, design = _tail(train, p, delta, j)
        active = y[:, j - 1] > 0
        blocks.append(np.column_stack([offset[active], y[active, j], design[active]]))
    data = np.vstack(blocks)
    offset, response, x = data[:, 0], data[:, 1], data[:, 2:]
    penalty = np.array([3., 10., 16., 25., 16., 10.])
    beta = np.zeros(len(penalty))
    for _ in range(8):
        prob = expit(offset + (x * beta).sum(axis=1))
        score = np.einsum("i,ij->j", response - prob, x) - penalty * beta
        info = np.einsum("i,ij,ik->jk", prob * (1 - prob), x, x)
        beta += np.clip(np.linalg.solve(info + np.diag(penalty), score), -1, 1)

    result = [common]
    for j in (1, 2):
        offset, design = _tail(test, q, new_delta, j)
        result.append(result[-1] * expit(offset + (design * beta).sum(axis=1)))
    return np.clip(np.column_stack(result), 1e-9, 1 - 1e-9)
