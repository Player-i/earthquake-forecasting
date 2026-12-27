"""Transfer small calibration offsets between similar reporting environments."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit, logit


_CUT = np.array([3.95, 4.95, 5.95])


def _features(frame):
    def col(name):
        return np.asarray(frame[name], dtype=float)

    def regional(suffix):
        return 0.65 * col("loc" + suffix) + 0.35 * col("area" + suffix)

    prior = np.clip(frame[["r4", "r5", "r6"]].to_numpy(dtype=float), 1e-10, 1 - 1e-10)
    peak = np.maximum(col("mag"), col("maxmag"))
    first = peak[:, None] < _CUT

    # One unit on each axis is a Gaussian kernel bandwidth.
    catalog = np.column_stack((
        (0.65 - regional("Capture")) / 0.16 + (regional("Floor") - 3) / 0.5,
        (regional("TailB") - 1) / 0.24,
        (regional("Round") - 0.5) / 0.35,
        (peak - 4.4) / 0.85,
    ))
    activity = np.column_stack((
        (0.6 * col("coreQuiet") + 0.4 * col("locQuiet") - 0.6) / 0.28,
        (0.6 * col("coreBurst") + 0.4 * col("locBurst") - 1.5) / 0.9,
        regional("Drift") / 0.11,
        (0.7 * col("decayErr") + 0.3 * col("growthErr")) / 1.6,
    ))
    return prior, first, (catalog, activity)


def _offset(x, query, score, info):
    # Compress training data to at most 5**4 occupied cells. Use the
    # information-weighted centroid so dense cells retain their location.
    x = np.clip(x, -3.5, 3.5)
    digits = np.clip(np.rint(x), -2, 2).astype(int) + 2
    cells = (digits * np.array([1, 5, 25, 125])).sum(axis=1)
    _, index = np.unique(cells, return_inverse=True)

    def total(values):
        return np.column_stack([np.bincount(index, weights=v) for v in values.T])

    mass = info.sum(axis=1, keepdims=True)
    centers = total(x * mass) / total(mass)
    stats = total(np.column_stack((score, info)))
    kernel = cdist(np.clip(query, -3.5, 3.5), centers, "sqeuclidean")
    kernel *= -0.5
    np.exp(kernel, out=kernel)
    s, h = np.split(np.einsum("ij,jk->ik", kernel, stats, optimize=False), 2, axis=1)

    # One penalized Newton step. Each log-odds offset has a shared part
    # and a threshold-specific part. Rare levels borrow the shared estimate.
    precision = np.array([40., 55., 95.])
    share = precision / (precision + h)
    common = (share * s).sum(axis=1, keepdims=True) / (
        35. + (share * h).sum(axis=1, keepdims=True)
    )
    return (s + precision * common) / (h + precision)


def predict(train, y, test):
    p, first, views = _features(train)
    q, target_first, queries = _features(test)
    if not len(train) or not len(test):
        return np.minimum.accumulate(q, axis=1)

    hits = np.asarray(y)[:, None] >= _CUT
    weight = np.where(first, 1., 0.2)
    score = weight * (hits - p)
    info = weight * p * (1 - p)
    delta = sum(_offset(x, z, score, info) for x, z in zip(views, queries)) / len(views)
    # Bound extrapolation even for a cluster of unexpected successes.
    update = np.where(target_first, 0.6, 0.25) * 0.4 * np.tanh(delta / 0.4)
    return np.minimum.accumulate(expit(logit(q) + update), axis=1)
