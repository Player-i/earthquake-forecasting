"""Shallow randomized partitions with nested, partially pooled event rates.

Each leaf estimates P(4+), P(5+ | 4+) and P(6+ | 5+). The Omori
probabilities provide offsets, so a large seed need not have a training
analogue in its leaf. Pool rare tail corrections toward the entire arm.
"""

import numpy as np
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesRegressor


def _prior(frame):
    p = np.clip(np.nan_to_num(frame[["p4", "p5", "p6"]].to_numpy(float)),
                1e-10, 1 - 1e-8)
    return logit(np.clip(p / np.column_stack((np.ones(len(p)), p[:, :2])),
                         1e-6, 1 - 1e-6))


def _features(frame, full):
    def col(name):
        return frame[name].to_numpy(dtype=float)

    def count(x):
        return np.log1p(np.maximum(x, 0))

    mag, age = col("mag"), col("age")
    n3, n4 = col("n3"), col("n4")
    x = [mag, count(col("depth")), count(col("radius")), age, col("start"),
         count(n3), count(n4), count(col("n5")), count(col("n6")),
         count(col("n7")), col("p4"), _prior(frame)[:, 0],
         (n4 + 0.5) / (n3 + 5), count(n3) - 1.8 * (mag - 4)]
    if full:
        late = np.maximum(n3 - col("d1"), 0)
        x.extend([count(col("recent")), count(col("last6")), age - col("last"),
                  count(late), count(n4 - col("d1_4")), (late + 1) / (n3 + 3),
                  col("maxmag"), col("maxmag") - mag, col("avgmag"),
                  count(col("energy")), col("radial"), col("outer")])
    return np.nan_to_num(np.column_stack(x), posinf=1e6, neginf=-1e6)


def predict(train, y, test):
    if not len(test):
        return np.empty((0, 3))
    base, target = _prior(train), _prior(test)
    y = np.asarray(y, dtype=float)
    # Only sequences crossing the preceding threshold inform each tail.
    risk = np.column_stack((np.ones(len(y)), y[:, :2]))
    observed = y.sum(axis=0)
    # Fit a regularized log-odds intercept to each prior on this arm.
    shift = np.zeros(3)
    for _ in range(6):
        q = expit(base + shift)
        grad = observed - (risk * q).sum(axis=0) - 3 * shift
        curvature = (risk * q * (1 - q)).sum(axis=0) + 3
        shift += np.clip(grad / curvature, -1, 1)
    base, target = expit(base + shift), target + shift
    if len(y) < 64:
        rates = expit(target)
    else:
        full = "recent" in train
        x, z = _features(train, full), _features(test, full)
        forest = ExtraTreesRegressor(
            n_estimators=80, max_depth=7, min_samples_leaf=max(32, len(y) // 180),
            max_features=0.55, n_jobs=1, random_state=1010,
        ).fit(x, y)
        stats = np.column_stack((risk, y, risk * base))
        strength = np.array([22., 36., 55.])
        rates = np.zeros_like(target)
        for tree in forest.estimators_:
            leaves = tree.apply(x)
            size = tree.tree_.node_count
            totals = np.column_stack([np.bincount(leaves, weights=v, minlength=size)
                                      for v in stats.T])
            n, hits, expected = np.split(totals, 3, axis=1)
            mean = np.divide(expected, n, out=np.full_like(n, 0.5), where=n > 0)
            posterior = (hits + strength * mean) / (n + strength)
            # Retain within-leaf variation, with some attenuation when the
            # leaf has ample data. Unobserved tails inherit the arm prior.
            weight = 0.35 * n / (n + strength)
            idx = tree.apply(z)
            local = logit(np.clip(posterior, 1e-9, 1 - 1e-9))[idx]
            offset = logit(np.clip(mean, 1e-9, 1 - 1e-9))[idx]
            rates += expit(local + (1 - weight[idx]) * (target - offset))
        rates /= len(forest.estimators_)
    return np.clip(np.cumprod(rates, axis=1), 1e-10, 1 - 1e-8)
