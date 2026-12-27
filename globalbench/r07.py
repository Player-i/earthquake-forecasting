"""Multiresolution conditional rates with the Omori forecast as prior."""

import numpy as np
from scipy.special import expit, logit


def _refine(z, y, mass, *axes):
    """Fit a local odds adjustment and interpolate it back to each row."""
    n = len(y)
    parent = expit(z[:n])
    knots = []
    cells = 1
    for coordinate, upper in axes:
        x = np.clip(coordinate, 0, upper)
        left = np.minimum(x.astype(np.intp), upper - 1)
        knots.append((cells * left, cells, x - left))
        cells *= upper + 1

    # Linear weights on both deposition and lookup smooth across cell edges.
    def corners(stop):
        for mask in range(1 << len(knots)):
            index = np.zeros(stop, dtype=np.intp)
            weight = np.ones(stop)
            for j, (left, stride, frac) in enumerate(knots):
                index += left[:stop]
                if mask & (1 << j):
                    index += stride
                    weight *= frac[:stop]
                else:
                    weight *= 1 - frac[:stop]
            yield index, weight

    total = np.zeros(cells)
    observed = np.zeros(cells)
    expected = np.zeros(cells)
    for index, weight in corners(n):
        total += np.bincount(index, weight, minlength=cells)
        observed += np.bincount(index, weight * y, minlength=cells)
        expected += np.bincount(index, weight * parent, minlength=cells)

    # Compare observed and parent odds with matching event and non-event
    # pseudocounts. An empty cell gives exactly zero change in log odds.
    change = (np.log((observed + mass) / (expected + mass))
              - np.log((total - observed + mass) / (total - expected + mass)))
    for index, weight in corners(len(z)):
        z += weight * change[index]


def predict(train, y, test):
    y = np.asarray(y, dtype=float).reshape(-1)

    def column(name, default=0.0):
        values = np.concatenate((np.asarray(train[name], dtype=float),
                                 np.asarray(test[name], dtype=float)))
        return np.where(np.isfinite(values), values, default)

    z = logit(np.clip(column("omori", 0.1), 0.001, 0.999))
    count = np.maximum(column("n3"), 1)
    activity = np.log2(count)
    size = column("mag", 4) - 4
    depth = np.log2(1 + np.maximum(column("depth"), 0) / 15)
    # Enrichment in M4+ events relative to a b=1 magnitude distribution.
    richness = np.log2((0.5 + np.maximum(column("n4"), 0)) / (0.5 + 0.1 * count))

    # Broad calibration, then conditional rates over powers of four in count.
    coarse = (activity / 2, 7)
    _refine(z, y, 3, ((z + 8) / 2, 8))
    _refine(z, y, 5, coarse, (size, 5))
    _refine(z, y, 5, coarse, (depth, 6))
    _refine(z, y, 5, coarse, (richness + 4, 8))

    if "n" in train:
        seen = np.maximum(column("n"), 0)
        second = np.maximum(seen - column("d1"), 0)
        recent = np.maximum(column("recent"), 0)
        late = np.log2(1 + second + 3 * recent)
        history = (np.log2(1 + seen) / 2, 8)
        _refine(z, y, 5, coarse, history)
        _refine(z, y, 5, history, (late, 16))
        _refine(z, y, 7, coarse, (4 * column("radial", 0.5), 4))

    # Smaller neighborhoods require more evidence for a further adjustment.
    fine = (activity, 14)
    magnitude = (2 * size, 10)
    _refine(z, y, 10, fine, magnitude, (depth / 2, 3))
    _refine(z, y, 10, fine, magnitude, (richness + 4, 8))
    if "n" in train:
        late3 = np.log2(1 + np.maximum(count - column("d1_3"), 0))
        _refine(z, y, 10, fine, (late / 2, 8), (late3, 14))

    return expit(np.clip(z[len(y):], -16, 16))
