"""Local calibration of the three successive magnitude choices."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit, logit


def _describe(frame):
    def col(name):
        return frame[name].to_numpy(dtype=float)

    q = np.minimum.accumulate(np.column_stack([col(f'q{k}') for k in (4, 5, 6)]), axis=1)
    q = np.clip(q, 1e-9, 1 - 1e-9)
    choices = q.copy()
    choices[:, 1:] /= q[:, :-1]
    net = col('net').astype(int)

    # Compare the recent history to a broader spatial and temporal reference.
    # Smooth the M4 fraction toward the network's observed size distribution.
    local = col('local3')
    wide = col('wide3')
    net_fraction = (col('netall4') + 15) / (col('netall3') + 150)
    wide_fraction = (col('wide4') + 75 * net_fraction) / (wide + 75)
    fraction = (col('local4') + 35 * wide_fraction) / (local + 35)
    acceleration = np.log((col('local30d') + 2) / (local * 30 / 730 + 2))

    mag = col('mag')
    peak = np.maximum(mag, col('maxmag'))
    count = col('n3')
    late = np.log((count - col('d1') + 1) / (0.25 * count + 1))
    strength = logit(q[:, 0])
    etas = logit(np.clip(col('et4'), 1e-6, 1 - 1e-6))
    # Distances use fixed scales so the geometry never depends on the test batch.
    background = np.column_stack((
        3 * net, np.log1p(local) / 1.6, np.log(fraction) / .44,
        acceleration / .93, strength / 2.2,
    ))
    sequence = np.column_stack((
        (peak >= 3.95) * 1.6 + (peak >= 4.95), (mag - 4) / .8,
        (col('maxmag') - mag) / .63, np.log1p(count) / 1.25,
        late / .83, col('last') / 1.1,
    ))
    disagreement = np.column_stack((
        2.2 * net, strength / 1.55, np.clip(etas - strength, -4, 4) / 1.15,
        np.log1p(np.maximum(0, col('depth')) / 12),
        (peak - 4) / 1.1,
    ))
    return net, choices, (background, sequence, disagreement)


def _analogues(train_x, test_x, statistics):
    # Use exact point coordinates with an approximate tree search. A distant
    # neighbourhood gets little influence even if it contains many cases.
    tree = cKDTree(train_x, leafsize=32)
    k = min(144, len(train_x))
    out = np.empty((len(test_x), 4))
    for start in range(0, len(test_x), 1024):
        section = slice(start, start + 1024)
        distance, index = tree.query(test_x[section], k=k, eps=.25, workers=1)
        distance = distance.reshape(-1, k)
        index = index.reshape(-1, k)
        weight = np.exp(-.5 * distance ** 2)
        out[section] = np.einsum('ij,ijk->ik', weight, statistics[index])
    return out


def _offset(stats, center, precision):
    score, info = stats[..., :2], stats[..., 2:]
    # One penalized logistic scoring step, with a smooth bound on its size.
    increment = (score - info * center) / (info + precision)
    return center + .48 * np.tanh(increment / .48)


def predict(train, y, test):
    net, base, views = _describe(test)
    if not len(train) or not len(test):
        return np.cumprod(base, axis=1)
    region, prob, reference = _describe(train)
    hit = np.asarray(y)[:, None] >= np.array([3.95, 4.95, 5.95])
    eligible = np.column_stack((np.ones(len(y)), hit[:, :-1]))
    score = hit - eligible * prob
    info = eligible * prob * (1 - prob)

    # A separate intercept for reaching M4 and a common log-odds shift for
    # advancing a further magnitude unit, conditional on the lower crossing.
    stats = np.column_stack((score[:, 0], score[:, 1:].sum(axis=1),
                             info[:, 0], info[:, 1:].sum(axis=1)))
    pooled = _offset(stats.sum(axis=0), 0., np.array([180., 95.]))
    regional = np.zeros((8, 4))
    np.add.at(regional, region, stats)
    regional = _offset(regional, pooled, np.array([85., 45.]))[net]

    adjustment = np.zeros((len(test), 2))
    for i, (source, target) in enumerate(zip(reference, views)):
        nearby = _analogues(source, target, stats)
        # The sequence view transfers matching event histories across networks.
        prior = pooled if i == 1 else regional
        adjustment += _offset(nearby, prior, np.array([24., 15.])) / 3

    logits = logit(np.clip(base, 1e-10, 1 - 1e-10))
    calibrated = expit(logits + adjustment[:, [0, 1, 1]])
    return np.cumprod(calibrated, axis=1)
