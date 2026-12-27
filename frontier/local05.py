"""Partially pooled changes in the magnitude distribution and background rate."""

import numpy as np


def _history(frame):
    # Smooth each conditional survival fraction, starting from a b=1 law.
    # A few local extremes should have little effect on the inferred slope.
    parent = 10.0 ** -np.array([0.5, 0.5, 0.5, 0.5, 1.0])
    strength = np.array([140., 85., 60., 45., 70.])
    marks = 0.
    for prefix, weight in [('netall', .20), ('wide', .30), ('local', .50)]:
        counts = frame[[prefix + k for k in ('3', '35', '4', '45', '5', '6')]]
        n = counts.to_numpy(dtype=float)
        parent = (n[:, 1:] + strength * parent) / (n[:, :-1] + strength)
        marks = marks + weight * np.log(parent)

    # Changes below M4 can reflect reporting completeness. Extrapolate
    # higher thresholds with a separate slope, mainly from M4 to M5.
    base = marks[:, 0] + marks[:, 1]
    tail = 2 * (.20 * marks[:, 1] + .40 * marks[:, 2] + .30 * marks[:, 3])
    tail += .10 * marks[:, 4]
    activity = np.log1p(frame.local4 + .08 * frame.wide4 + .04 * frame.local3)
    recent = np.log((2 + frame.local30d + .12 * frame.wide30d) /
                    (2 + (frame.local3 + .12 * frame.wide3) * (30 / 730)))
    return np.column_stack((base, tail, activity, recent))


def _design(frame, history, center):
    delta = history - center[frame.net.to_numpy(dtype=int)]
    limits = np.array([1.1, .7, 2., 1.8])
    base, tail, activity, recent = np.clip(delta, -limits, limits).T
    gap = np.arange(3.)
    features = np.stack(np.broadcast_arrays(
        1., gap, base[:, None], tail[:, None] * gap,
        activity[:, None], recent[:, None]), axis=-1)
    q = frame[['q4', 'q5', 'q6']].to_numpy(dtype=float)
    return features, -np.log1p(-np.clip(q, 1e-12, 1 - 1e-12))


def predict(train, y, test):
    # The blend already models regional differences. Measure changes
    # relative to each network's historical training distribution.
    history = _history(train)
    net = train.net.to_numpy(dtype=int)
    center = np.zeros((10, history.shape[1]))
    np.add.at(center, net, history)
    count = np.bincount(net, minlength=10)
    center /= np.maximum(1, count)[:, None]

    x, hazard = _design(train, history, center)
    cut = np.array([3.95, 4.95, 5.95])
    hit = np.asarray(y)[:, None] >= cut
    seen = np.maximum(train.mag.to_numpy(), train.maxmag.to_numpy())
    weight = np.where(seen[:, None] < cut, 1., .5)

    # Shared complementary log-log regression with the blend as offset.
    # Shrink toward a partial response to changes in mark frequencies.
    prior = np.array([0., 0., .48, .55, .10, .10])
    precision = np.array([120., 85., 16., 16., 85., 85.])
    coef = prior.copy()
    for _ in range(6):
        h = hazard * np.exp(np.clip(np.einsum('ijk,k->ij', x, coef), -3., 3.))
        positive = h / np.expm1(h)
        score = weight * np.where(hit, positive, -h)
        grad = np.einsum('ijk,ij->k', x, score) - precision * (coef - prior)
        info = np.einsum('ijk,ijl,ij->kl', x, x, weight * h * positive)
        step = np.linalg.solve(info + np.diag(precision), grad)
        coef += step
        if np.max(np.abs(step)) < 1e-5:
            break

    x, hazard = _design(test, _history(test), center)
    change = np.clip(np.einsum('ijk,k->ij', x, coef), -1., 1.)
    change[count[test.net.to_numpy(dtype=int)] == 0] = 0.
    p = -np.expm1(-hazard * np.exp(change))
    return np.minimum.accumulate(np.clip(p, 1e-12, 1 - 1e-12), axis=1)
