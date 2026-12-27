"""Regularized shared log-odds stumps fitted to within-network contrasts."""

import numpy as np
from scipy.special import expit, logit


def _signals(x):
    n = x.n3
    peak = np.maximum(x.mag, x.maxmag)
    return np.array([
        np.log1p(x.stress),
        x.stress / (.2 + x.energy + 10 ** (.7 * (x.mag - 4))),
        x.historyStress / (1 + x.near30),
        x.nearMax - peak - np.log10(1 + x.oldMaxAge),
        x.rankMag,
        x.lastStep,
        (x.lastStep + 1) / (x.meanStep + 1),
        (x.meanStep + 1) / (x.afSpan + 1),
        x.outward / (x.lastStep + 1),
        x.relDepth / (5 + x.afSpan),
        x.axisRatio,
        x.waitingCV,
        (2.02 - x.last) / (.02 + x.lastGap),
        n * x.lastGap / (.05 + x.last),
        x.minGap * n ** 2 / (.05 + x.last),
        x.ups * x.upMean / (2 + n),
        x.maxmag - x.mag,
        x.r4,
    ], dtype=float)


def _offset(x):
    p = np.clip(x[['r4', 'r5', 'r6']].to_numpy(float), 1e-9, 1 - 1e-9)
    return logit(np.minimum.accumulate(p, axis=1))


def predict(train, y, test):
    base, out = _offset(train), _offset(test)
    if not len(train) or not len(test):
        return expit(out)
    t = np.array([3.95, 4.95, 5.95])
    obs = np.asarray(y)[:, None] >= t
    first = np.maximum(train.mag, train.maxmag).to_numpy()[:, None] < t
    weight = np.where(first, 1., .35)
    signals, future = _signals(train), _signals(test)
    cuts = np.quantile(signals, np.arange(1, 12) / 12, axis=1).T
    _, group = np.unique(train.net, return_inverse=True)
    ng = group.max() + 1
    nb = cuts.shape[1] + 1
    ids = [group * nb + np.searchsorted(c, v) for c, v in zip(cuts, signals)]

    def left(values):
        bins = np.array([np.bincount(i, values, minlength=ng * nb) for i in ids])
        return bins.reshape(len(ids), ng, nb).cumsum(axis=2)[:, :, :-1]

    for _ in range(18):
        p = expit(base)
        g = (weight * (obs - p)).sum(axis=1)
        h = (weight * p * (1 - p)).sum(axis=1)
        total = np.bincount(group, h)
        # Remove network intercepts from both the score and the information.
        share = left(h)
        frac = share / (total[:, None] + 1e-12)
        score = left(g) - frac * np.bincount(group, g)[:, None]
        info = (share * (1 - frac)).sum(axis=1)
        # Discount splits whose evidence is concentrated in a single network.
        gain = score.sum(axis=1) ** 2 / (info + 32 + (score ** 2).sum(axis=1))
        f, k = np.unravel_index(gain.argmax(), gain.shape)
        step = .12 * np.clip(score[f, :, k].sum() / (info[f, k] + 32), -.4, .4)
        center = share[f, :, k].sum() / total.sum()
        base += step * ((signals[f] <= cuts[f, k]) - center)[:, None]
        out += step * ((future[f] <= cuts[f, k]) - center)[:, None]
    return expit(out)
