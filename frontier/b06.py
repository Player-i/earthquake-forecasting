"""Pooled logistic recalibration with recurrent and acute activity factors."""

import numpy as np
from scipy.special import expit, logit


def _design(df):
    def x(key):
        return df[key].to_numpy(dtype=float)

    def history(prefix):
        # Distinct days limit the leverage of old, prolific sequences.
        recurrent = np.log1p(x(prefix + 'Days') / 24)
        month = x(prefix + '30')
        burden = x(prefix + '1') + .4 * x(prefix + '7') + .1 * month
        expected = 6.8 * (x(prefix + '730') - month + .5) / 700
        acute = 2 * np.tanh(.5 * (np.log1p(burden) - np.log1p(expected)))
        depth = (x(prefix + 'Frac') - .5) * x(prefix + '730') / (5 + x(prefix + '730'))
        return recurrent, acute, depth

    r, a, d = history('core')
    rn, an, dn = history('near')
    # Smooth local magnitude fractions toward the larger surrounding catalog.
    rate = .10
    for zone, prior in [('netall', 200), ('wide', 100), ('local', 50)]:
        rate = (x(zone + '4') + prior * rate) / (x(zone + '3') + prior)
    inner = (x('core4yr') + 30 * rate) / (x('core730') + 30)
    mid = (x('local35') + 16) / (x('local3') + 50)
    tail = (x('wide5') + 5) / (x('wide4') + 50)

    # Background has less relative influence during a productive new sequence.
    quiet = 1 / np.sqrt(1 + x('n3') / 6)
    off_depth = np.log1p(np.abs(x('afDepth') - x('depth')) / 20)
    displaced = np.log1p(x('afRad') / (5 + x('afSpan')))
    q = np.clip(df[['q4', 'q5', 'q6']].to_numpy(dtype=float), 1e-9, 1 - 1e-9)
    offset = logit(q)
    # Scales encode prior standard deviations on log odds.
    factors = np.column_stack([
        .25 * np.ones(len(df)), .045 * (offset[:, 0] + 2),
        .20 * r, .12 * (r - rn), .25 * a, .15 * (a - an),
        .24 * quiet * r, .22 * quiet * a, .08 * r * a,
        .22 * d, .15 * (d - dn), .22 * (x('afFrac') - .5),
        .12 * off_depth, .10 * displaced,
        .25 * np.log(rate / .10), .16 * np.log(inner / rate),
        .18 * np.log(mid / .32), .10 * np.log(tail / .10),
        .10 * np.maximum(x('coreMax') - 3, 0),
        .12 * np.eye(10)[x('net').astype(int)],
    ])
    return factors, offset


def predict(train, y, test):
    X, offset = _design(train)
    Y = np.asarray(y)[:, None] >= np.array([3.95, 4.95, 5.95])
    # Shared slopes, with a small independent intercept correction per threshold.
    k = X.shape[1]
    b = np.zeros(k + 3)
    scale = np.array([.10, .15, .18])
    for _ in range(10):
        score = np.einsum('ij,j->i', X, b[:k])
        p = expit(offset + score[:, None] + scale * b[k:])
        w, e = p * (1 - p), Y - p
        grad = np.r_[np.einsum('ij,i->j', X, e.sum(1)), scale * e.sum(0)] - b
        H = np.eye(k + 3)
        H[:k, :k] += np.einsum('ij,ik->jk', X * w.sum(1)[:, None], X)
        H[:k, k:] = np.einsum('ij,ik->jk', X, w) * scale
        H[k:, :k] = H[:k, k:].T
        H[k:, k:] += np.diag(scale**2 * w.sum(0))
        step = np.linalg.solve(H, grad)
        b += step / max(1., np.max(np.abs(step)) / 2)
        if np.max(np.abs(step)) < 1e-5:
            break

    X, offset = _design(test)
    score = np.einsum('ij,j->i', X, b[:k])
    p = expit(offset + score[:, None] + scale * b[k:])
    return np.minimum.accumulate(np.clip(p, 1e-9, 1 - 1e-9), axis=1)
