"""Partially pooled complementary log-log recalibration of Omori probabilities.

The three marginal binary likelihoods share a Gaussian prior on the log
hazard corrections. Each slope has a common part, a smaller linear change
per magnitude, and a small independent deviation at each threshold. This
lets abundant lower-threshold observations inform rare or missing classes.
"""
import numpy as np
from scipy.linalg import solve


def _design(frame, history):
    def col(key):
        return np.asarray(frame[key], dtype=float)

    p = np.column_stack([col(k) for k in ('p4', 'p5', 'p6')])
    offset = np.log(-np.log1p(-np.clip(np.nan_to_num(p), 1e-12, 1 - 1e-10)))
    n, m, big = col('n3'), col('n4'), col('n5')
    mag, depth = col('mag'), col('depth')
    age = np.maximum(col('age'), .01)
    lag = np.maximum(col('start') - age, 0)
    # Fixed scales encode prior standard deviations in log hazard units.
    # Zero-count indicators separate first crossings from repeat events.
    terms = [
        np.ones_like(n),
        .28 * (offset[:, 0] + 2),
        .45 * (mag - 5.5),
        .34 * np.log((depth.clip(min=0) + 8) / 25),
        .38 * np.tanh((depth - 45) / 25),
        .42 * np.log(np.maximum(col('radius'), 1) / 50),
        .38 * np.log(age / 2),
        .45 * np.log1p(lag / age),
        .48 * np.log1p(n - m),
        .54 * np.log1p(m),
        .42 * (m == 0),
        .30 * (big == 0),
        .35 * np.log1p(big + 7 * col('n6') + 50 * col('n7')),
        .25 * np.log1p(n) * (m == 0),
    ]
    if history:
        # Contrast late activity with total productivity. Pseudocounts
        # dampen the ratios for singleton sequences.
        terms.extend([
            .44 * np.log((1 + n - col('d1')) / (1 + .15 * n)),
            .33 * np.log((1 + m - col('d1_4')) / (1 + .15 * m)),
            .26 * np.log((1 + col('last6')) / (1 + .03 * n)),
            .28 * np.log((1 + col('recent')) / (1 + .03 * n)),
            .55 * col('last') / age,
            .34 * (col('maxmag') - mag),
            .48 * (col('avgmag') - 3.5),
            .27 * np.log((1 + col('energy')) / (1 + .5 * n)),
            .80 * (col('radial') - .5),
            .38 * (col('outer') - .5),
        ])
    x = np.nan_to_num(np.column_stack(terms)).clip(-3., 3.)
    return x, offset


def _fit(x, offset, y):
    d = x.shape[1]
    # Marginalize the common and trend effects analytically. In threshold-
    # major order the prior couples only corresponding coefficients.
    level = np.arange(3.)
    trend = np.outer(level, level)
    precision = np.zeros((3 * d, 3 * d))
    for j in range(d):
        slope, noise = (.40, .18) if j == 0 else (.22, .16)
        if j == 1:
            slope, noise = .33, .19
        cov = 1. + slope ** 2 * trend + noise ** 2 * np.eye(3)
        precision[j::d, j::d] = np.linalg.inv(cov)

    def evaluate(b):
        z = offset + np.einsum('ij,kj->ik', x, b.reshape(3, d))
        hazard = np.exp(np.clip(z, -40, 25))
        prob = -np.expm1(-hazard)
        loss = np.where(y, -np.log(prob), hazard).sum()
        loss += .5 * np.einsum('i,ij,j->', b, precision, b)
        return loss, hazard, prob

    # Exact damped Newton updates for the penalized composite likelihood.
    b = np.zeros(3 * d)
    loss, h, p = evaluate(b)
    for _ in range(15):
        ratio = h * np.exp(-h) / p
        grad = np.where(y, -ratio, h)
        curv = np.where(y, ratio * (h + ratio - 1), h)
        g = np.einsum('ij,ik->kj', x, grad).ravel()
        g += np.einsum('ij,j->i', precision, b)
        H = precision.copy()
        for k in range(3):
            s = slice(k * d, (k + 1) * d)
            H[s, s] += np.einsum('ij,ik->jk', x, x * curv[:, k, None])
        step = solve(H, g, assume_a='pos', check_finite=False)
        gain = g @ step
        if gain < 1e-7:
            break
        scale = 1.
        while scale >= 1 / 1024:
            trial = b - scale * step
            result = evaluate(trial)
            if result[0] <= loss - .01 * scale * gain:
                b = trial
                loss, h, p = result
                break
            scale *= .5
        else:
            break
    return b.reshape(3, d)


def predict(train, y, test):
    history = 'recent' in train
    x, offset = _design(train, history)
    xt, base = _design(test, history)
    if len(x):
        center = x.mean(axis=0)
        center[0] = 0.
        beta = _fit(x - center, offset, np.asarray(y, dtype=bool))
        base += np.einsum('ij,kj->ik', xt - center, beta)
    p = -np.expm1(-np.exp(np.clip(base, -40, 25)))
    return np.minimum.accumulate(p.clip(1e-10, 1 - 1e-10), axis=1)
