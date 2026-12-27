"""Ordered logistic model for weekly maxima with separate reporting and tail slopes."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def _features(df):
    net = df['net'].to_numpy(int)
    N = np.eye(10)[net]
    def read(*names):
        return (df[k].to_numpy(float) for k in names)

    m, depth, radius, p = read('mag', 'depth', 'radius', 'p4')
    count, n35, n4, n45, n5 = read('n3', 'n35', 'n4', 'n45', 'n5')
    recent, last6, last, first, peak, d1, d14 = read(
        'recent', 'last6', 'last', 'first', 'peakday', 'd1', 'd1_4')
    mx, avg, mn, sd, energy = read('maxmag', 'avgmag', 'minmag', 'sdmag', 'energy')
    r, outer, pr, dr, drift, conc = read('radial', 'outer', 'peakr', 'dr', 'drift', 'conc')

    log = np.log1p
    p = np.clip(p, .0001, .9999)
    prior = np.log(p / (1 - p)) + 2
    seed, deep = m - 5.5, log(depth / 20) - .9
    a, b, c = np.log(count), log(n35), log(n4)
    fresh, day2 = log(4 * recent), log(count - d1)
    size, mean, floor = mx - 3.5, avg - 3.4, mn - 3.15
    rich = b - log(.32 * count)
    late = log(12 * (2 - last)) - 1.5
    excess = size - .43 * a
    one = np.ones(len(df))
    offset = -2.4 + .4 * prior + .38 * a + .2 * fresh
    X = np.column_stack([
        1.4 * one, .65 * N, .45 * prior, .55 * seed, .3 * deep, .3 * log(radius / 40),
        .5 * a, .4 * b, .45 * c, .22 * log(n45), .18 * log(n5), .22 * log(energy),
        .4 * fresh, .3 * log(last6), .4 * day2, .3 * log(n4 - d14),
        .23 * late, .18 * log(12 * first), .22 * peak, .35 * conc,
        .35 * size, .45 * mean, .35 * floor, .4 * sd, .16 * drift, .25 * dr,
        .5 * (r - .5), .35 * (outer - .5), .4 * (pr - .5),
        .3 * np.maximum(size - 1, 0), .25 * np.maximum(seed - .5, 0),
        .28 * np.maximum(a - 1.5, 0), .23 * (day2 > 0), .2 * (c > 0),
        *[.17 * N * v[:, None] for v in (seed, a, b, c, fresh, deep, excess)],
    ])
    # The two lowest intervals can respond strongly to missing small events.
    low = np.column_stack([.35 * one, .3 * N, .16 * seed, .12 * deep, .16 * a,
                           .18 * rich, .16 * c, .25 * mean, .25 * floor, .12 * excess,
                           .12 * day2, .1 * late, .12 * (r - .5)])
    high = np.column_stack([.14 * one, .11 * N, .065 * seed, .045 * deep, .055 * a,
                            .05 * rich, .065 * (c - log(.1 * count)), .08 * mean,
                            .06 * excess, .04 * day2, .04 * (r - .5)])
    return net, offset, [X, low, high]


def predict(train, y, test):
    net, base, features = _features(train)
    # Index of first cut not reached. The end bins are censored.
    k = np.searchsorted(np.arange(3., 6.51, .5) - .05, y, side='right')
    row = np.arange(len(k))
    j = np.arange(7)
    lo, hi = np.maximum(k - 1, 0), np.minimum(k, 7)
    mid = np.minimum(lo, 6)
    inside = (k > 0) & (k < 8)
    dl = (j < 2).astype(float) - (j < lo[:, None])
    du = (j < 2).astype(float) - (j < hi[:, None])
    # Each coefficient is expressed in prior standard deviations.
    sigma = np.array([.18, .16, .08, .07, .05, .04, .03])
    scale = np.concatenate([1 / np.sqrt(1 + w * np.einsum('ij,ij->j', F, F))
                            for F, w in zip(features, (.13, .22, .12))])
    cuts = np.cumsum([F.shape[1] for F in features])
    scale = np.r_[scale, np.tile(1 / np.sqrt(1 + len(k) * .04 * sigma**2), 11)]

    def model(weights, networks, offset, mats):
        coefs = np.split(weights, cuts)
        rate, low, high = [np.einsum('ij,j->i', F, b) for F, b in zip(mats, coefs)]
        shifts = coefs[-1].reshape(11, 7)
        z = sigma * (shifts[0] + shifts[1 + networks])
        z[:, :2] += low[:, None] - .1
        z[:, 2:] += high[:, None]
        gaps = (.5 * np.log(10)) * np.exp(np.clip(z, -4, 2))
        return offset + rate, gaps, (z > -4) & (z < 2)

    def loss(t):
        w = t * scale
        rate, gaps, active = model(w, net, base, features)
        lower = rate + np.einsum('ij,ij->i', dl, gaps)
        upper = rate + np.einsum('ij,ij->i', du, gaps)
        gap = gaps[row, mid]
        # log(sigmoid(lower) - sigmoid(upper)) in a stable form.
        cost = (np.logaddexp(0, -lower) * (k > 0) + np.logaddexp(0, upper) * (k < 8)
                - np.log(-np.expm1(-gap)) * inside)
        gl, gu = -expit(-lower) * (k > 0), expit(upper) * (k < 8)
        dz = gl[:, None] * dl + gu[:, None] * du
        dz[row, mid] -= inside / np.expm1(gap)
        dz *= gaps * active
        grad = [np.einsum('ij,i->j', F, g) for F, g in zip(
            features, (gl + gu, dz[:, :2].sum(1), dz[:, 2:].sum(1)))]
        by_net = np.array([np.bincount(net, d, minlength=10) for d in dz.T]).T
        grad.append((np.vstack([by_net.sum(0), by_net]) * sigma).ravel())
        return cost.sum() + .5 * (w @ w), (w + np.concatenate(grad)) * scale

    fit = minimize(loss, np.zeros_like(scale), method='L-BFGS-B', jac=True,
                   options={'maxiter': 80, 'ftol': 1e-9})
    anchor, gaps, _ = model(fit.x * scale, *_features(test))
    logits = np.column_stack([anchor, anchor - gaps[:, 2:4].sum(1),
                              anchor - gaps[:, 2:6].sum(1)])
    return expit(np.clip(logits, -25, 25))
