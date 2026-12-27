"""Pooled cumulative logits for the weekly maximum.

Nearby cuts share an additive activity model and a strongly regularized
departure from the prior magnitude slope. Hinges at the seed and observed
peak allow the slope to change as a repeat becomes a first crossing.
"""

import numpy as np
from scipy.linalg import solve
from scipy.special import expit, logit


_LEVELS = np.array([3.5, 3.8, 4., 4.3, 4.7, 5., 5.3, 5.7, 6., 6.3])
_WEIGHT = np.array([.08, .15, .45, .20, .22, .45, .22, .22, .45, .22])


def _design(frame, levels):
    def col(name):
        return np.asarray(frame[name], dtype=float)

    def hinge(z):
        return np.maximum(z, 0.)

    early = 'recent' in frame
    mag, age, lag = map(col, ('mag', 'age', 'lag'))
    n3, n4, n5, n6, n7 = map(col, ('n3', 'n4', 'n5', 'n6', 'n7'))
    a, b, c = np.log(n3), np.log1p(n4), np.log1p(n5)
    one = np.ones_like(a)
    seed = mag - 5.
    depth = np.log1p(hinge(col('depth')) / 15.) - .7
    # Shrink sparse mark ratios towards Gutenberg-Richter thinning.
    mix = np.log((n4 + .6) / (.1 * n3 + .6))
    big = np.log((n5 + .6) / (.1 * n4 + .6))
    if early:
        peak = col('maxmag')
    else:
        # Place the peak within its observed unit bin. This preserves the
        # exact repeat indicator at all three requested thresholds.
        top = np.select([n7 > 0, n6 > 0, n5 > 0, n4 > 0], [7, 6, 5, 4], 3)
        count = np.choose(top - 3, [n3, n4, n5, n6, n7])
        peak = top + .27 + .49 * (count - 1.) / (count + 2.)

    gap = np.log((col('start') + .1) / (age + .1))
    known = (lag > 0).astype(float)
    fraction = 1. - np.log1p(hinge(age - lag) / .1) / np.log1p(age / .1)
    growth = known * np.log((.5 + col('inc3')) / (.5 + n3 * fraction))
    growth4 = known * np.log((.5 + col('inc4')) / (.5 + n4 * fraction))
    fresh = growth * np.exp(-gap)

    # Interpolate log odds between the supplied anchors, extrapolating
    # with a unit b value outside them. Cap saturated offsets for fitting.
    t = levels - 4.
    unit = np.log(10.)
    q, r, s = [np.clip(logit(np.clip(col('p' + str(j + 4)), 1e-12, 1.-1e-12))
                       + unit * j, -9., 5. + j) for j in range(3)]
    offset = (q[:, None] - unit * t
              + (r - q)[:, None] * np.clip(t, 0., 1.)
              + (s - r)[:, None] * np.clip(t - 1., 0., 1.))

    # Feature scales are prior standard deviations under a unit ridge.
    activity = [
        1.3 * one, .38 * (q + 2.), .26 * hinge(q + 2.), .24 * hinge(q),
        .48 * seed, .32 * hinge(seed), .24 * hinge(seed - 1.),
        .36 * a, .22 * hinge(a - 1.6), .31 * b, .19 * (n4 > 0),
        .21 * c, .16 * np.log1p(n6), .27 * mix, .22 * hinge(mix),
        .22 * big, .25 * (peak - 4.), .27 * hinge(peak - mag + .4),
        .20 * depth, .18 * hinge(depth - .5), .35 * gap,
        .16 * gap * seed, .40 * growth, .28 * growth4, .37 * fresh,
        .19 * known * np.log1p(col('inc5')),
    ]
    slope = [.22 * one, .055 * (q + 2.), .08 * seed, .055 * a, .06 * b,
             .13 * mix, .12 * big, .07 * depth, .09 * growth, .08 * gap]
    # The slope below about M4 can differ due to incomplete reporting.
    low = [.53 * one, .17 * seed, .14 * a, .42 * mix, .21 * depth]
    if early:
        mean = col('avgmag') - 3.4
        last = col('last') / age
        concentration = np.log1p(col('recent')) - np.log1p(.04 * n3)
        activity += [.35 * mean, .38 * last, .32 * hinge(last - .7),
                     .38 * concentration, .32 * np.log1p(col('last6')),
                     .40 * (col('radial') - .5), .24 * col('outer'),
                     .18 * (np.log1p(col('energy')) - b)]
        slope += [.19 * mean, .10 * concentration, .08 * col('outer')]
        low += [.55 * mean]
    else:
        elapsed = np.log(age / 20.)
        activity += [.30 * elapsed, .19 * elapsed * growth, .27 * known,
                     .24 * known * lag / age, .22 * np.log1p(col('inc3'))]
        slope += [.09 * elapsed]

    blocks = []
    start = 0
    for columns, basis in [(activity, np.ones_like(t)), (slope, t),
                           (low, np.minimum(t - .2, 0.))]:
        end = start + len(columns)
        blocks.append((slice(start, end), np.column_stack(columns), basis))
        start = end

    cuts = np.round(levels - .05, 2)
    ds = mag[:, None] - cuts
    dp = peak[:, None] - cuts
    distance = np.maximum(ds, dp)
    crossing = (distance < 0.).astype(float)
    local = np.empty((*distance.shape, 7))
    local[:, :, 0] = .17 * hinge(ds)
    local[:, :, 1] = .17 * hinge(dp)
    local[:, :, 2] = .20 * np.clip(distance, -.7, .7)
    local[:, :, 3] = .12 * crossing
    local[:, :, 4] = .07 * crossing * np.clip(a[:, None] - 1., -1., 3.)
    local[:, :, 5] = .10 * crossing * fresh[:, None]
    local[:, :, 6] = .16 * hinge(t - .8)
    return offset, blocks, local.reshape(-1, local.shape[-1])


def _effect(coef, blocks, local, shape):
    out = (local @ coef[-local.shape[1]:]).reshape(shape)
    for idx, x, basis in blocks:
        out += (x @ coef[idx])[:, None] * basis
    return out


def _fit(offset, blocks, local, target):
    """Penalized Newton iterations, collapsing cuts before large products."""
    n, k = offset.shape
    h = local.shape[1]
    tail = slice(-h, None)
    coef = np.zeros(blocks[-1][0].stop + h)
    eta = offset

    def loss(z, beta):
        return ((np.logaddexp(0., z) - target * z) @ _WEIGHT).sum() + .5 * (beta @ beta)

    value = loss(eta, coef)
    for _ in range(12):
        prob = expit(eta)
        residual = (target - prob) * _WEIGHT
        weight = prob * (1. - prob) * _WEIGHT
        score = -coef
        info = np.eye(coef.size)
        score[tail] += local.T @ residual.ravel()
        weighted = local * weight.reshape(-1, 1)
        info[tail, tail] += local.T @ weighted
        for i, (idx, x, f) in enumerate(blocks):
            score[idx] += x.T @ (residual @ f)
            collapsed = np.einsum('nkh,k->nh', weighted.reshape(n, k, h), f)
            info[tail, idx] = collapsed.T @ x
            for jdx, z, g in blocks[:i + 1]:
                info[idx, jdx] += x.T @ (z * (weight @ (f * g))[:, None])
        step = solve(info, score, lower=True, assume_a='pos')
        gain = score @ step
        if gain < 1.e-5:
            break
        change = _effect(step, blocks, local, eta.shape)
        scale = 1.
        while scale > 1.e-6:
            trial = loss(eta + scale * change, coef + scale * step)
            if trial <= value - 1.e-4 * scale * gain:
                break
            scale *= .5
        else:
            break
        value = trial
        coef += scale * step
        eta = eta + scale * change
    return coef


def predict(train, y, test):
    target = np.asarray(y)[:, None] >= np.round(_LEVELS - .05, 2)
    coef = _fit(*_design(train, _LEVELS), target)
    offset, blocks, local = _design(test, np.array([4., 5., 6.]))
    prob = expit(offset + _effect(coef, blocks, local, offset.shape))
    return np.minimum.accumulate(np.clip(prob, 1.e-9, 1. - 1.e-9), axis=1)
