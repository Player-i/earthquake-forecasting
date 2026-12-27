"""Endemic and triggered activity, with partial pooling over magnitude cutoffs."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def _design(frame):
    def f(name):
        return np.asarray(frame[name], dtype=float)

    log = np.log
    l1 = np.log1p
    n = f('n3')
    mag = f('mag')
    peak = np.maximum(mag, f('maxmag'))
    radius = np.maximum(f('radius'), 1.)
    net = np.eye(10)[f('net').astype(int)]
    q = np.clip(np.stack([f('q' + k) for k in '456']), 1e-8, 1. - 1e-8)
    hazard = -l1(-q)

    # Shrink magnitude frequencies up the spatial hierarchy. A changing
    # detection threshold affects the first two ratios more than the third.
    def tails(prefix, prior, mass):
        total = f(prefix + '3')
        high = f(prefix + '4')
        return np.array([
            (f(prefix + '35') + mass * prior[0]) / (total + mass),
            (high + mass * prior[1]) / (total + mass),
            (f(prefix + '5') + 0.4 * mass * prior[2]) / (high + 0.4 * mass)
        ])

    regional = tails('netall', [.32, .10, .10], 160.)
    wide = tails('wide', regional, 320.)
    local = tails('local', wide, 130.)

    def disk(prefix):
        total = f(prefix + '730')
        days = f(prefix + 'Days')
        year = log((f(prefix + '365') + 5.) / (.5 * total + 5.))
        # Invert the probability of an occupied day. Interpolate toward
        # the raw count rate to allow some sustained within-day clustering.
        occupancy = -l1(-(days + .5) / 732.)
        raw = (total + .5) / 731.
        rate = occupancy ** .72 * raw ** .28 * np.exp(.35 * year)
        # Integrated pressure from pre-existing chains. Contributions
        # decay with age, with expected stationary pressure subtracted.
        pressure = sum(w * f(prefix + k) for k, w in
                       [('1', .10), ('7', .045), ('30', .012)])
        excess = np.maximum(pressure - .775 * rate, 0.)
        surge = l1(excess / (.3 + 4. * rate))
        gap = l1(f(prefix + 'Last')) - l1(1. / rate)
        tail = (f(prefix + '4yr') + 40. * local[1]) / (total + 40.)
        return rate, year, log(raw / occupancy), surge, gap, tail

    rate, trend, clump, surge, gap, tail = disk('core')
    close, trend_n, clump_n, surge_n, gap_n, tail_n = disk('near')
    # Fraction of events in the observed two days explainable by normal
    # activity. Once the background accounts for most observations its
    # influence saturates. Recent and long-run activity can have different
    # effects at the same observed count.
    share = 2. * rate / (2. * rate + n)
    endemic = np.minimum(l1(7. * rate * tail / hazard[0]), 3.)
    growth = log((n + .5) / (.5 + f('core7') * 2. / 7. + rate))
    late = (n - f('d1') + .5) / (n + 1.)
    span = l1(f('afSpan') / 5.)
    offset = f('afRad') / radius
    depth = f('depth')
    depth_gap = lambda a, b: l1(np.abs(f(a) - f(b)) / 15.)

    def month(prefix):
        return log((f(prefix + '30d') + 6.) /
                   (f(prefix + '3') * (30. / 730.) + 6.))

    # Scales give prior standard deviations of log-odds corrections.
    activity = np.column_stack([
        .115 * l1(30 * rate), .065 * l1(30 * close),
        .30 * endemic, .36 * share, .18 * endemic * (late - .5),
        .075 * growth, .16 * surge, .11 * surge_n,
        .10 * trend, .055 * trend_n, .075 * clump, .045 * clump_n,
        .055 * gap, .035 * gap_n, .10 * l1(f('core1')),
        .045 * l1(f('local3')), .07 * month('local'),
        .045 * month('wide'), .05 * month('netall'),
        .10 * span, .18 * offset, .12 * f('afSpan') / radius,
        .06 * depth_gap('afDepth', 'depth'), .06 * l1(f('afSep') / 20.),
        .065 * depth_gap('afDepth', 'coreDepth'),
        .045 * depth_gap('depth', 'nearDepth'),
        .16 * f('afFrac'), .12 * f('coreFrac'), .09 * f('nearFrac'),
        .13 * share * f('outer'), .09 * share * span,
        .07 * (f('coreMax') - peak).clip(-2., 2.),
    ])

    reporting = np.column_stack([
        .28 * log(regional[1]), .21 * log(wide[1] / regional[1]),
        .27 * log(local[1] / wide[1]), .30 * log(tail / local[1]),
        .17 * log(tail_n / local[1]), .26 * log(regional[0]),
        .21 * log(local[0] / regional[0]), .15 * log(wide[2]),
        .12 * log(local[2] / wide[2]),
        .38 * f('netallavg'), .30 * f('wideavg'), .26 * f('localavg'),
        .19 * (f('nearM3mean') - f('localavg')) * f('near730') / (30. + f('near730')),
        .16 * (f('avgmag') - f('localavg')) * n / (n + 4.),
        .21 * share * log(tail / .10),
    ])

    # The auxiliary outcomes need their own calibration of the M4 offset.
    # These nuisance predictors are never applied to the three forecasts.
    nuisance = np.column_stack([
        .6 * logit(q[0]), 1.2 * q[0], .5 * log(hazard[1] / hazard[0]),
        .4 * log(np.clip(f('p4'), 1.e-6, 1.)),
        .3 * log(np.clip(f('et4'), 1.e-6, 1.)),
        mag, peak, f('maxmag'), l1(n), l1(f('n4')), l1(f('n35')),
        l1(f('energy')), l1(f('recent')), l1(n - f('d1')),
        f('first'), f('last'), late, f('conc'), f('radial'), f('outer'),
        f('avgmag'), f('sdmag'), log(radius), l1(np.abs(depth) / 10.),
        .7 * net,
    ])
    calibration = np.column_stack([.105 * net, .04 * l1(n),
                                   .05 * mag, .05 * log(radius)])
    # Corrections depending on the particular threshold, shared across
    # all three primary outcomes including the rare M6 events.
    first = peak < np.array([3.95, 4.95, 5.95])[:, None]
    p5 = (f('core5yr') + 45. * local[2]) / (45. + f('core4yr'))
    background = 7. * rate * tail * np.stack([np.ones_like(p5), p5, .1 * p5])
    pressure = np.minimum(l1(background / hazard), 3.)
    delta = np.arange(3.)[:, None]
    varying = np.stack([
        .10 * first, .12 * first * endemic, .06 * first * surge,
        .035 * (logit(q) + 2. + 2.3 * delta).clip(-4., 4.),
        .19 * (pressure - endemic), .105 * delta * log(p5 / .1),
        .12 * (delta == 1) * np.ones_like(q),
        .16 * (delta == 2) * np.ones_like(q),
    ], axis=-1)
    base = np.vstack([logit(q[0]) + 1.95, logit(q[0]) + .92, logit(q)])
    weights = np.vstack([np.full_like(q[0], .32), np.full_like(q[0], .32),
                         np.where(first, 1., .76)])
    return (activity, reporting, nuisance, calibration), varying, base, weights


def predict(train, y, test):
    """Fit a penalized composite Bernoulli likelihood, returning M4/5/6 risks."""
    if len(train) == 0:
        q = np.column_stack([test['q' + k] for k in '456'])
        return np.minimum.accumulate(np.clip(q, 1.e-8, 1. - 1.e-8), axis=1)
    x, varying, base, weight = _design(train)
    xt, varying_t, base_t, _ = _design(test)
    cut = np.array([2.95, 3.45, 3.95, 4.95, 5.95])
    target = (np.asarray(y)[None, :] >= cut[:, None]).astype(float)
    prob = expit(base)
    info = prob * (1. - prob) * weight
    # Each vector gives loadings at the five cutoffs for a single set of
    # coefficients. The second vector lets the auxiliary tasks depart from
    # shared effects, the third allows changes in the upper tail.
    groups = [
        (0., [[1., 1., 1., 1., .95], [1., .56, 0., 0., 0.],
              [0., 0., 0., .32, .5]]),
        (0., [[0., .56, 1., 1.16, 1.25], [.85, .45, 0., 0., 0.],
              [0., 0., 0., .42, .65]]),
        (1.5, [[1., 0., 0., 0., 0.], [0., 1., 0., 0., 0.]]),
        (.14, [[0., 0., 1., 1., 1.], [0., 0., 0., .44, .56]]),
    ]
    blocks = []
    size = 0
    dot = lambda a, b: np.einsum('ij,j->i', a, b)
    for a, b, (bias, loadings) in zip(x, xt, groups):
        center = a.mean(axis=0)
        a, b = a - center, b - center
        if bias:
            a = np.column_stack([a, np.full(len(a), bias)])
            b = np.column_stack([b, np.full(len(b), bias)])
        squares = a * a
        for load in np.asarray(loadings):
            # Diagonal Fisher preconditioning for the optimizer.
            scale = (1. + dot(squares.T, dot(info.T, load ** 2))) ** -.5
            section = slice(size, size + a.shape[1])
            blocks.append((section, a, b, load, scale))
            size += a.shape[1]
    var_scale = (1. + np.einsum('mnd,mnd,mn->d', varying, varying,
                                 info[2:])) ** -.5
    tail = slice(size, size + len(var_scale))

    def linear(coef, forecast):
        eta = (base_t if forecast else base).copy()
        for s, a, b, load, scale in blocks:
            if forecast and not np.any(load[2:]):
                continue
            eta += load[:, None] * dot(b if forecast else a, coef[s] * scale)
        eta[2:] += np.einsum('mnd,d->mn', varying_t if forecast else varying,
                             coef[tail] * var_scale)
        return eta

    def objective(coef):
        eta = linear(coef, False)
        residual = weight * (expit(eta) - target)
        cost = np.sum(weight * (np.logaddexp(0., eta) - target * eta))
        grad = np.empty_like(coef)
        for s, a, _, load, scale in blocks:
            beta = coef[s] * scale
            cost += .5 * np.sum(beta ** 2)
            grad[s] = (beta + dot(a.T, dot(residual.T, load))) * scale
        beta = coef[tail] * var_scale
        cost += .5 * np.sum(beta ** 2)
        grad[tail] = (beta + np.einsum('mnd,mn->d', varying, residual[2:])) * var_scale
        return cost, grad

    fit = minimize(objective, np.zeros(tail.stop), jac=True, method='L-BFGS-B',
                   options={'maxiter': 65, 'ftol': 2.e-9, 'maxcor': 10})
    scores = linear(fit.x, True)[2:]
    out = expit(np.clip(scores, -18., 18.)).T
    return np.minimum.accumulate(out, axis=1)
