"""Pooled odds correction for catalog completeness, tail shape and persistence."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def _design(frame):
    def col(name):
        return np.asarray(frame[name], dtype=float)

    def bound(x):
        return np.clip(x, -1., 1.)

    # Shrink the two parts of the survival curve separately. The slope is
    # estimated only from reports above 3.45, so its effective sample is smaller.
    def pool(field, count, prior, pseudo):
        local = (col('local' + count) + pseudo) / (col('local' + count) + 90.)
        wide = (col('wide' + count) + pseudo) / (col('wide' + count) + 55.)
        back = prior + wide * (col('area' + field) - prior)
        return back + local * (col('loc' + field) - back)

    tail = 1. - pool('Capture', '3', .7, 20.)
    b = pool('TailB', '35', np.log10(np.e) / .45, 15.)
    recent = col('local30d') / (col('local30d') + 25.)

    def change(prefix):
        return col(prefix + 'OldB') - col(prefix + 'NewB')

    heavier = recent * change('loc') + (1. - recent) * change('area')
    missed = -recent * col('locDrift') - (1. - recent) * col('areaDrift')
    # Only partially extrapolate recent shifts in reporting to the next week.
    frac = np.clip(tail + .4 * missed, .06, .91)
    slope = np.clip(b - .3 * heavier, .4, 1.9)
    floor = pool('Floor', '3', 3., 0.)
    rounded = pool('Round', '3', .5, 10.)

    # Separate activity spread over day two from one short-lived burst.
    day2 = bound(col('decayErr') / 2.)
    end = bound(col('growthErr') / 2.)
    occupied = sum((col('tBin' + str(i)) > 0).astype(float) for i in range(4, 8))
    sustained = np.maximum(day2, 0.) * np.maximum(occupied - 1., 0.) / 3.
    fading = np.maximum(day2, 0.) * np.maximum(-end, 0.)
    n, early = col('n3'), col('d1')
    mark_shift = col('splitEnergy') - np.log1p(n - early) + np.log1p(early)
    lift = bound(mark_shift / 1.5 + col('shiftLow'))
    quiet = col('coreQuiet')
    maximum = np.maximum(col('mag'), col('maxmag'))

    offsets, blocks, weights = [], [], []
    for j in range(3):
        k = str(4 + j)
        base = logit(np.clip(col('r' + k), 1.e-9, 1. - 1.e-9))
        repeat = (maximum >= 3.95 + j).astype(float)
        distance = .5 + j
        # Compare observed and catalog odds of a mark >=3.45 *below* the
        # target. Conditioning avoids counting a first crossing as evidence
        # for a steep magnitude distribution. Add ten catalog observations.
        crossing = frac * np.power(10., -distance * slope)
        expected = (frac - crossing) / (1. - crossing)
        high = col('n35') - col('n' + k)
        low = n - col('n35')
        excess = bound(np.log1p(high / (10. * expected))
                       - np.log1p(low / (10. * (1. - expected))))

        # Each scale is a prior standard deviation in log odds for a unit
        # feature. The change in b has more leverage on longer tails.
        blocks.append(np.column_stack((
            np.full(len(frame), .065), np.full(len(frame), .05 * j),
            .085 * repeat, .09 * bound((base + 2. + 1.9 * j) / 2.),
            .18 * bound(np.log(tail / .3)),
            .19 * bound(2.303 * distance * (.97 - b)),
            .13 * bound(3. * missed), .13 * bound(2.303 * distance * heavier),
            .09 * bound(2. * (floor - 3.)), .065 * (2. * rounded - 1.),
            .18 * excess, .11 * excess * (1. - repeat),
            .09 * (2. * quiet - 1.), .12 * day2, .12 * end,
            .19 * sustained, .12 * fading, .10 * lift,
            .15 * lift * np.maximum(day2, 0.), .12 * day2 * (quiet - .5),
        )))
        offsets.append(base)
        weights.append(.36 - .22 * repeat)
    return np.vstack(blocks), np.concatenate(offsets), np.concatenate(weights)


def predict(train, y, test):
    x, base, weight = _design(train)
    targets = (np.asarray(y)[None, :] >= np.array([3.95, 4.95, 5.95])[:, None]).ravel()
    # Regularized nuisance offsets absorb differences in calibration between
    # training networks. Only the shared coefficients are exported.
    codes, index = np.unique(np.asarray(train['net']), return_inverse=True)
    group = (index.reshape(1, -1) + len(codes) * np.arange(3)[:, None]).ravel()
    p = x.shape[1]

    def objective(theta):
        z = base + np.einsum('ij,j->i', x, theta[:p]) + .4 * theta[p:][group]
        loss = np.sum(weight * (np.logaddexp(0., z) - targets * z))
        error = weight * (expit(z) - targets)
        grad = theta.copy()
        grad[:p] += np.einsum('ij,i->j', x, error)
        grad[p:] += .4 * np.bincount(group, weights=error, minlength=3 * len(codes))
        return loss + .5 * np.sum(theta ** 2), grad

    fit = minimize(objective, np.zeros(p + 3 * len(codes)), jac=True,
                   method='L-BFGS-B', options={'maxiter': 30, 'ftol': 1.e-9})
    features, offset, _ = _design(test)
    update = np.einsum('ij,j->i', features, fit.x[:p])
    prob = expit(offset + .65 * np.tanh(update / .65)).reshape(3, -1).T
    return np.minimum.accumulate(prob, axis=1)
