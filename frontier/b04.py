"""Reconcile endemic activity, sequence contrast and magnitude continuation models."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


_CUT = np.array([3.95, 4.95, 5.95])


def _features(df):
    def c(name):
        return df[name].to_numpy(dtype=float)

    def probs(name):
        return np.clip(np.column_stack([c(name + k) for k in '456']), 1e-10, 1 - 1e-9)

    def smooth(count, total, parent, size):
        return (count + size * parent) / (total + size)

    q = np.minimum.accumulate(probs('q'), axis=1)
    n, d = c('n3'), c('depth')
    obs = n / (n + 5.)
    hist = c('core730')
    close = c('near730')
    hc, hn = hist / (hist + 10.), close / (close + 10.)
    log = np.log1p
    # Smooth adjacent magnitude bands separately. A shortfall at 3.0 need
    # not imply the same change in slope above 4.0.
    def band(num, den, prior, strength):
        vals = []
        for area, size in [('netall', 4.), ('wide', 1.5), ('local', 1.)]:
            prior = smooth(c(area + num), c(area + den), prior, strength * size)
            vals.append(prior)
        return vals

    g, w, loc = band('4', '3', .11, 80.)
    base35, _, m35 = band('35', '3', .34, 60.)
    _, _, m45 = band('45', '4', .33, 40.)
    tail, _, tloc = band('5', '4', .11, 50.)
    f = smooth(c('core4yr'), hist, loc, 70.)
    fn = smooth(c('near4yr'), close, loc, 60.)
    t = smooth(c('core5yr'), c('core4yr'), tloc, 40.)
    # Use distinct days to temper the leverage of historic swarms.
    week = (c('coreDays') + .25)**.64 * (hist + .25)**.36 * (7 / 730)
    level = [
        .19 * log(c('coreDays')), .10 * log(hist), .13 * log(c('nearDays')),
        .06 * log(c('local3')), .055 * log(c('wide3')),
        .07 * log(c('radius')), .085 * log(hist / (1 + c('coreDays'))),
        .11 * np.clip(c('coreMax') - 4, -1.2, 2.5),
        .075 * np.clip(c('nearMax') - 4, -1.2, 2.5),
        .075 * np.log((c('core365') + 2) / (hist - c('core365') + 2)),
        .065 * log(c('local30d') / (1 + c('local3') / 24)),
        .075 * log(c('wide30d') / (1 + c('wide3') / 24)),
    ]
    # Relative rates compare a seed's sequence to its own immediate past
    # and to a longer, less volatile estimate of disk activity.
    recent = [
        .12 * log(c('core1')), .10 * log(c('core7')), .10 * log(c('core30')),
        .085 * log(c('near1')), .075 * log(c('near30')),
        .07 * log(c('coreLast')), .045 * log(c('nearLast')),
    ]
    contrast = [
        .25 * log(week / (.8 + n)), .20 * log(week / (.4 + c('recent'))),
        .17 * np.log((.6 + c('core7')) / (.6 + n)),
        .14 * log(c('core1') / (.5 + n)),
        .12 * log(c('core30') / (1 + 4 * week)),
        .09 * log(c('near7') / (1 + close / 100)),
        .12 * log(hist / (2 + close)), .08 * log(close / (2 + hist)),
        .10 * log(c('nearDays') / (1 + n)),
        .12 * log(week) * (c('outer') - .5),
        .14 * log(week) * (c('d1') / n - .5),
    ]
    depth = [
        .105 * np.arcsinh(d / 25), .09 * hc * np.arcsinh(abs(d - c('coreDepth')) / 20),
        .09 * hn * np.arcsinh(abs(d - c('nearDepth')) / 20),
        .21 * hc * (c('coreFrac') - .65), .15 * hn * (c('nearFrac') - .65),
        .085 * np.arcsinh(abs(c('afDepth') - d) / 20),
        .065 * np.arcsinh(c('afSep') / 25), .145 * (1 - c('afFrac')),
        .14 * hc * (c('afFrac') - c('coreFrac')),
        .07 * log(c('afRad') / 5), .07 * log(c('afSpan') / 5),
    ]
    reporting = [
        .25 * np.log(g / .11), .20 * np.log(w / g), .28 * np.log(loc / w),
        .25 * np.log(f / loc), .18 * np.log(fn / loc),
        .24 * np.log(m35 / base35), .21 * np.log(m35**2 / loc),
        .23 * np.log(m45**2 / tloc), .19 * np.log(tail / .11), .17 * np.log(t / tail),
        .46 * (c('netallavg') - 3.4), .40 * hn * (c('nearM3mean') - 3.4),
        .32 * obs * (c('avgmag') - c('localavg')),
        .16 * np.log(smooth(c('n35'), n, m35, 10.) / m35),
        .14 * np.log(smooth(c('n4'), n, f, 15.) / f),
        .16 * obs * (c('minmag') - 3.),
    ]
    # Network offsets and coarse controls keep context from acting as
    # a proxy for errors in the original forecast.
    common = [
        .07 * log(n), .05 * log(c('recent')), .065 * (c('mag') - 4),
        .065 * (c('maxmag') - 4), .08 * c('radial'), .09 * c('last'),
    ] + [.15 * (c('net') == j) for j in range(10)]
    hazard = -np.log1p(-q)
    pre = week[:, None] * f[:, None] * t[:, None]**np.arange(3)
    first = np.maximum(c('mag'), c('maxmag'))[:, None] < _CUT
    pressure = np.minimum(log(pre / hazard), 5.)
    status = np.stack([
        .12 * first, .09 * (c('maxmag')[:, None] >= _CUT),
        .055 * np.clip(logit(q), -11, 4),
        .052 * np.clip(logit(probs('et')) - logit(q), -3., 3.),
        .035 * np.clip(logit(probs('p')) - logit(q), -3., 3.),
        .19 * pressure, .09 * pressure * first,
    ], axis=2)
    parts = [common + recent + depth, level, contrast, reporting]
    return q, [np.clip(np.column_stack(x), -.92, .92) for x in parts], status


def _design(features, model, mask):
    q, (common, level, contrast, reporting), status = features
    rows, k = np.nonzero(mask)
    if model == 0:
        rate = np.column_stack((common, level))
    elif model == 1:
        rate = np.column_stack((common, contrast))
    else:
        rate = np.column_stack((common, level * .7, contrast * .7))
    # In continuation space, activity mostly affects the initial crossing.
    # In marginal space, magnitude slope corrections accumulate by stage.
    if model == 2:
        q = q / np.column_stack((np.ones(len(q)), q[:, :-1]))
        activity, shape, slope = [1., .09, .04], [1., .22, .18], [0., 1., .9]
    else:
        activity, shape, slope = [1., 1., 1.], [1., 1., 1.], [0., 1., 1.75]
    x = np.column_stack((
        rate[rows] * np.take(activity, k)[:, None],
        reporting[rows] * np.take(shape, k)[:, None],
        reporting[rows] * (.52 * np.take(slope, k)[:, None]),
        status[rows, k],
    ))
    return x, logit(np.clip(q[rows, k], 1e-10, 1 - 1e-9)), k


def _expert(train, test, events, model):
    mask = np.ones_like(events, dtype=bool)
    if model == 2:
        mask[:, 1:] = events[:, :-1]
    x, base, stage = _design(train, model, mask)
    y = events[mask].astype(float)
    # Center each stage so a shared slope does not force a change in
    # calibration. Keep a separate regularized intercept even for empty tails.
    centers = np.zeros((3, x.shape[1]))
    for k in range(3):
        sel = stage == k
        if sel.any():
            centers[k] = x[sel].mean(axis=0)
    x -= centers[stage]
    x = np.column_stack((x, .23 * np.eye(3)[stage]))
    # The column scales encode prior SDs on the log odds scale.
    # Diagonal Fisher scaling is only for conditioning the optimizer.
    weight = np.take([.85, .78, .68], stage) if model != 2 else np.ones(len(y))
    v = weight * expit(base) * expit(-base)
    scale = 1 / np.sqrt(1 + np.einsum('ij,ij,i->j', x, x, v))
    x *= scale

    def objective(theta):
        z = base + np.einsum('ij,j->i', x, theta)
        penalty = theta * scale**2
        loss = np.sum(weight * (np.logaddexp(0., z) - y * z))
        grad = np.einsum('ij,i->j', x, weight * (expit(z) - y))
        return loss + .5 * np.sum(theta * penalty), grad + penalty

    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B',
                      options={'maxiter': 36, 'ftol': 1e-9})
    beta = result.x * scale
    z, offset, k = _design(test, model, np.ones_like(test[0], dtype=bool))
    shift = np.einsum('ij,j->i', z - centers[k], beta[:-3]) + .23 * beta[-3:][k]
    p = expit(offset + 2.3 * np.tanh(shift / 2.3)).reshape(-1, 3)
    if model == 2:
        return np.cumprod(p, axis=1)
    return np.minimum.accumulate(p, axis=1)


def predict(train, y, test):
    """Return rowwise probabilities of one or more M4, M5 and M6 events."""
    if not len(test):
        return np.empty((0, 3))
    new = _features(test)
    if not len(train):
        return new[0]
    old = _features(train)
    events = np.asarray(y)[:, None] >= _CUT
    models = [new[0]] + [_expert(old, new, events, j) for j in range(3)]
    # Limit the influence of any one extreme estimate in log odds.
    estimates = logit(np.clip(np.stack(models), 1e-11, 1 - 1e-9))
    center = np.median(estimates, axis=0)
    weights = np.array([.16, .26, .28, .30])[:, None, None]
    pooled = center + np.sum(weights * np.tanh(estimates - center), axis=0)
    return np.minimum.accumulate(expit(pooled), axis=1)
