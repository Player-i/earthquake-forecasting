"""Negative-binomial survival forecasts with a partially pooled GR slope.

Infer the prior mean and dispersion from the supplied Poisson-gamma curve.
Refit log mean, log shape, and the common magnitude decay rate jointly with
Gaussian penalties.  The objective adds the three marginal binary log losses,
so sequences contribute to all thresholds without requiring an M6+ event.
"""

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.special import expit


def _prior(col):
    h4, h5, h6 = [-np.log1p(-np.clip(col('p' + str(j)), 1e-11, 1 - 1e-12))
                  for j in (4, 5, 6)]
    # For t = log(1 + mean / shape), h5/h4 = log(1 + expm1(t)/10)/t.
    lo, hi = np.zeros_like(h4), np.full_like(h4, 10.)
    ratio = h5 / h4
    for _ in range(20):
        mid = (lo + hi) / 2
        small = np.log1p(.1 * np.expm1(mid)) < ratio * mid
        lo, hi = np.where(small, mid, lo), np.where(small, hi, mid)
    t = (lo + hi) / 2
    mu = 10 * h5 * np.expm1(.1 * t) / (.1 * t)
    # At extreme rates the first two probabilities may have saturated.
    mu = np.where(h4 > 12, np.maximum(mu, 100 * h6), mu)
    # Temper very confident prior shapes to allow residual sequence variation.
    return np.log(mu), .55 * np.log(np.clip(h4 / t, .04, 25.))


def _design(df, full):
    def c(name):
        return np.nan_to_num(np.asarray(df[name], dtype=float),
                             nan=0., posinf=0., neginf=0.)

    logmu, logk = _prior(c)
    mag = c('mag') - 5.5
    dep = np.log1p(c('depth').clip(0) / 25.)
    deep = expit((c('depth') - 65) / 13.)
    n3, n4, n5 = c('n3'), c('n4'), c('n5')
    l3, l4 = np.log1p(n3), np.log1p(n4)
    excess4 = l4 - np.log1p(.1 * n3)
    excess5 = np.log1p(n5) - np.log1p(.1 * n4)
    # Column multipliers give prior standard deviations in natural-log units.
    rate = [.32 * logmu, .42 * mag, .30 * dep, .38 * deep,
            .28 * np.log1p(c('radius')), .34 * np.log(.1 + c('age')),
            .44 * np.log(.1 + c('start')), .30 * l3, .40 * l4,
            .25 * excess4, .32 * excess5, .18 * np.log1p(c('n6'))]
    slope = [.09 * mag, .09 * dep, .07 * l4, .12 * excess4, .12 * excess5]
    shape = [.32 * l4, .26 * logmu, .28 * mag]
    if full:
        day2 = np.log1p(np.maximum(0., n3 - c('d1')))
        day2_4 = np.log1p(np.maximum(0., n4 - c('d1_4')))
        late = np.log1p(c('recent')) - np.log1p(.025 * n3)
        avg = np.clip(c('avgmag') - 3.5, -1, 1.5)
        rate.extend([.34 * day2, .38 * day2_4, .36 * late,
                     .24 * np.log1p(c('last6')), .33 * c('last'),
                     .26 * c('maxmag'), .30 * avg,
                     .22 * (np.log1p(c('energy')) - l3),
                     .55 * c('radial'), .38 * c('outer')])
        slope.extend([.23 * avg, .08 * late, .07 * c('maxmag')])
        shape.append(.30 * late)
    return logmu, logk, [np.column_stack(v) for v in (rate, slope, shape)]


def predict(train, y, test):
    """Return probabilities of one or more events at M4+, M5+ and M6+."""
    full = 'recent' in train
    lm, lk, blocks = _design(train, full)
    tm, tk, other = _design(test, full)
    y = np.asarray(y, dtype=float)
    centers = [x.mean(axis=0) if len(x) else np.zeros(x.shape[1]) for x in blocks]

    def centered(arrays):
        return [np.column_stack((np.full(len(x), intercept), x - center))
                for x, center, intercept in zip(arrays, centers, (.95, .28, 1.1))]

    X = centered(blocks)
    cuts = np.cumsum([v.shape[1] for v in X])
    step = np.arange(3, dtype=float)

    def forward(theta, base, dispersion, features):
        a, b, d = [np.einsum('ij,j->i', x, w)[:, None]
                   for x, w in zip(features, np.split(theta, cuts[:-1]))]
        # Positive decay by construction. At zero correction, decay = ln(10).
        raw = np.log(9.) + b / .9
        decay = np.logaddexp(0., raw)
        logshape = dispersion[:, None] + d
        z = base[:, None] + a - step * decay - logshape
        k = np.exp(logshape)
        h = k * np.logaddexp(0., z)
        dh = k * expit(z)
        return h, (dh, -step * dh * expit(raw) / .9, h - dh)

    initial = np.zeros(cuts[-1])
    # Whiten using the expected curvature at the prior, including ridge.
    h, deriv = forward(initial, lm, lk, X)
    fisher = np.eye(len(initial))
    for j in range(3):
        jac = np.column_stack([x * v[:, j:j+1] for x, v in zip(X, deriv)])
        jac /= np.sqrt(np.expm1(np.clip(h[:, j:j+1], 1e-15, 60)))
        fisher += np.einsum('ni,nj->ij', jac, jac)
    transform = solve_triangular(cholesky(fisher), np.eye(len(initial)))

    def objective(w):
        theta = transform @ w
        h, deriv = forward(theta, lm, lk, X)
        prob = np.maximum(-np.expm1(-h), 1e-100)
        loss = ((1 - y) * h - y * np.log(prob)).sum() + .5 * (theta @ theta)
        residual = 1. - y / prob
        grad = np.concatenate([np.einsum('ni,nj,nj->i', x, residual, v)
                               for x, v in zip(X, deriv)])
        return loss, transform.T @ (grad + theta)

    fit = minimize(objective, initial, jac=True, method='L-BFGS-B',
                   options={'maxiter': 48, 'ftol': 1e-9})
    h, _ = forward(transform @ fit.x, tm, tk, centered(other))
    return np.clip(-np.expm1(-h), 1e-10, 1. - 1e-10)
