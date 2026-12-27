"""Pooled seven-day excess hazard model.

Start with the three supplied probabilities and learn corrections on the
log cumulative hazard scale. A common correction across magnitudes shares
evidence on rare outcomes. Gaussian penalties allow smaller deviations from
that correction by threshold and on sequences yet to cross the threshold.

For timed histories, measure departures from an Omori clock (c=0.02 days).
Use both sustained departures since day one and bursts in the final hours.
For both arms, compare successive magnitude counts with tenfold thinning.
The smoothed log ratios measure rate shifts while bounded count residuals
let the model distinguish large, convincingly abnormal counts from noise.
"""
import numpy as np
from scipy.optimize import minimize


def _departure(observed, expected):
    # Pseudocount stabilizes log ratios for the many short catalogues.
    lr = np.log1p(observed) - np.log1p(expected)
    z = (observed - expected) / np.sqrt(1.0 + expected)
    return np.clip(lr, -3, 3), np.tanh(z / 2)


def _design(frame, timed):
    def col(name):
        return np.nan_to_num(np.asarray(frame[name], dtype=float),
                             nan=0., posinf=0., neginf=0.)

    age = np.maximum(col('age'), .001)
    gap = np.maximum(col('start') - age, 0)
    n = [np.maximum(col('n' + str(i)), 0) for i in range(3, 8)]
    a, b, c, d, e = n
    mag = np.clip(col('mag') - 5.5, -3, 4)
    low, low_z = _departure(.1 * a, b)
    high, high_z = _departure(c, .1 * b)
    top, _ = _departure(d, .1 * c)
    common = [
        .8 * np.ones_like(age), .32 * mag,
        .24 * np.log((np.maximum(col('depth'), 0) + 15) / 30),
        .20 * np.log((np.maximum(col('radius'), 0) + 10) / 100),
        .18 * np.clip(np.log(age / 2), -3, 3), .16 * np.log1p(gap),
        .32 * np.log1p(a / 4), .25 * np.log1p(b),
        .28 * (b > 0), .27 * (c > 0), .18 * (d > 0), .12 * (e > 0),
        .52 * low, .25 * low_z, .30 * high, .22 * high_z, .18 * top,
        .20 * np.maximum(low, 0), .15 * np.maximum(high, 0),
        .16 * np.log1p(a) * (b == 0),
    ]

    if timed:
        clock = np.log1p(age / .02)

        def tail(t):
            return np.clip(1 - np.log1p(np.maximum(t, 0) / .02) / clock, 0, 1)

        day2 = np.maximum(a - col('d1'), 0)
        day2_big = np.maximum(b - col('d1_4'), 0)
        late, late_z = _departure(day2, a * tail(1.))
        big, big_z = _departure(day2_big, b * tail(1.))
        six, six_z = _departure(np.maximum(col('last6'), 0), a * tail(age - .25))
        # Integrate the exponential recency kernel by midpoint quadrature
        # under the uniform distribution of transformed Omori times.
        grid = (np.arange(48) + .5) / 48
        days = .02 * np.expm1(clock[:, None] * grid)
        expected = a * np.exp(np.clip((days - 2) / .25, -60, 15)).mean(axis=1)
        recent, recent_z = _departure(np.maximum(col('recent'), 0), expected)
        # Under the clock, the youngest event's tail fraction times the
        # catalogue size is of order one, independently of productivity.
        quiet = np.log1p(a * tail(col('last')))
        largest = np.clip(col('maxmag') - col('mag'), -4, 2)
        energy = np.clip(np.log1p(np.maximum(col('energy'), 0))
                         - np.log1p(.5 * a), -3, 3)
        common += [
            .37 * late, .29 * late_z, .28 * big, .18 * big_z,
            .24 * six, .19 * six_z, .33 * recent, .25 * recent_z,
            .23 * quiet, .16 * np.maximum(late, 0),
            .16 * np.maximum(recent, 0), .20 * (day2_big > 0),
            .27 * largest, .27 * np.maximum(largest, 0), .19 * energy,
            .37 * np.clip(col('avgmag') - 3.4, -1, 2.5),
            .48 * (col('radial') - .4), .30 * (col('outer') - .3),
            .11 * late * np.clip(largest + 1, -1, 2),
        ]

    base = np.column_stack([col('p' + str(i)) for i in (4, 5, 6)])
    offset = np.log(-np.log1p(-np.clip(base, 1e-10, 1 - 1e-10)))
    blocks = []
    for j in range(3):
        level = np.clip(offset[:, j] + 1.6 + 2.3 * j, -5, 4)
        first = (n[j + 1] == 0).astype(float)
        # Independent deviations are small relative to the shared terms.
        extra = [.21 * level, .22 * first, .12 * first * low,
                 .11 * first * mag]
        for k in range(3):
            active = float(j == k)
            extra.extend([active * .35 * np.ones_like(age), active * .12 * level,
                          active * .17 * first, active * .10 * high])
        blocks.append(np.column_stack(common + extra))
    return np.concatenate(blocks), offset.T.reshape(-1)


def predict(train, y, test):
    """Fit the penalized Bernoulli likelihood, returning ordered marginals."""
    timed = 'recent' in train
    x, offset = _design(train, timed)
    target = np.asarray(y, dtype=float).T.reshape(-1)

    def objective(beta):
        eta = offset + np.einsum('ij,j->i', x, beta)
        # Continue the exponential hazard linearly past 30 to keep
        # optimization stable when a trial step sharply increases rates.
        excess = np.maximum(eta - np.log(30.), 0.)
        rate = np.exp(eta - excess)
        hazard = rate * (1 + excess)
        prob = -np.expm1(-hazard)
        loss = np.where(target > .5, -np.log(np.maximum(prob, 1e-300)), hazard)
        score = np.where(target > .5,
                         -np.exp(-hazard) * (rate / np.maximum(prob, 1e-300)),
                         rate)
        grad = np.einsum('ij,i->j', x, score) + beta
        return loss.sum() + .5 * np.dot(beta, beta), grad

    fit = minimize(objective, np.zeros(x.shape[1]), method='L-BFGS-B',
                   jac=True, options={'maxiter': 65, 'ftol': 1e-9})
    xt, ot = _design(test, timed)
    eta = ot + np.einsum('ij,j->i', xt, fit.x)
    p = -np.expm1(-np.exp(np.clip(eta, -25, 5)))
    return np.minimum.accumulate(np.clip(p.reshape(3, -1).T, 1e-10, 1-1e-9), axis=1)
