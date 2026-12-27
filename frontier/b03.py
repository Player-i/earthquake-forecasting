"""Credibility-weighted correction of a Poisson model for the weekly maximum."""
import numpy as np
from scipy.optimize import minimize


def _dot(x, b):
    return np.einsum('ij,j->i', x, b, optimize=False)


def _fit(x, exposure, hit, weight):
    """Ridge MAP for complementary log-log regression with a hazard offset.

    Each column already includes the prior SD of its coefficient. Rescale
    numerically by the diagonal of the information matrix at the prior.
    """
    if len(hit) == 0:
        return np.zeros(x.shape[1])
    scale = (1 + np.einsum('ij,ij,i->j', x, x, weight * exposure,
                           optimize=False)) ** -0.5
    pos = np.flatnonzero(hit)

    def objective(v):
        beta = scale * v
        rate = exposure * np.exp(np.clip(_dot(x, beta), -40., 40.))
        # Empty bands contribute their mean count to the negative log likelihood.
        loss = rate.copy()
        r = rate[pos]
        p = -np.expm1(-r)
        loss[pos] = -np.log(p)
        rate[pos] = -r * np.exp(-r) / p
        value = np.sum(weight * loss) + 0.5 * np.sum(beta * beta)
        g = np.einsum('ij,i->j', x, weight * rate, optimize=False)
        return value, scale * (g + beta)

    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B',
                   options={'maxiter': 80, 'ftol': 1.e-10, 'maxcor': 15})
    return scale * fit.x


def _features(data):
    def c(key):
        return np.asarray(data[key], dtype=float)

    log, lp = np.log, np.log1p
    one = np.ones(len(data))
    net = (c('net')[:, None] == np.arange(10)).astype(float)
    q = np.column_stack([c('q4'), c('q5'), c('q6')])
    h = -lp(-np.clip(q, 1.e-9, 1 - 1.e-10))
    h4 = h[:, 0]
    bands = np.maximum(1.e-10, h - np.column_stack([h[:, 1:], 0 * one]))
    mag, n, depth = c('mag'), c('n3'), c('depth')
    seen = np.maximum(mag, c('maxmag'))
    first = seen[:, None] < np.array([3.95, 4.95, 5.95])

    # Nested beta-binomial estimates of mark frequencies. A local posterior
    # borrows its baseline from the parent area. Small disks get most of
    # their information from outside. Conditional tails have their own priors.
    p4, p54, p65, p35, mean = 0.11, 0.1, 0.1, 0.33, 3.40
    f4, f54, acceleration = [], [], []
    for area, strength in [('netall', 280.), ('wide', 180.), ('local', 100.)]:
        a, b, d = c(area+'3'), c(area+'4'), c(area+'5')
        p4 = (b + strength * p4) / (a + strength)
        p35 = (c(area+'35') + strength * p35) / (a + strength)
        mean = (a * c(area+'avg') + strength * mean) / (a + strength)
        p54 = (d + 0.55 * strength * p54) / (b + 0.55 * strength)
        p65 = (c(area+'6') + 80 * p65) / (d + 80)
        f4.append(log(p4 / .11))
        f54.append(log(p54 / .1))
        acceleration.append(log((3 + c(area+'30d')) / (3 + a * 30 / 730)))

    core, near = c('core730'), c('near730')
    fc = log((c('core4yr') + 48*p4) / (core + 48) / .11)
    fn = log((c('near4yr') + 48*p4) / (near + 48) / .11)
    high = log((c('core5yr') + c('near5yr') + 85*p54) /
               (c('core4yr') + c('near4yr') + 85) / .1)
    low = log(p35 / .33)
    near_mean = (c('nearM3mean') - mean) * near / (60 + near)
    reporting = np.column_stack([
        .22*f4[0], .17*f4[1], .21*f4[2], .26*fc, .18*fn,
        .28*low, .66*(mean - 3.4), .68*near_mean,
        .10*f54[2], .13*high,
    ]).clip(-.55, .55)

    # Distinct days discount bursts in the long-run intensity. Compare this
    # with both the prior hazard and the 48h count. At short lags use
    # recency-weighted counts to distinguish an ongoing swarm from background.
    active = np.sqrt(core * c('coreDays'))
    close = np.sqrt(near * c('nearDays'))
    bg = active * (7. / 730.)
    bg_ratio = lp(.11 * bg / (.003 + h4))
    burst = c('core1') + .52*(c('core7') - c('core1')) + .21*(c('core30') - c('core7'))
    near_burst = .5*c('near1') + .3*c('near7') + .2*c('near30')
    core_trend = log((2 + c('core365')) / (2 + core - c('core365')))
    near_trend = log((2 + c('near365')) / (2 + near - c('near365')))
    recent = log((1 + c('core30')) / (1 + core * 30 / 730))
    overlap = core / (core + 8)
    adjacent = near / (near + 8)
    activity = np.column_stack([
        .10*lp(active), .065*lp(close), .05*lp(c('local3')), .035*lp(c('wide3')),
        .13*log((1 + core)/(1 + c('coreDays'))),
        .075*log((1 + near)/(1 + c('nearDays'))),
        .36*bg_ratio, .20*lp(bg / n), .14*lp(burst), .085*lp(near_burst),
        .15*lp(burst / n), .105*recent, .062*core_trend, .043*near_trend,
        .044*lp(c('coreLast')), .029*lp(c('nearLast')),
        .095*acceleration[2], .085*acceleration[1], .071*acceleration[0],
        .083*(c('coreMax') - 4)*overlap, .05*(c('nearMax') - 4)*adjacent,
        .16*(c('coreFrac') - .6)*overlap, .11*(c('nearFrac') - .6)*adjacent,
        .066*lp(np.abs(c('coreDepth') - depth)/20)*overlap,
        .18*(c('afFrac') - 1), .088*lp(np.abs(c('afDepth') - depth)/15),
        .072*lp(c('afSep')/20), .072*lp(c('afRad')/10), .105*lp(c('afSpan')/10),
    ])

    # Controls let the M3 band learn a different productivity curve and
    # different catalog completeness without forcing either onto M4+.
    size = log(h4 / .1).clip(-5, 5)
    base = np.column_stack([
        .12*one, .12*net, .04*size, .056*(mag - 4), .048*log(n),
        .039*lp(np.maximum(depth, 0)/15), .045*(c('maxmag') - 3.5),
        .043*log((.005 + c('et4')) / (.005 + q[:, 0])),
        .039*log((.005 + c('p4')) / (.005 + q[:, 0])),
    ])
    controls = np.column_stack([
        5*base, .65*net, .15*net*size[:, None], .12*np.abs(size),
        .30*lp(c('recent')), .25*lp(c('last6')), .22*lp(c('n4')),
        .23*lp(c('d1')), .38*c('last'), .36*c('first'), .42*c('radial'),
        .28*log(np.maximum(c('radius'), 1)/30), .25*c('conc'), .38*(c('avgmag') - 3.4),
        .51*(c('minmag') - 3.), 1.65*reporting,
    ])
    # Changes in mark slope are shared by M5 and M6. The local M5:M4
    # ratio has more effective observations than the M6:M5 ratio.
    slope = np.column_stack([
        .135*one, .097*net, .054*(mag - 4.), .032*size,
        .11*log((h[:, 1] + .00001) / (.1*h4 + .00001)),
        .12*fc, .15*f54[0], .14*f54[1], .17*f54[2], .21*high,
        .08*log(p65 / .1), .085*bg_ratio, .041*lp(burst),
    ]).clip(-.45, .45)
    crossing = np.column_stack([.087*one, .13*bg_ratio, .055*recent,
                                .105*fc, .06*lp(c('afSpan')/10)])
    return bands, activity, reporting, base, controls, slope, crossing, first


def predict(train, y, test):
    tr, te = _features(train), _features(test)
    y = np.asarray(y).ravel()
    if not len(y) or not len(test):
        return -np.expm1(-np.cumsum(te[0][:, ::-1], axis=1)[:, ::-1])

    center = tr[1].mean(axis=0)
    a, b = [(items[1] - center).clip(-.85, .85) for items in (tr, te)]
    # A maximum in the M3 band reveals activity only when no larger event
    # occurred. Estimate the shared history effect on that risk set.
    risk3 = y < 3.95
    productivity = np.zeros(a.shape[1])
    if np.count_nonzero(risk3 & (y >= 2.95)) >= 25:
        h3 = 5 * tr[0].sum(axis=1)**.82
        aux = np.column_stack([a, tr[4]])
        productivity = _fit(aux[risk3], h3[risk3], y[risk3] >= 2.95,
                            np.full(risk3.sum(), .70))[:a.shape[1]]

    def design(features, act):
        _, _, reporting, base, _, slope, crossing, first = features
        shared = _dot(act, productivity).clip(-1.6, 1.6)
        common = np.column_stack([base, .81*act, reporting, .38*shared])
        special = np.column_stack([crossing, .15*shared])
        blocks = []
        for j, multiplier in enumerate([0., 1., 1.68]):
            blocks.append(np.column_stack([common, multiplier*slope,
                                           first[:, j, None]*special]))
        return np.vstack(blocks), np.tile(.34*shared, 3)

    # For a weekly maximum in band k, higher bands are empty, band k
    # is occupied and lower bands are unobserved. Fit this likelihood with
    # mildly higher weight for crossing a previously unobserved threshold.
    x, initial = design(tr, a)
    offset = tr[0].T.ravel() * np.exp(initial)
    level = np.searchsorted([3.95, 4.95, 5.95], y, side='right')
    j = np.arange(1, 4)[:, None]
    risk = (level <= j).ravel()
    occupied = (level == j).ravel()
    weights = .54 + .22 * tr[-1].T.ravel()
    beta = _fit(x[risk], offset[risk], occupied[risk], weights[risk])
    xt, initial = design(te, b)
    shift = _dot(xt, beta) + initial
    rates = te[0] * np.exp(shift.reshape(3, -1).T.clip(-1.65, 1.65))
    cumulative = np.cumsum(rates[:, ::-1], axis=1)[:, ::-1]
    return (-np.expm1(-cumulative)).clip(1.e-10, 1 - 1.e-10)
