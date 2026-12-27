"""Reverse magnitude survival model with first-crossing and repeat strata."""

import numpy as np
from scipy.optimize import minimize


_CUT = np.array([3.95, 4.95, 5.95])


def _history(col):
    # Pool conditional tail probabilities from the network down to 100 km.
    # Each prior sample size is in events that reached the preceding cutoff.
    suffix = ("3", "35", "4", "45", "5", "6")
    prior = np.array([75., 45., 30., 25., 80.])
    step = 10. ** -np.array([.5, .5, .5, .5, 1.])
    tails, trend, volumes = [], [], []
    for area in ("netall", "wide", "local"):
        count = np.hstack([col(area + s) for s in suffix])
        step = (count[:, 1:] + prior * step) / (count[:, :-1] + prior)
        tails.append(np.cumprod(step, axis=1)[:, [1, 3, 4]])
        recent = col(area + "30d")
        older = np.maximum(count[:, :1] - recent, 0.)
        trend.append(np.clip(np.log((recent + 2.) / (older * (30. / 700.) + 2.)),
                             -2., 2.))
        volumes.append(count[:, :1])
    return tails, trend, volumes


def _design(frame):
    def col(key):
        return np.asarray(frame[key], dtype=float).reshape(-1, 1)

    def hazard(prefix):
        p = np.hstack([col(prefix + k) for k in ("4", "5", "6")])
        return -np.log1p(-np.clip(p, 1.e-12, 1. - 1.e-10))

    # Disjoint magnitude bands. Their integrated hazards telescope to q.
    h = np.maximum.accumulate(hazard("q")[:, ::-1], axis=1)[:, ::-1]
    base = h.copy()
    base[:, :-1] -= h[:, 1:]
    base = np.maximum(base, 1.e-13)

    (net, wide, local), trend, (_, nw, nl) = _history(col)
    level = _CUT - 3.95
    seed, peak = col("mag"), col("maxmag")
    gap = np.maximum(seed, peak) - _CUT
    first = gap < 0.
    n = col("n3")

    def ratio(a, b):
        return np.clip(np.log((a + 1.e-9) / (b + 1.e-9)), -2., 2.)

    # A rough seven-day local background rate is useful when the estimated
    # aftershock hazard is low. Fit its effect separately in each stratum.
    area = np.clip(col("radius") / 100., .02, 3.) ** 1.5
    bg = (nl + .5) * (7. / 730.) * area * local
    relative_bg = np.minimum(np.log1p(bg / h), 3.)
    local_tail = ratio(local, wide)
    regional_tail = ratio(wide, net)
    log_risk = np.clip(np.log(h) + 2.6 + level * np.log(10.), -3., 3.)
    et = ratio(hazard("et"), h)
    richness = np.clip((col("avgmag") - col("localavg")) * n / (n + 8.),
                       -.4, .4)

    # Coefficients have a common zero-centred ridge prior. Column scales
    # encode the relative prior uncertainty of log hazard adjustments.
    features = [
        .16, .095 * level, .065 * (level > 1.5),
        .065 * log_risk, .085 * et, .050 * ratio(hazard("p"), h),
        .12 * ratio(net, 10. ** (-1. - level)),
        .18 * regional_tail, .22 * local_tail,
        .040 * trend[0], .055 * trend[1], .080 * trend[2],
        .045 * ratio(nl + 2., nw / 9. + 2.),
        .030 * np.clip(np.log1p(nl) - 4., -4., 4.),
        .045 * np.log(area), .025 * np.log((col("depth").clip(0.) + 5.) / 20.),
        .045 * np.clip(np.log(n) - 1.5, -2., 4.),
        .28 * richness, .10 * (col("recent") / n - .25),
        .055 * np.clip(peak - seed, -2., 2.),
    ]
    for mask in (first, ~first):
        features.extend([
            .115 * mask, .060 * mask * level,
            .045 * mask * log_risk, .060 * mask * et,
            .115 * mask * relative_bg, .060 * mask * trend[2],
            .13 * mask * (local_tail + regional_tail),
            .070 * mask * np.minimum(np.abs(gap), 2.),
        ])
    features.append(.105 * (peak >= _CUT) * (seed < _CUT))
    for i in range(8):
        region = col("net") == i
        features.extend([.105 * region, .055 * region * level])
    x = np.stack([np.broadcast_to(f, h.shape) for f in features], axis=2)
    return base, x


def _fit(train, y):
    base, x = _design(train)
    reached = np.asarray(y)[:, None] >= _CUT
    # Descend from the top band until the first occupied band. A maximum
    # there tells us nothing about occupancy in any lower band.
    risk = np.ones_like(reached)
    risk[:, :-1] = ~reached[:, 1:]
    event = reached[risk]
    x, base = x[risk], base[risk]

    # Diagonal Fisher scaling for fitting. Extra shrinkage accommodates
    # repeated observations of the same sequence in overlapping windows.
    penalty = 2.5
    info = base ** 2 / np.expm1(base)
    scale = (penalty + np.einsum("ij,i,ij->j", x, info, x)) ** -.5

    def objective(u):
        beta = u * scale
        h = base * np.exp(np.einsum("ij,j->i", x, beta))
        p = -np.expm1(-h[event])
        loss = h[~event].sum() - np.log(p).sum()
        loss += .5 * penalty * np.sum(beta * beta)
        score = h.copy()
        score[event] *= 1. - 1. / p
        grad = np.einsum("ij,i->j", x, score) + penalty * beta
        return loss, grad * scale

    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                   options={"maxiter": 36, "ftol": 1.e-10})
    return fit.x * scale


def predict(train, y, test):
    beta = _fit(train, y)
    base, x = _design(test)
    bands = base * np.exp(np.einsum("ijk,k->ij", x, beta))
    total = np.cumsum(bands[:, ::-1], axis=1)[:, ::-1]
    return np.clip(-np.expm1(-total), 1.e-12, 1. - 1.e-12)
