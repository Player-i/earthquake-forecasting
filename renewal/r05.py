"""Weather-style beta calibration with peer ranks and regional random effects.

Calibrate occurrence at M4. Share a continuation model across half-magnitude
steps to estimate the upper tail even where individual crossings are rare.
"""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import expit, logit, ndtri


def _rank(value, group, n):
    """Normal scores against training peers, with midranks for tied counts."""
    out = np.zeros(len(value))
    for g in np.unique(group[:n]):
        ref = np.sort(value[:n][group[:n] == g])
        mask = group == g
        x = value[mask]
        mid = (ref.searchsorted(x) + ref.searchsorted(x, 'right')) * .5
        out[mask] = ndtri((mid + 3) / (len(ref) + 6))
    return out


def _fit(base, features, regions, scales, y):
    """Logistic ridge on a log-odds offset. Feature scales set prior SDs."""
    n = len(y)
    if not n:
        return expit(base)
    x = np.column_stack(features)
    a = x[:n]
    d = a.shape[1]
    # Precondition each block by its curvature at the prior.
    p = expit(base[:n])
    w = p * (1 - p)
    chol = np.linalg.cholesky(np.eye(d) + (a.T * w) @ a)
    blocks = []
    size = d
    for g, sd in zip(regions, scales):
        keys, idx = np.unique(g[:n], return_inverse=True)
        sl = slice(size, size + len(keys))
        size += len(keys)
        scale = sd / np.sqrt(1 + sd**2 * np.bincount(idx, w))
        j = np.searchsorted(keys, g[n:])
        j = np.where(keys[j.clip(max=len(keys)-1)] == g[n:], j, len(keys))
        blocks.append((sl, idx, scale, j, sd))

    def objective(v):
        b = solve_triangular(chol.T, v[:d])
        z = base[:n] + a @ b
        loss = .5 * (b @ b)
        for sl, idx, scale, _, sd in blocks:
            effect = v[sl] * scale
            z += effect[idx]
            loss += .5 * np.sum((effect / sd)**2)
        residual = expit(z) - y
        grad = np.empty_like(v)
        grad[:d] = solve_triangular(chol, a.T @ residual + b, lower=True)
        for sl, idx, scale, _, sd in blocks:
            grad[sl] = scale * (np.bincount(idx, residual) + v[sl] * scale / sd**2)
        return loss + np.logaddexp(0, z).sum() - z @ y, grad

    v = minimize(objective, np.zeros(size), jac=True, method='L-BFGS-B',
                 options={'maxiter': 42, 'ftol': 1e-10}).x
    z = base[n:] + x[n:] @ solve_triangular(chol.T, v[:d])
    for sl, _, scale, j, _ in blocks:
        z += np.r_[v[sl] * scale, 0.][j]
    return expit(z)


def predict(train, y, test):
    n = len(train)
    y = np.asarray(y, float).ravel()

    def col(name):
        return np.nan_to_num(np.r_[np.asarray(train[name], float),
                                   np.asarray(test[name], float)])

    early = 'recent' in train
    mag, age, start, lag = map(col, ('mag', 'age', 'start', 'lag'))
    n3, n4, n5, n6 = map(col, ('n3', 'n4', 'n5', 'n6'))
    inc3, inc4, inc5 = map(col, ('inc3', 'inc4', 'inc5'))
    lat, lon = col('lat'), col('lon')
    regions = [np.floor((lat + 90) / width) * 1000 +
               np.floor(((lon + width / 2) % 360) / width) for width in (18, 4)]
    peer = 2 * np.floor((mag + .05) * 2) + (age > 22)
    log = np.log1p
    dep = log(np.maximum(0, col('depth')) / 25)
    frac = lag / np.maximum(1, age)
    trend3 = log(inc3) - log(n3 * frac)
    trend4 = log(inc4) - log(n4 * frac)
    small = log(np.maximum(0, n3 - n4))
    one = np.ones_like(mag)
    p4, p5, p6 = [np.clip(col(k), 1e-8, .99999) for k in ('p4', 'p5', 'p6')]
    feats = [2 * one, .65 * np.log(p4 / .1), -.55 * np.log1p(-p4),
             .45 * (mag-4), .35 * (mag < 3.95), .3 * np.maximum(0, mag-5),
             .35 * dep, .4 * small, .6 * log(n4), .35 * (n4 > 0),
             .32 * log(n5), .22 * log(n6), .6 * trend3, .65 * trend4,
             .3 * (inc3 > 0), .3 * (inc4 > 0), .28 * log(inc5),
             .35 * _rank(n3, peer, n), .25 * _rank(p4, peer, n),
             .3 * _rank(inc3, peer, n), .16 * small * (n4 == 0)]
    if early:
        peak = col('maxmag')
        feats += [.75 * col('last'), .5 * log(col('recent')),
                  .32 * log(col('last6')), .45 * (peak-4),
                  .35 * np.maximum(0, peak-mag), .3 * (peak > mag),
                  .5 * (col('avgmag')-3.5), .6 * col('radial'),
                  .5 * col('outer'), .4 * (log(col('energy'))-log(n4))]
    else:
        feats += [.6 * np.log(age / 20), .6 * log(np.maximum(0, start-age)),
                  .35 * (lag > 0), .3 * log(lag), .22 * log(n4) * (lag == 0)]
    occ = _fit(logit(p4), feats, regions, (.36, .43) if early else (.25, .27),
               (y >= 3.95).astype(float))

    # Interpolate cumulative hazards on a log scale for half steps.
    a, b, c = -np.log1p(-np.vstack([p4, p5, p6]))
    surv = -np.expm1(-np.array([a, np.sqrt(a*b), b, np.sqrt(b*c), c]))
    cuts = np.arange(4., 6., .5)
    i, j = np.nonzero(y[:, None] >= cuts - .05)
    target = (y[i] >= cuts[j] + .5 - .05).astype(float)
    i = np.r_[i, np.repeat(np.arange(n, len(mag)), 4)]
    j = np.r_[j, np.tile(np.arange(4), len(test))]
    prior = logit(np.clip(surv[j+1, i] / surv[j, i], .01, .995))
    gap = mag[i] - (cuts[j] + .5)
    tail = [.48 * one[i], .38 * (prior + .75), .14 * j, .14 * (j % 2),
            .19 * gap, .17 * (gap >= -.05), .15 * dep[i],
            .13 * small[i], .2 * log(n4[i]), .21 * log(n5[i]),
            .15 * log(n6[i]), .15 * trend3[i], .21 * trend4[i]]
    if early:
        tail += [.2 * (peak[i] - cuts[j]), .18 * (peak[i] > mag[i]),
                 .24 * (col('avgmag')[i]-3.5), .17 * log(col('recent')[i])]
    else:
        tail += [.2 * np.log(age[i] / 20), .2 * log(inc5[i])]
    step = _fit(prior, tail, [g[i] for g in regions], (.14, .12), target)
    result = np.column_stack([occ, occ[:, None] * step.reshape(-1, 4).cumprod(1)[:, 1::2]])
    return np.clip(result, 1e-10, 1-1e-9)
