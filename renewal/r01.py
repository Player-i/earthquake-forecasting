"""Weekly reliability model with exponential frailty and pooled magnitude effects.

Integrating exp(-frailty * hazard) over unit-mean exponential frailty gives
failure odds equal to hazard. Fit its log with a penalized composite likelihood.
"""
import numpy as np
from scipy import sparse
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import expit


def _geography(lat, lon, counts, above, n):
    # Cartesian bins avoid the longitude seam. Two shifted grids per scale
    # smooth boundaries. Cap the influence of prolific single sequences.
    lat, lon = np.radians(lat), np.radians(lon)
    xyz = 6371 * np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon),
                          np.sin(lat)]).T
    w = np.minimum(counts[:n], 5.)
    v = w * above[:n] / counts[:n]
    frac = (v.sum() + 2.) / (w.sum() + 10.)
    blocks = []
    for scale, strength, std in [(850., 28., .20), (150., 18., .26)]:
        smoothed = 0.
        for shift in [.0, .5]:
            a, b, c = np.floor(xyz / scale + shift).astype(int).T
            keys = (a * 256 + b) * 256 + c
            known = np.unique(keys[:n])
            j = np.minimum(np.searchsorted(known, keys), len(known)-1)
            j[keys != known[j]] = len(known)
            size = len(known)+1
            trials = np.bincount(j[:n], w, minlength=size)[j]
            successes = np.bincount(j[:n], v, minlength=size)[j]
            smoothed += .5 * (successes + strength * frac)/(trials + strength)
            blocks.append(sparse.csr_matrix((np.full(len(j), std),
                          (np.arange(len(j)), j)), shape=(len(j), size)))
        frac = smoothed
    return np.clip(frac, .04, .99), sparse.hstack(blocks, format='csr')


def _exposure(day):
    # Integrated modified Omori rate, c=0.08 day, p=1.1.
    return -np.expm1(-.1 * np.log1p(np.maximum(day, 0.)/.08))


def predict(train, y, test):
    n = len(train)
    def col(key):
        return np.nan_to_num(np.concatenate((np.asarray(train[key], float),
                                             np.asarray(test[key], float))))

    a = np.maximum(.01, col('age'))
    s, lag = col('start'), col('lag')
    m, r = col('mag'), np.log(np.maximum(1., col('radius'))/20.)
    dep = np.log1p(np.maximum(0., col('depth'))/10.) - .7
    c3 = np.maximum(col('n3'), 1.)
    c4, c5, c6 = col('n4'), col('n5'), col('n6')
    f, space = _geography(col('lat'), col('lon'), c3, c4, n)
    exposure = _exposure(a)
    weekly = np.maximum(1e-9, _exposure(s+7.) - _exposure(s)) / exposure
    # Blend the supplied M4 prior with a count-based hazard corrected for
    # local M3 reporting completeness. Learn the blend on the log scale.
    mu = -np.log1p(-np.clip(col('p4'), 1e-10, 1.-1e-12))
    proxy = -100.*np.log1p(-np.clip(col('p6'), 0., 1.-1e-12))
    prior = np.log(np.where(mu > 15., np.maximum(mu, proxy), mu))
    count = np.log((c3 + .3)*weekly*f)
    baseline = .4*prior + .6*count
    base = baseline[:, None] - np.array([0., 0., 1., 2.])*np.log(10.)
    base[:, 0] -= np.log(f)

    def excess(inc, total, window):
        expected = total * (1. - _exposure(a-window)/exposure)
        return np.where(window > 0., np.log((inc+.5)/(expected+.5)), 0.)

    d3 = excess(col('inc3'), c3, lag)
    d4 = excess(col('inc4'), c4, lag)
    d5 = excess(col('inc5'), c5, lag)
    x, z = np.log(c3), np.log1p(c4)
    mark = np.log((c4+.5)/(f*c3+.5))
    large = np.log((c5+.3)/(.1*c4+.3))
    one = np.ones_like(a)
    arm = 'recent' in train
    age = np.log(a/20.) if not arm else np.zeros_like(a)
    time = np.log((s+.1)/(a+.1))
    loc = np.log(f/.25)
    seed = m-4.5
    hot = np.maximum(d3, 0.)
    fields = [2.*one, .55*(prior-count), .5*baseline, .32*np.maximum(baseline, 0.),
              .4*seed, .4*np.maximum(-seed-.5, 0.), .3*np.maximum(seed-.5, 0.),
              .3*np.maximum(seed-1.5, 0.), .25*r, .27*dep, .3*(dep>1.5),
              .45*x, .3*(c3==1), .25*np.maximum(x-2., 0.), .45*z,
              .35*(c4>0), .25*(c5>0), .24*np.log1p(c6), .15*(col('n7')>0),
              .4*loc, .28*f, .4*mark, .26*large, .10*loc*x, .10*loc*seed,
              .09*x*seed, .09*seed*dep, .09*dep*x, .1*loc*mark, .12*seed*mark,
              .65*d3, .36*hot, .4*d4, .23*d5, .13*d3*seed, .1*d3*x,
              .12*d3*loc, .1*d3*mark, .12*d4*seed, .14*d3*dep]
    # M3 is an auxiliary endpoint. Its reporting and mark dependence are
    # allowed to differ substantially from those of the main endpoints.
    low = [.95*one, .38*loc, .35*seed, .25*dep, .25*x, .3*z, .3*mark,
           .3*(c4>0), .32*d3, .25*d4, .25*baseline, .2*large]
    tail = [.5*one, .16*seed, .10*dep, .10*loc, .13*x, .15*z, .14*mark,
            .11*large, .10*(c4>0), .10*(c5>0), .12*d3, .10*d4, .13*baseline]
    if arm:
        last = np.clip(col('last'), 0., a)
        silence = np.log(.5 + c3 * (1. - _exposure(last)/exposure))
        delay = np.log1p(24.*(a-last))-3.
        short = excess(col('last6'), c3, .25)
        recent = np.log((col('recent')+.15)/(.15+.04*c3))
        peak = col('maxmag')-4.
        mean = col('avgmag')-3.5
        released = np.log1p(col('energy')) - .6*x
        larger = np.maximum(peak+4.-m, 0.)
        outer, radial = col('outer')-.5, col('radial')-.5
        fields += [.35*silence, .28*delay, .25*short, .34*recent, .13*delay*seed,
                   .09*short*x, .09*recent*mark, .4*peak, .35*mean, .3*released,
                   .37*larger, .2*(larger>0.), .18*np.maximum(peak-1., 0.),
                   .15*larger*d3, .14*peak*loc, .15*mean*x, .15*peak*seed,
                   .58*radial, .42*outer, .32*radial*seed, .25*radial*x,
                   .30*radial*loc, .28*radial*d3, .2*radial*peak]
        low += [.2*mean, .25*peak, .15*delay, .22*radial, .15*recent]
        tail += [.15*peak, .12*mean, .11*larger, .12*radial, .09*recent]
    else:
        missing = (lag<=0.)
        span = np.where(missing, 0., lag/a)
        fields += [.52*age, .52*time, .25*missing, .42*span, .14*x*age,
                   .14*seed*age, .18*d3*age, .24*d3*span, .13*d4*age,
                   .15*mark*age, .21*x*time, .22*time*d3, .13*missing*x,
                   .21*np.log1p(col('inc3')), .2*np.log1p(col('inc4'))]
        low += [.2*age, .2*missing, .24*time]
        tail += [.1*age, .1*time]
    X, L, T = [np.ascontiguousarray(np.column_stack(block))
               for block in (fields, low, tail)]
    u, v, h = np.cumsum([X.shape[1], L.shape[1], T.shape[1]])
    weights = np.array([.3, 1., .95, .85])
    obs = np.asarray(y).reshape(-1, 1) >= np.array([2.95, 3.95, 4.95, 5.95])
    S = space[:n]
    # Whiten the dense effects by approximate information at the prior,
    # and diagonally scale the independent Gaussian geographic effects.
    info = np.eye(h+1)
    prob = expit(base[:n])
    w = weights * (prob*(1.-prob) + .005)
    for k, factor in enumerate([0., 0., 1., 2.]):
        design = np.column_stack((X[:n], L[:n]*(k==0), T[:n]*factor, one[:n]*(k==3)*.32))
        info += design.T @ (w[:, k, None]*design)
    chol = np.linalg.cholesky(info)
    scale = (1. + S.power(2).T @ w.sum(axis=1))**-.5

    def decode(b):
        return solve_triangular(chol, b[:h+1], trans='T', lower=True), scale*b[h+1:]

    def logits(d, g, rows, geo):
        eta = base[rows] + (X[rows]@d[:u] + geo@g)[:, None]
        eta[:, 0] += L[rows]@d[u:v]
        delta = T[rows]@d[v:h]
        eta[:, 2] += delta
        eta[:, 3] += 2.*delta + .32*d[h]
        return eta

    def objective(b):
        d, g = decode(b)
        eta = logits(d, g, slice(n), S)
        loss = (np.logaddexp(0., eta) - obs*eta).sum(axis=0)@weights
        res = (expit(eta) - obs)*weights
        total = res.sum(axis=1)
        dense = np.concatenate([X[:n].T@total, L[:n].T@res[:, 0],
                                T[:n].T@(res[:, 2]+2.*res[:, 3]), [.32*res[:, 3].sum()]])
        grad = np.concatenate([solve_triangular(chol, dense+d, lower=True),
                               scale*(S.T@total + g)])
        return loss + .5*(d@d + g@g), grad

    fit = minimize(objective, np.zeros(h+1+len(scale)), jac=True, method='L-BFGS-B',
                   options={'maxiter': 50, 'ftol': 1e-8})
    out = expit(logits(*decode(fit.x), slice(n, None), space[n:])[:, 1:])
    return np.minimum.accumulate(np.clip(out, 1e-10, 1.-1e-10), axis=1)
