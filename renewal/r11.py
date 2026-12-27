"""Pooled exceedance logits with a random Fourier approximation to spatial
and activity Gaussian processes. Feature scales encode prior coefficient SDs.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def predict(train, y, test):
    rng = np.random.default_rng(311)
    n = len(train)

    def col(key):
        return np.nan_to_num(np.concatenate([np.asarray(t[key], float) for t in (train, test)]))

    def logs(keys):
        return [np.log1p(np.maximum(col(k), 0)) for k in keys.split()]

    cuts = np.array([3.95, 4.95, 5.95])
    target = np.asarray(y)[:, None] >= cuts
    prior = np.column_stack([col(k) for k in ('p4', 'p5', 'p6')])
    offset = np.log(-np.log1p(-np.clip(prior, 1e-8, 1 - 1e-12)))
    m = col('mag') - 4
    lat, lon = np.radians([col('lat'), col('lon')])
    sphere = np.c_[np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)]
    u, v, w, r, s, t = logs('n3 n4 n5 inc3 inc4 inc5')
    age, start, lag, depth, radius = logs('age start lag depth radius')
    hist = np.column_stack([col(k) for k in ('n4', 'n5', 'n6')])
    small = np.log1p(np.maximum(col('n3') - col('n4'), 0))
    share = col('n4') / np.maximum(col('n3'), 1)
    lin = [m, np.maximum(m, 0), depth/2, radius, u, v, w, small, share,
           r, s, t, age, start-age, lag, lag > 0, offset[:, 0], col('depth')/300]
    activity = [m/2, u/2, v/2, r/2, s/2, share, depth/4]
    if 'recent' in train:
        recent, six, energy = logs('recent last6 energy')
        gap = np.log1p(8 * np.maximum(col('age') - col('last'), 0))
        peak, avg = col('maxmag') - 4, col('avgmag') - 4
        lin.extend([recent, six, energy, gap, peak, avg, np.maximum(peak-m, 0),
                    col('radial'), col('outer'), np.log1p(8*col('recent'))])
        activity.extend([gap/2, peak/2, avg/2, col('radial')])
    else:
        lin.extend([np.log1p(np.maximum(col('start') - col('age'), 0)), r > 0, s > 0])
        activity.extend([age/2, lag/2, start-age])

    def fourier(a, size, sd):
        angles = a @ rng.normal(size=(a.shape[1], size))
        return sd*np.sqrt(2/size)*np.cos(angles + rng.uniform(0, 2*np.pi, size))

    state = np.column_stack(activity)
    features = np.column_stack([3*np.ones_like(m), 0.5*np.column_stack(lin),
                                fourier(sphere/.16, 28, .35),
                                fourier(np.c_[sphere/.32, m/2, u/2, share], 28, .33),
                                fourier(state, 44, .45)])
    # Share crossing effects and allow small changes in slope at higher cuts.
    common = np.stack([.22*(m[:, None]+4 >= cuts), .25*(hist > 0),
                       .15*np.log1p(hist), .45*np.logaddexp(0, offset)], axis=2)
    delta = np.column_stack([.4*np.ones_like(m), .12*m, .08*u, .1*v, .1*s, .16*share])
    extra = np.concatenate([common, delta[:, None, :]*(cuts[None, :, None] > 4),
                            .65*delta[:, None, :]*(cuts[None, :, None] > 5)], axis=2)
    x, z = features[:n], extra[:n]
    d = x.shape[1]
    flat = z.reshape(-1, z.shape[2])

    def logits(a, b, base, coef):
        return base + (a @ coef[:d])[:, None] + b @ coef[d:]

    # Whiten parameters once using the prior Fisher information plus ridge.
    p = expit(offset[:n])
    weight = p*(1-p)
    h = x.T @ (x * weight.sum(1)[:, None])
    cross = x.T @ np.einsum('ij,ijk->ik', weight, z)
    h2 = flat.T @ (flat * weight.reshape(-1, 1))
    fisher = np.block([[h, cross], [cross.T, h2]])
    transform = np.linalg.inv(np.linalg.cholesky(fisher + np.eye(len(fisher)))).T

    def objective(theta):
        coef = transform @ theta
        eta = logits(x, z, offset[:n], coef)
        error = expit(eta) - target
        loss = np.logaddexp(0, np.where(target, -eta, eta)).sum() + .5*(coef @ coef)
        grad = coef + np.r_[x.T @ error.sum(1), flat.T @ error.ravel()]
        return loss, transform.T @ grad

    fit = minimize(objective, np.zeros(len(fisher)), jac=True, method='L-BFGS-B',
                   options={'maxiter': 32, 'ftol': 1e-8})
    pred = expit(logits(features[n:], extra[n:], offset[n:], transform @ fit.x))
    return np.clip(np.minimum.accumulate(pred, axis=1), 1e-9, 1 - 1e-9)
