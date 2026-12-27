"""A mixture of a decaying sequence and a more productive continuation.

The next seven days share a latent regime across all three thresholds. In
the second regime the odds of exceeding each threshold increase. A later
shock rivaling the seed, or renewed activity late in the observation window,
raises the prior odds of this regime. The gate, the size of the increase,
and corrections to the supplied Omori odds are fitted together by penalized
composite Bernoulli likelihood. Most coefficients are shared so the sparse
M6 tail can borrow information from more frequent events.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def _design(frame, full):
    def value(name):
        return np.nan_to_num(frame[name].to_numpy(dtype=float),
                             nan=0., posinf=0., neginf=0.)

    mag = value("mag")
    n3, n4, n5, n6, n7 = (np.maximum(0., value("n%d" % k))
                           for k in range(3, 8))
    n3 = n3.clip(min=1.)
    age = value("age").clip(min=.02)
    start = np.maximum(age, value("start"))
    one = np.ones_like(mag)
    if full:
        largest = value("maxmag")
    else:
        # Conditional on the top occupied bin, take the median of the
        # maximum of its GR draws. The M7 bin is open at the top.
        occupied = [n7 > 0, n6 > 0, n5 > 0, n4 > 0]
        bin_id = np.select(occupied, [7., 6., 5., 4.], default=3.)
        count = np.select(occupied, [n7, n6, n5, n4], default=n3)
        largest = bin_id - .05 - np.log10(
            1. - np.where(bin_id == 7, 1., .9) * .5 ** (1. / count))

    current = np.maximum(mag, largest)
    lead = (largest - mag).clip(-2., 2.)
    rival = expit(4. * (lead + .35))
    overtook = np.maximum(lead, 0.)
    size = (mag - 5.5).clip(-2., 3.)
    depth = np.log1p(np.maximum(0., value("depth")) / 20.) - .6
    radius = np.log(np.maximum(1., value("radius")) / 50.).clip(-3., 3.)
    small = np.log(n3)
    large = np.log1p(n4)
    # Smoothed count contrasts measure local completeness / GR departures.
    rich4 = np.log((1. + n4) / (1. + .1 * n3))
    rich5 = np.log((1. + n5) / (1. + .1 * n4))
    excess = (largest - 3. - np.log10(n3)).clip(-2., 2.)

    # Feature scales set the prior standard deviations on log odds.
    common = [1.2 * one, .55 * size, .37 * np.maximum(size, 0.),
              .34 * depth, .44 * radius, .35 * np.log(age / 2.),
              .45 * np.log(start / age), .37 * small, .4 * large,
              .35 * (n4 > 0), .35 * rich4, .32 * rich5,
              .26 * np.log1p(n6), .25 * excess, .35 * rival,
              .4 * overtook, .3 * (n3 == 1)]
    gate = [.65 * one, .75 * rival, .55 * lead, .26 * small, .38 * rich4]
    gate0 = -2.7 + 1.9 * rival + .8 * overtook
    if full:
        # Stabilize timing contrasts in short, sparsely observed sequences.
        late = np.maximum(0., n3 - value("d1"))
        late4 = np.maximum(0., n4 - value("d1_4"))
        rebound = np.log((late + .6) / (.6 + .17 * n3)).clip(-3., 2.)
        rebound4 = np.log((late4 + .5) / (.5 + .17 * n4)).clip(-3., 2.)
        hot = np.log((.3 + value("recent")) / (.3 + .035 * n3)).clip(-3., 3.)
        last = (value("last") / age).clip(0., 1.) - .5
        common += [.38 * rebound, .33 * rebound4, .29 * hot, .49 * last,
                   .23 * np.log1p(value("last6")), .32 * (value("last6") > 0),
                   .5 * (value("avgmag") - 3.5).clip(-1., 2.),
                   .27 * (np.log1p(value("energy")) - large),
                   .8 * (value("radial") - .5), .41 * (value("outer") - .5)]
        gate0 = gate0 + .65 * rebound + .35 * hot
        gate += [.55 * rebound, .46 * hot, .46 * rebound4]

    # Threshold effects include whether a future event would set a new
    # sequence maximum, and how far beyond the maximum it would be.
    prior = np.column_stack([value("p%d" % k) for k in (4, 5, 6)])
    prior = prior.clip(1.e-9, 1. - 1.e-4)
    offset = np.log(prior) - np.log1p(-prior)
    level = np.arange(3.)[None, :] + np.zeros_like(prior)
    gap = level + 3.95 - current[:, None]
    unseen = np.column_stack([n4, n5, n6]) == 0
    relative = [.38 * level, .23 * (level == 2), .18 * level * size[:, None],
                .14 * level * rich4[:, None], .13 * level * rich5[:, None],
                .12 * level * large[:, None], .23 * unseen,
                .2 * (gap > 0), .26 * gap.clip(0., 2.),
                .25 * expit(-offset)]
    x = np.column_stack([np.repeat(np.column_stack(common), 3, axis=0),
                         np.stack(relative, axis=-1).reshape(-1, len(relative))])
    g = np.column_stack(gate)
    w = np.column_stack([np.repeat(.55 * one, 3), np.repeat(.46 * overtook, 3),
                         .33 * level.ravel(), .42 * gap.clip(0., 2.).ravel()])
    return x, g, w, offset.ravel() - .19, gate0


def _dot(x, b):
    return np.einsum("ij,j->i", x, b)


def _forward(design, b):
    x, g, w, offset, gate0 = design
    cut = x.shape[1]
    split = cut + g.shape[1]
    z = offset + _dot(x, b[:cut])
    q = np.repeat(expit(gate0 + _dot(g, b[cut:split])), 3)
    boost = 1.2 + _dot(w, b[split:])
    quiet = expit(z)
    active = expit(z + np.logaddexp(0., boost))
    prob = (1. - q) * quiet + q * active
    return prob.clip(1.e-12, 1. - 1.e-12), q, quiet, active, boost


def predict(train, y, test):
    full = "recent" in train
    design = _design(train, full)
    x, g, w, offset, _ = design
    target = np.asarray(y, dtype=float).reshape(-1)
    # Diagonal scaling makes the small ridge-regularized fit inexpensive.
    info = expit(offset) * expit(-offset)

    def curvature(a, weight):
        return np.einsum("ij,i,ij->j", a, weight, a)

    scale = 1. / np.sqrt(1. + np.concatenate([
        curvature(x, info), curvature(g, .05 * info.reshape(-1, 3).sum(1)),
        curvature(w, .08 * info)]))

    def objective(v):
        b = scale * v
        p, q, quiet, active, boost = _forward(design, b)
        loss = -np.sum(target * np.log(p) + (1. - target) * np.log1p(-p))
        error = (p - target) / (p * (1. - p))
        high = error * q * active * (1. - active)
        base = high + error * (1. - q) * quiet * (1. - quiet)
        mixing = error * q * (1. - q) * (active - quiet)
        grad = np.concatenate([_dot(x.T, base),
                               _dot(g.T, mixing.reshape(-1, 3).sum(1)),
                               _dot(w.T, high * expit(boost))])
        return loss + .5 * (b @ b), scale * (grad + b)

    fit = minimize(objective, np.zeros_like(scale), jac=True, method="L-BFGS-B",
                   options={"maxiter": 56, "ftol": 2.e-8})
    pred = _forward(_design(test, full), scale * fit.x)[0].reshape(-1, 3)
    return np.minimum.accumulate(pred.clip(1.e-9, 1. - 1.e-9), axis=1)
