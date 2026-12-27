"""Penalized continuation model with a shared Gutenberg–Richter slope."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def _features(df):
    def cols(names):
        return (df[name].to_numpy(dtype=float) for name in names.split())

    n, m, h, big, huge = cols("n3 n35 n4 n45 n5")
    seed, peak, avg, low, sd, energy = cols("mag maxmag avgmag minmag sdmag energy")
    day1, day14, end, recent, first, last, t = cols("d1 d1_4 last6 recent first last peakday")
    radial, outer, pr, dr, drift, conc = cols("radial outer peakr dr drift conc")
    prior, depth, radius, net = cols("p4 depth radius net")
    network = (net[:, None] == np.arange(10)).astype(float)
    prior = np.clip(prior, .001, .995)
    odds = np.log(prior / (1 - prior))
    count = np.log((n + .5) / 3)
    base = .5 * (odds + count - np.log(4))

    # Fraction of distinct pairs in the same six-hour bin, shrunk for small n.
    cluster = (n * conc - 1) / (n + 1)
    late = n - day1
    growth = np.log((1 + late) / (1 + day1))
    surge = np.log((.5 + end) / (.5 + (late - end) / 3))
    gap = np.log1p(24 * np.maximum(0, 2 - last)) - 2
    onset = np.log1p(48 * first) - 2
    size, top = seed - 5, peak - 4
    excess = (avg - 3.4) * n / (n + 3)
    strong = np.log((h + 1) / (.1 * n + 1))
    deep = np.log1p(np.maximum(depth, 0) / 15) - 1

    # Scales encode prior standard deviations on the log odds scale.
    activity = np.column_stack([
        np.ones_like(n), .35 * (odds + 1), .5 * count, .35 * np.log1p(h),
        .4 * size, .3 * np.maximum(0, size - .5), .25 * deep,
        .3 * np.log1p(radius / 30), .2 * onset, .22 * gap, .3 * (last - 1),
        .25 * growth, .2 * surge, .35 * np.log1p(recent), .3 * np.log1p(late),
        .25 * np.log1p(h - day14), .55 * cluster, .5 * cluster * (last - 1),
        .25 * (t - 1), .25 * top * t, .35 * top, .3 * np.maximum(peak - seed, 0),
        .2 * drift, .25 * np.log1p(energy), .3 * strong,
        .35 * np.log((m + 1) / (.316 * n + 1)), .25 * np.log1p(big),
        .2 * np.log1p(huge), .65 * excess, .4 * (low - 3), .45 * sd,
        .65 * (radial - .5), .4 * (outer - .5), .4 * (pr - .5), .3 * dr,
        .45 * network, .17 * network * count[:, None], .17 * network * size[:, None],
        .15 * network * strong[:, None],
    ])
    slope = np.column_stack([
        .3 * np.ones_like(n), .16 * network, .12 * size, .1 * deep,
        .09 * count, .12 * top, .15 * strong, .4 * excess, .2 * (low - 3),
        .07 * drift, .07 * growth, .09 * (t - 1), .12 * (radial - .5),
    ])
    return base, activity, slope


def predict(train, y, test):
    base, x, w = _features(train)
    k = x.shape[1]
    y4, y5, y6 = (np.asarray(y) >= limit for limit in (3.95, 4.95, 5.95))
    softplus = lambda a: np.logaddexp(0., a)

    def scores(b, base, x, w):
        z = base + np.einsum("ij,j->i", x, b[:k])
        a = np.log(9.) - np.einsum("ij,j->i", w, b[k:-1])
        return z, a, z - softplus(a)

    def objective(b):
        z, a, z5 = scores(b, base, x, w)
        # Conditional logits for the next crossing under geometric counts.
        c5, c6 = softplus(z) - a, softplus(z5) - a + .18 * b[-1]
        loss = (.5 * (b @ b) + np.sum(softplus(z) - y4 * z)
                + np.sum(y4 * softplus(c5) - y5 * c5)
                + np.sum(y5 * softplus(c6) - y6 * c6))
        r5 = y4 * expit(c5) - y5
        r6 = y5 * expit(c6) - y6
        via5 = r6 * expit(z5)
        dz = expit(z) * (1 + r5) - y4 + via5
        ds = r5 + r6 + via5 * expit(a)
        grad = np.r_[np.einsum("ij,i->j", x, dz),
                     np.einsum("ij,i->j", w, ds), .18 * r6.sum()]
        return loss, grad + b

    fit = minimize(objective, np.zeros(k + w.shape[1] + 1), jac=True,
                   method="L-BFGS-B", options={"maxiter": 90, "ftol": 1e-9})
    z, a, z5 = scores(fit.x, *_features(test))
    z6 = z5 - softplus(a - .18 * fit.x[-1])
    return np.clip(expit(np.column_stack([z, z5, z6])), 1e-9, 1 - 1e-9)
