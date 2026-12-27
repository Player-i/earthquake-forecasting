"""Pooled exceedance rates with radial migration and late peak effects."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def _features(frame):
    def col(name):
        return np.nan_to_num(frame[name].to_numpy(dtype=float))

    log = np.log1p
    net = (col("net")[:, None] == np.arange(5)).astype(float)
    seed, peak = col("mag") - 5, col("maxmag") - 3.5
    n, m = col("n3"), col("n4")
    size, large = log(n) - 1.5, log(m)
    radial, edge = col("radial") - .4, col("outer") - .4
    where = col("peakr") - col("radial")
    move, shift = col("dr"), col("drift")
    when, late = col("peakday") - .75, np.maximum(col("peakday") - 1.5, 0)
    recent = log(5 * col("recent"))
    day2 = log(n - col("d1"))
    depth = log(np.maximum(0, col("depth")) / 25)
    richness = col("avgmag") - 3.4
    # Prior log rate at M4, allowing for uncertainty in the weekly rate.
    prior = np.log(np.expm1(-np.log1p(-col("p4").clip(.0001, .999)) / 1.5))
    # Column scales are prior standard deviations for the rate corrections.
    x = np.column_stack([
        np.full_like(n, 2), .6 * (prior + 2), .7 * seed, .16 * seed**2,
        .4 * depth, .45 * log(col("radius") / 50), .55 * size, .5 * large,
        .25 * log(col("n35")), .25 * log(col("n45")), .25 * log(col("n5")),
        .4 * peak, .3 * np.maximum(peak - seed - 1.5, 0), .55 * richness,
        .3 * (col("minmag") - 3), .35 * col("sdmag"), .25 * log(col("energy")),
        .4 * recent, .25 * log(col("last6")), .45 * day2, .4 * log(m - col("d1_4")),
        .35 * col("first"), .35 * col("last"), .5 * col("conc"),
        .7 * radial, .4 * edge, .5 * where, .4 * move, .5 * abs(move),
        .18 * shift, .3 * when, .65 * late, .35 * when * peak, .55 * when * where,
        .4 * radial * size, .35 * move * recent, .3 * radial * (recent - size),
        .55 * net, .16 * net * size[:, None], .18 * net * large[:, None],
        .3 * net * radial[:, None], .12 * net * recent[:, None],
    ])
    # Positive spacing between cutoffs gives ordered probabilities by construction.
    b = np.column_stack([np.full_like(n, .45), .23 * net, .18 * seed, .15 * peak,
                         .12 * size, .12 * large, .2 * radial, .24 * richness,
                         .12 * (recent - day2), .12 * depth])
    return prior[:, None], x, b


def predict(train, y, test):
    prior, x, b = _features(train)
    k = np.arange(3.)
    target = (np.asarray(y)[:, None] >= 3.95 + k)
    seen = np.maximum(train.mag.to_numpy(), train.maxmag.to_numpy())
    weight = 1 + .4 * (seen[:, None] < 3.95 + k)
    split = x.shape[1]
    scale = np.sqrt(1 + np.r_[.13 * (x*x).sum(0), .04 * (b*b).sum(0)])

    def rates(params, base, design, slope):
        z = base + np.einsum('ij,j->i', design, params[:split])[:, None]
        gap = np.log(9.) + np.einsum('ij,j->i', slope, params[split:])
        z = z - np.logaddexp(0, gap[:, None]) * k
        h = 1.5 * np.logaddexp(0, z.clip(-50, 50))
        return -np.expm1(-h), h, z, gap

    def loss(u):
        w = u / scale
        p, h, z, gap = rates(w, prior, x, b)
        value = (weight * np.where(target, -np.log(p), h)).sum() + .5 * w.dot(w)
        g = 1.5 * weight * expit(z) * (1 - target / p)
        grad = np.r_[np.einsum('ij,i->j', x, g.sum(1)),
                     np.einsum('ij,i->j', b, -(g*k).sum(1) * expit(gap))]
        return value, (grad + w) / scale

    fit = minimize(loss, np.zeros_like(scale), method='L-BFGS-B', jac=True,
                   options={'maxiter': 65, 'ftol': 1e-8})
    return rates(fit.x / scale, *_features(test))[0].clip(1e-10, 1 - 1e-10)
