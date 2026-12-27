"""Regional reporting, recent triggering and partially pooled exceedance odds."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits


def predict(train, y, test):
    # Give large sequences bounded influence on each network's reporting ratio.
    n = train.n3.to_numpy(float)
    net = train.net.to_numpy(int)
    w = 10 / (10 + n)
    counts = lambda v: np.bincount(net, weights=w * v, minlength=5)
    ratio = (counts(train.n4) + 15) / (counts(n) + 100)
    levels = np.arange(3, 7)

    def design(d):
        log = np.log1p
        reg = np.eye(5)[d.net.to_numpy(int)]
        a = d.n3
        second = a - d.d1
        m = d.mag - 5
        peak = d.maxmag - 4
        # Blend seed productivity with counts above three completeness cutoffs.
        r = ratio[d.net.to_numpy(int)]
        prior = .14 * 10 ** (.78 * m)
        obs = .55 * r * a + .25 * np.sqrt(r) * d.n35 + .2 * d.n4
        burden = np.log(.35 * obs + .25 * prior)
        # Late, energetic offspring imply continued triggering into the forecast.
        trigger = log(d.energy + .6 * 10 ** (.7 * peak) / (.2 + 2 - d.peakday))
        late = log(second) - log(.2 * a)
        slope = (d.n35 - np.sqrt(r) * a) / (a + 5)
        quality = np.c_[d.avgmag - 3.4, d.minmag - 3, d.sdmag, slope]
        geometry = np.c_[d.radial, d.outer, d.peakr, d.dr, log(d.radius),
                         log(np.maximum(d.depth, 0) / 10), (d.depth > 60)]
        pace = np.c_[late, log(d.recent * 3), log(d.last6),
                     log(d.n4 - d.d1_4), d["last"], d["first"], d.peakday,
                     d.conc, d.drift, (d.peakday - 1) * peak]
        size = np.c_[m, np.maximum(m, 0), peak, np.maximum(peak, 0),
                     np.maximum(peak - m - 1, 0), log(a), log(d.n35),
                     log(d.n4), log(d.n45), log(d.n5), trigger,
                     -np.log1p(-np.minimum(d.p4, .99999)), log(prior / obs)]
        x = np.c_[size, pace, quality, geometry, reg * np.asarray(m)[:, None],
                  reg * log(a.to_numpy())[:, None], reg * quality[:, :1]]
        # The reporting floor varies much more between regions than the upper tail.
        z = np.c_[burden, m, peak, trigger, late, quality, geometry[:, [0, 4, 5]]]
        offset = np.asarray(burden)[:, None] - np.log(10) * (levels - 4)
        return x, z, reg, offset

    x, z, reg, base = design(train)
    xt, zt, rt, bt = design(test)

    def scale(v, u):
        mu, sd = v.mean(0), v.std(0).clip(.25)
        return [(np.clip((q - mu) / sd, -5, 5)) for q in (v, u)]

    x, xt = scale(x, xt)
    z, zt = scale(z, zt)
    x, xt = [np.c_[v * .25, g * .55] for v, g in ((x, reg), (xt, rt))]
    z, zt = [np.c_[np.ones(len(v)) * .65, v * .105, g * .24]
             for v, g in ((z, reg), (zt, rt))]
    target = np.asarray(y)[:, None] >= levels - .05
    weights = np.where(np.maximum(train.mag.to_numpy(), train.maxmag.to_numpy())[:, None]
                       >= levels - .05, .65, 1.)
    weights[:, 0] = .32
    shrink = np.array([3., 1., 1., 1.])

    def unpack(b):
        return b[:x.shape[1]], b[x.shape[1]:].reshape(-1, 4)

    def objective(b):
        common, adjustments = unpack(b)
        logits = base + (x @ common)[:, None] + (z @ adjustments) * shrink
        loss = np.sum(weights * (np.logaddexp(0, logits) - target * logits))
        err = weights * (expit(logits) - target)
        grad = np.r_[x.T @ err.sum(1), (z.T @ (err * shrink)).ravel()]
        return loss + .5 * b @ b, grad + b

    with threadpool_limits(limits=1):
        fit = minimize(objective, np.zeros(x.shape[1] + 4 * z.shape[1]),
                       jac=True, method='L-BFGS-B', options={'maxiter': 100})
        common, adjustments = unpack(fit.x)
        p = expit(bt + (xt @ common)[:, None] + (zt @ adjustments) * shrink)
    return np.minimum.accumulate(p[:, 1:], axis=1).clip(1e-8, 1 - 1e-8)
