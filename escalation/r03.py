"""Shared, regularized calibration of seven-day aftershock probabilities.

Use the thin M6 tail of the supplied Omori model to estimate log productivity,
and let its observed saturation at each threshold inform the odds correction.
A shared productivity regression pools all three Bernoulli tasks. The change
per unit magnitude has a smaller regression, with geometric magnitude-tail
estimates shrunk toward Gutenberg-Richter thinning. Gaussian priors on the
adjustments keep the forecast defined even for a training set with no M6s.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def _design(frame, full):
    def col(key, default=0.):
        a = frame[key].to_numpy(dtype=float, na_value=np.nan)
        return np.where(np.isfinite(a), a, default)

    n3, n4, n5, n6, n7 = [np.maximum(col("n%d" % m), 0.) for m in range(3, 8)]
    mag = col("mag", 5.5) - 5.5
    depth = np.log1p(np.maximum(col("depth"), 0.) / 30.)
    radius = np.log(np.maximum(col("radius", 50.), 1.) / 50.)
    age = np.maximum(col("age", 2.), .01)
    start = np.maximum(col("start", 2.), age)
    observed = np.log1p(age / .05)
    future = np.log1p(7. / (start + .05))
    exposure = np.log(future / observed)

    probs = np.column_stack([col("p%d" % m) for m in range(4, 7)])
    probs = np.clip(probs, 1.e-10, 1. - 1.e-10)
    rate = -100. * np.log1p(-probs[:, 2])
    rate = np.where(probs[:, 2] > 1.e-9, rate, -10. * np.log1p(-probs[:, 1]))
    prod = np.log(rate).clip(-10., 9.)

    # Each aftershock contributes one stop and one continuation for each
    # extra full magnitude. Priors Beta(2,18) and Beta(1,9) have mean 0.1.
    # The M4-based estimate is less sensitive to incomplete M3 reporting.
    tail4 = n5 + n6 + n7
    tail3 = n4 + tail4
    q3 = np.log(10. * (tail3 + 2.) / (tail3 + n3 + 20.))
    q4 = np.log(10. * (tail4 + 1.) / (tail4 + n4 + 10.))

    # Feature scales are prior standard deviations in log odds.
    common = [
        .38 * prod, .45 * mag, .25 * np.maximum(mag, 0.),
        .36 * depth, .32 * radius, .34 * exposure,
        .43 * np.log(n3 + 1.), .36 * np.log1p(n3 / 12.),
        .48 * np.log1p(n4), .33 * np.log1p(n5), .23 * np.log1p(n6),
        .28 * (n4 > 0), .32 * q3, .34 * q4,
    ]
    slope = [.10 * mag, .08 * prod, .10 * depth, .14 * q3, .21 * q4]

    if full:
        # Compare observed late activity with the fraction expected from
        # the integrated Omori curve. Half an event stabilizes small samples.
        def excess(late, total, since):
            frac = np.log((age + .05) / (np.minimum(age, since) + .05)) / observed
            return np.log((late + .5) / (frac * total + .5))

        day2 = np.maximum(n3 - col("d1"), 0.)
        day2_4 = np.maximum(n4 - col("d1_4"), 0.)
        last6 = np.maximum(col("last6"), 0.)
        last = np.clip(col("last") / age, 0., 1.)
        recent = np.maximum(col("recent"), 0.)
        maxmag = col("maxmag", 4.)
        avgmag = col("avgmag", 3.5)
        energy = np.log1p(np.maximum(col("energy"), 0.))
        radial = col("radial", .5)
        common.extend([
            .42 * excess(day2, n3, 1.), .32 * excess(day2_4, n4, 1.),
            .32 * excess(last6, n3, np.maximum(age - .25, 0.)),
            .38 * np.log1p(np.minimum(recent, 1.e6)), .55 * last,
            .32 * maxmag, .35 * np.maximum(maxmag - mag - 5.5, 0.),
            .38 * avgmag, .32 * energy, .76 * radial, .44 * col("outer", .5),
        ])
        slope.extend([.13 * avgmag, .09 * maxmag, .15 * radial])

    k = np.arange(3, dtype=float)[None, :]
    eta = prod[:, None] - np.log(10.) * k
    correction = np.clip(logit(probs) - eta, -1.5, 3.)
    # Dampen very confident starting odds, then learn the size of that
    # adjustment as well as a remaining nonlinear effect at high rates.
    offset = eta + .5 * correction + k * (.04 * q3 + .10 * q4)[:, None]
    crossed = np.column_stack([n4, n5, n6]) > 0
    extra = np.stack([
        np.full_like(eta, 1.5), np.broadcast_to(.34 * k, eta.shape),
        np.broadcast_to(.19 * (k == 2), eta.shape),
        .40 * correction, .29 * np.logaddexp(0., eta), .21 * crossed,
    ], axis=2)
    return np.column_stack(common), np.column_stack(slope), extra, offset


def predict(train, y, test):
    """Fit a penalized sum of threshold log losses and return nested risks."""
    full = "recent" in train
    a, b, c, base = _design(train, full)
    center_a = a.mean(axis=0) if len(train) else 0.
    center_b = b.mean(axis=0) if len(train) else 0.

    def stack(shared, slopes, extra):
        shared = np.repeat((shared - center_a)[:, None, :], 3, axis=1)
        varying = (slopes - center_b)[:, None, :] * np.arange(3)[None, :, None]
        x = np.concatenate([shared, varying, extra], axis=2)
        return x.reshape(-1, x.shape[-1])

    x = stack(a, b, c)
    base = base.ravel()
    target = np.asarray(y, dtype=float).ravel()
    # Diagonal preconditioning for the small, strongly correlated design.
    prior = expit(base)
    scale = np.sqrt(1. + np.einsum("ij,ij,i->j", x, x, prior * (1. - prior)))
    x /= scale

    def objective(w):
        z = base + np.einsum("ij,j->i", x, w)
        penalty = w / (scale * scale)
        loss = np.sum(np.logaddexp(0., z) - target * z) + .5 * np.dot(w, penalty)
        grad = np.einsum("i,ij->j", expit(z) - target, x) + penalty
        return loss, grad

    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                   options={"maxiter": 85, "ftol": 1.e-10})
    a, b, c, base = _design(test, full)
    update = np.einsum("ij,j->i", stack(a, b, c), fit.x / scale)
    risks = expit(base + update.reshape(-1, 3))
    return np.minimum.accumulate(np.clip(risks, 1.e-9, 1. - 1.e-9), axis=1)
