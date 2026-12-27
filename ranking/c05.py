"""Partial pooling of weekly occurrence and extreme-event odds."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def _features(frame):
    def f(k):
        return np.asarray(frame[k], dtype=float)

    def odds(k):
        return logit(np.clip(f(k), 1e-9, 1 - 1e-9))

    log = np.log1p
    n = f("n3")
    peak = np.maximum(f("mag"), f("maxmag"))
    idle = np.maximum(2 - f("last"), 0)
    fresh = np.exp(-4 * idle)
    prior = np.column_stack([odds(k) for k in ("r4", "r5", "r6")])
    z = prior[:, 0]

    # Allow the relationship between M4 risk and lower-event frequency
    # to vary with saturation, productivity and catalog completeness.
    controls = np.column_stack([
        z, np.abs(z + 2.5), odds("q4") - z, peak, f("mag"),
        log(n), log(f("n4")), f("avgmag"), log(f("recent")), log(8 * idle),
        log(f("depth")), log(f("radius")), log(f("core730")), log(f("core30")),
        np.log((1 + f("near4yr")) / (10 + f("near730"))),
        np.log((2 + f("wide4")) / (20 + f("wide3"))),
    ])

    # Renewal, migration and the local history of the last event.
    force = log(8 * f("stress"))
    step = f("meanStep")
    signals = np.column_stack([
        force, force * fresh, log(8 * f("historyStress")),
        log(f("oldMaxAge")), (f("rankMag") - .5) * f("near730") / (5 + f("near730")),
        log(step), np.log((1 + f("lastStep")) / (1 + step)),
        np.arcsinh(f("outward") / (1 + step)) * fresh, np.sqrt(f("axisRatio")),
        (f("ups") - f("downs")) / np.sqrt(n + 1), log(f("ups")) * f("upMean"),
        log(f("waitingCV")), log(n * n * f("minGap")),
        np.log((.03 + f("lastGap")) / (.03 + idle)) * (n > 1),
        log(n - f("d1")) - log(f("d1")),
    ])
    return prior, peak, controls, signals


def _scale(a, b):
    center = a.mean(axis=0)
    scale = np.maximum(a.std(axis=0), .05)
    return tuple(np.clip((x - center) / scale, -3, 3) for x in (a, b))


def predict(train, y, test):
    base, peak, c, x = _features(train)
    future, _, ct, xt = _features(test)
    if not len(train) or not len(test):
        return expit(future)
    c, ct = _scale(c, ct)
    x, xt = _scale(x, xt)

    # Transfer only variation beyond the existing risk and rate summaries.
    gram = np.einsum("ni,nj->ij", c, c)
    projection = np.linalg.solve(gram + 40 * np.eye(c.shape[1]),
                                 np.einsum("ni,nj->ij", c, x))
    x -= np.einsum("ni,ij->nj", c, projection)
    xt -= np.einsum("ni,ij->nj", ct, projection)

    # Training-only nuisance intercepts absorb regional differences.
    _, group = np.unique(np.asarray(train["net"]), return_inverse=True)
    g = np.eye(group.max() + 1)[group]
    low = np.column_stack([.5 * c, .9 * g])
    shared = .15 * x

    def upper(a, s):
        return np.column_stack([.08 * np.ones(len(a)), .05 * a[:, [0, 2, 3]],
                                .035 * s])

    high = np.column_stack([upper(c, x), .25 * g])
    high_test = upper(ct, xt)
    transfer = .32
    cuts = np.array([3.95, 4.95, 5.95])
    target = (np.asarray(y)[:, None] >= cuts).astype(float)
    weight = .3 + .7 * (peak[:, None] < cuts)

    # Fit one fractional response per week, averaging two related binary
    # outcomes. The lower task has its own baseline and feature slopes.
    activity = .5 * (np.asarray(y) >= 2.95) + .5 * (np.asarray(y) >= 3.45)
    offset = base[:, 0] + 1.5
    k = low.shape[1]
    j = k + shared.shape[1]

    def mv(a, b):
        return np.einsum("ij,j->i", a, b)

    def curvature(a, eta):
        p = expit(eta)
        return mv((a * a).T, p * (1 - p))

    # Diagonal rescaling for the Gaussian-prior logistic fit.
    diag = np.r_[curvature(low, offset), curvature(shared, offset),
                 curvature(high, base[:, 0])]
    scale = (1 + diag) ** -.5

    def objective(t):
        coef = scale * t
        pressure = mv(shared, coef[k:j])
        u = offset + mv(low, coef[:k]) + pressure
        shift = transfer * pressure + mv(high, coef[j:])
        v = base + shift[:, None]
        loss = .5 * np.sum(coef ** 2)
        loss += np.sum(np.logaddexp(0, u) - activity * u)
        loss += np.sum(weight * (np.logaddexp(0, v) - target * v))
        du = expit(u) - activity
        dv = (weight * (expit(v) - target)).sum(axis=1)
        grad = np.r_[mv(low.T, du), mv(shared.T, du + transfer * dv), mv(high.T, dv)]
        return loss, scale * (coef + grad)

    fit = minimize(objective, np.zeros_like(scale), jac=True, method="L-BFGS-B",
                   options={"maxiter": 45, "ftol": 1e-9})
    coef = fit.x * scale
    shift = transfer * mv(.15 * xt, coef[k:j])
    shift += mv(high_test, coef[j:j + high_test.shape[1]])
    result = expit(future + np.clip(shift, -.55, .55)[:, None])
    return np.minimum.accumulate(result, axis=1)
