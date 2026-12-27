"""Pooled hazard correction using quiet weeks to infer gamma frailty."""

import numpy as np


def _frailty(mean, quiet):
    # For NB counts, a = -log P(0), mean/a = expm1(v*a)/(v*a).
    # Solve for v*a in log space, discounting both occupancy extremes.
    a = -np.log((104 * quiet + .5) / 105)
    ratio = np.maximum(mean / a, 1.)
    u = 2 * np.log(ratio)
    for _ in range(4):
        u = np.log1p(ratio * u)
    info = 104 * quiet * (1 - quiet)
    return info / (info + 6) * np.log(np.clip(u / a, .15, 30))


def _design(frame):
    def x(name):
        return frame[name].to_numpy(dtype=float)

    mean = x("core730") / 104
    v = np.exp(.70 * _frailty(mean, x("coreQuiet"))
               + .30 * _frailty(x("local3") / 104, x("locQuiet")))
    # Typical background hazard and a posterior mean after one recent week.
    rate4 = (x("core4yr") + 2) / (x("core730") + 20)
    background = np.log1p(v * mean * rate4) / v
    pre = np.log1p(v * x("core7")) - np.log1p(v * mean)
    loss = np.log1p(mean) - np.log1p(np.log1p(v * mean) / v)

    # Under a common productivity, day one updates the gamma prior.
    # Day two has roughly .194 times day one's Omori exposure.
    expected = .194 * (x("d1") + 1 / v) + mean / 7
    change = np.log((x("n3") - x("d1") + .5) / (expected + .5))
    peak = np.maximum(x("mag"), x("maxmag"))
    cutoff = np.array([3.95, 4.95, 5.95])
    first = peak[:, None] < cutoff
    r = np.column_stack([x("r4"), x("r5"), x("r6")])
    h = -np.log1p(-np.clip(r, 1e-10, 1 - 1e-9))
    base = h[:, 0]
    z = np.minimum(v * base, 5.)
    compression = np.log(np.log1p(z) / z)
    # Hold M4 occurrence fixed, infer its NB mean, then thin to M5/M6.
    thin = h / base[:, None]
    uplift = np.log(np.log1p(thin * np.expm1(z[:, None])) / (thin * z[:, None]))

    shared = np.column_stack([
        np.full(len(frame), .025),
        .025 * np.clip(np.log(base / .1), -2, 2),
        .12 * compression,
        .08 * np.minimum(np.log1p(background / base), 1.8),
        .06 * np.minimum(loss, 2),
        .04 * np.clip(pre, -2, 2),
        .05 * np.clip(change, -2, 0),
        .06 * np.clip(change, 0, 2),
        .035 * np.clip(change * np.log(v), -3, 3),
    ])
    design = np.repeat(shared, 3, axis=0)
    design = np.column_stack((design, .04 * first.ravel(),
                              .12 * uplift.ravel(), .05 * (thin.ravel() < .5)))
    return h, design, first


def predict(train, y, test):
    h, X, first = _design(train)
    target = (np.asarray(y)[:, None] >= [3.95, 4.95, 5.95]).ravel()
    focus = np.where(first.ravel(), 1., .4)
    group = np.repeat(np.unique(train["net"], return_inverse=True)[1], 3)
    beta = np.zeros(X.shape[1])
    # Fisher scoring with ridge priors. Profile out regional offsets
    # during fitting only so that between-network differences carry less weight.
    for _ in range(4):
        eta = np.einsum("ij,j->i", X, beta).clip(-.6, .6)
        hazard = h.ravel() * np.exp(eta)
        p = -np.expm1(-hazard)
        w = focus * hazard**2 * np.exp(-hazard) / p
        rhs = focus * (target - p) * hazard / p + w * eta
        totals = np.bincount(group, weights=w) + 40
        cross = np.array([np.bincount(group, weights=w * col) for col in X.T])
        gram = np.einsum("ij,ik->jk", X, X * w[:, None]) + np.eye(len(beta))
        score = np.einsum("ij,i->j", X, rhs)
        gram -= (cross / totals) @ cross.T
        score -= cross @ (np.bincount(group, weights=rhs) / totals)
        beta = np.linalg.solve(gram, score)

    h, X, _ = _design(test)
    delta = np.einsum("ij,j->i", X, beta).reshape(h.shape)
    p = -np.expm1(-h * np.exp(.4 * np.tanh(delta / .4)))
    return np.minimum.accumulate(p.clip(1e-10, 1 - 1e-9), axis=1)
