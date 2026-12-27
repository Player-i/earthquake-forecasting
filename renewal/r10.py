"""Discount past counts at two clearance rates and compare with Omori decay.
Fit weekly M4 risk, then a shared model for each further magnitude crossing.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expi, expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier


def _adjust(x, prior, rows, target, penalty):
    """Shrink logistic corrections towards the supplied odds, even for zero hits."""
    center = x[rows].mean(axis=0)
    scale = np.maximum(x[rows].std(axis=0), .25)
    z = np.column_stack([np.ones(len(x)), np.clip((x - center) / scale, -5, 5)])
    offset = logit(np.clip(prior, 1e-6, 1 - 1e-6))
    a, b = z[rows], offset[rows]
    ridge = np.full(z.shape[1], float(penalty))
    ridge[0] = 2.

    def objective(w):
        u = a @ w + b
        loss = np.logaddexp(0., u).sum() - target @ u
        return loss + .5 * (ridge * w) @ w, a.T @ (expit(u) - target) + ridge * w

    fit = minimize(objective, np.zeros(len(ridge)), jac=True, method="L-BFGS-B",
                   options={"maxiter": 55})
    return expit(offset + z @ fit.x)


def predict(train, y, test):
    n = len(train)
    if not len(test):
        return np.empty((0, 3))

    def col(name):
        return np.nan_to_num(np.concatenate([np.asarray(d[name], float)
                                             for d in (train, test)]))

    m, age, start, lag = map(col, ("mag", "age", "start", "lag"))
    n3, n4, n5, n6 = map(col, ("n3", "n4", "n5", "n6"))
    p4, p5, p6 = map(col, ("p4", "p5", "p6"))
    early = "recent" in train
    log = np.log1p
    c = .05
    exposure, future = log(age / c), log(7 / (start + c))
    gap = np.maximum(0., start - age)
    x = [m, np.maximum(0., m - 5), log(col("radius")), log(np.maximum(0., col("depth"))),
         log(age), log(gap), lag / age, lag > 0, log(n3), log(n4), log(n5), log(n6),
         log(n3) - log(10 * n4), np.log((n3 + .5) * future / exposure),
         logit(np.clip(p4, 1e-6, 1 - 1e-6)), n4 > 0, m >= 3.95]

    # Integrate the exponential memory kernel against the Omori intensity.
    # Within each reported interval, allocate counts according to that intensity.
    edge = np.maximum(0., age - lag)
    for speed, tau in enumerate((age / 8, age / 1.5)):
        def memory(t):
            return np.exp(-(age + c) / tau) * (expi((t + c) / tau) - expi(c / tau))

        total, before = memory(age), memory(edge)
        first = log(edge / c)
        w0 = before / np.maximum(first, 1e-8)
        w1 = (total - before) / np.maximum(exposure - first, 1e-8)
        carry = np.exp(-gap / tau) * (-np.expm1(-7 / tau))
        for k, (count, inc) in enumerate(((n3, col("inc3")), (n4, col("inc4")))):
            observed = (count - inc) * w0 + inc * w1
            if early and speed == 0 and k == 0:
                observed = col("recent")
            expected = count * total / exposure
            baseline = count * future / exposure
            x.extend([log(observed), log(observed / .3) - log(expected / .3),
                      log(np.maximum(0., baseline + (observed - expected) * carry))])

    if early:
        x.extend([col("maxmag"), col("maxmag") - m, col("avgmag"), col("radial"),
                  col("outer"), log(col("energy")), log(col("last6")),
                  log(24 * np.maximum(0., age - col("last")))])
    X = np.column_stack(x)
    hit = (y >= 3.95).astype(float)
    risk = _adjust(X, p4, slice(n), hit, 20)[n:]
    if 0 < hit.sum() < n:
        spatial = np.column_stack([X, col("lat"), col("lon")])
        tree = HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=9,
            min_samples_leaf=max(30, n // 500), learning_rate=.065, l2_regularization=3.,
            max_bins=96, early_stopping=False, random_state=10)
        tree.fit(spatial[:n], hit)
        risk = .5 * (risk + tree.predict_proba(spatial[n:])[:, 1])

    # Conditional odds preserve ordering. Pool both tail transitions to learn
    # how the seed and previously observed crossings change the thinning rate.
    blocks, priors, rows, targets = [], [], [], []
    for j, (lo, hi, count) in enumerate(((p4, p5, n5), (p5, p6, n6))):
        distance = m - (4.95 + j)
        blocks.append(np.column_stack([X, np.full(len(m), j), np.maximum(distance, 0.),
                                        distance >= 0, count > 0, log(count)]))
        priors.append(np.clip(hi / np.maximum(lo, 1e-9), .05, .98))
        eligible = np.flatnonzero(y >= (3.95 + j))
        rows.extend(eligible + j * len(m))
        targets.extend(y[eligible] >= (4.95 + j))
    prior = np.concatenate(priors)
    tail = (_adjust(np.vstack(blocks), prior, rows, np.asarray(targets, float), 45)
            if rows else prior).reshape(2, -1)[:, n:]
    result = np.cumprod(np.column_stack([risk, tail.T]), axis=1)
    return np.clip(result, 1e-10, 1 - 1e-10)
