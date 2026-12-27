"""Spatial credibility model for weekly earthquake exceedances.

Estimate local reporting ratios by pooling observed marks across successively
smaller areas. Fit a logistic frequency model with Gaussian area effects, then
model the two conditional exceedances among weeks reaching the previous cut.
"""

import numpy as np
from scipy.special import expit, logit


def _areas(lat, lon, n, n3, n4, n5):
    # Quantizing unit vectors keeps nearby points close across the date line.
    lat, lon = np.radians(lat), np.radians(lon)
    xyz = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon),
                    np.sin(lat)]) + 1
    groups, density = [], []
    # Limit the influence of a single swarm on local completeness estimates.
    w = 1 / (1 + n3 / 10)
    q4, q5 = .35, .13
    for j, scale in enumerate((3, 8, 20, 50, 125, 300, 700)):
        x, y, z = (xyz * scale + (j * .37) % 1).astype(np.int64)
        base = 2 * scale + 2
        key = (x * base + y) * base + z
        levels = np.unique(key[:n])
        idx = np.searchsorted(levels, key)
        idx[np.r_[levels, -1][idx] != key] = levels.size
        groups.append((idx, levels.size + 1))

        def other(v):
            total = np.bincount(idx[:n], v[:n], minlength=levels.size + 1)
            local = total[idx]
            local[:n] -= v[:n]
            return np.maximum(local, 0)

        a, b, c = other(w * n3), other(w * n4), other(w * n5)
        # Credibility weighting with the coarser region as the prior mean.
        mass = (15, 20, 30, 45, 65, 95, 140)[j]
        q4 = (b + mass * q4) / (a + mass)
        q5 = (c + 4 * mass * q5) / (b + 4 * mass)
        if scale in (50, 300):
            density.append(np.log1p(other(np.ones_like(w))))
    return groups, np.clip(q4, .045, .985), np.clip(q5, .045, .55), density


def _fit(offset, columns, groups, rows, target, area_sd):
    """Penalized logistic IRLS. Alternate dense and area blocks within a step."""
    if not len(rows):
        return expit(offset)
    design = np.clip(np.column_stack(columns), -4, 4)
    X = np.ascontiguousarray(design[rows])
    ids = [g[rows] for g, _ in groups]
    # Freeze the size from training alone, including a zero for unseen cells.
    effects = [np.zeros(size) for _, size in groups]
    beta = np.zeros(X.shape[1])
    ridge = np.eye(len(beta))
    precision = 1 / area_sd**2
    eta = offset[rows].copy()
    sign = 1 - 2 * target

    def cost(v, b, u):
        return (np.logaddexp(0, sign * v).sum() + .5 * (b @ b) +
                .5 * precision * sum(a @ a for a in u))

    objective = cost(eta, beta, effects)
    for iteration in range(8):
        p = expit(eta)
        residual = target - p
        w = p * (1 - p) + .015 * np.abs(residual) + 1e-6
        db = np.linalg.solve(X.T @ (X * w[:, None]) + ridge,
                             X.T @ residual - beta)
        delta = X @ db
        residual -= w * delta
        changes = [None] * len(groups)
        for k in (range(len(ids)) if iteration % 2 == 0 else reversed(range(len(ids)))):
            g, u = ids[k], effects[k]
            du = ((np.bincount(g, residual, minlength=len(u)) - precision * u) /
                  (np.bincount(g, w, minlength=len(u)) + precision))
            changes[k] = du
            inc = du[g]
            delta += inc
            residual -= w * inc
        step = 1.
        while step > 1e-4:
            v = eta + step * delta
            b = beta + step * db
            areas = [u + step * du for u, du in zip(effects, changes)]
            loss = cost(v, b, areas)
            if loss <= objective:
                break
            step *= .5
        else:
            break
        improvement = objective - loss
        eta, beta, effects, objective = v, b, areas, loss
        if improvement < 1e-5:
            break

    pred = offset + design @ beta
    for (g, _), u in zip(groups, effects):
        pred += u[g]
    return expit(np.clip(pred, -24, 24))


def predict(train, y, test):
    n = len(train)
    early = 'recent' in train
    log = np.log1p

    def col(name):
        v = np.concatenate((np.asarray(train[name], dtype=float),
                            np.asarray(test[name], dtype=float)))
        return np.where(np.isfinite(v), v, 0.)

    mag, age, start, lag = map(col, ('mag', 'age', 'start', 'lag'))
    n3, n4, n5, n6 = map(col, ('n3', 'n4', 'n5', 'n6'))
    i3, i4, i5 = map(col, ('inc3', 'inc4', 'inc5'))
    groups, q4, q5, density = _areas(col('lat'), col('lon'), n, n3, n4, n5)
    regional, local = density
    depth = log(np.maximum(col('depth'), 0) / 10) - 1
    radius = log(col('radius') / 20) - 1
    m = mag - 4.5
    obs = .5 * (q4 * n3 + n4)
    inc = .5 * (q4 * i3 + i4)
    rate = log(obs * 7 / np.maximum(age, 1))
    recent = log(inc * (1 if early else 7) / np.maximum(lag, 1))
    mix = np.clip((n4 - q4 * n3) / np.sqrt(1 + q4 * n3), -3, 3)
    constant = np.ones_like(m)
    context = [
        .5 * m, .35 * np.maximum(m, 0), .2 * (mag >= 3.95),
        .25 * depth, .35 * radius, .55 * np.log(q4 / .35),
        .6 * (q4 - .5), .55 * np.log(q5 / .13),
        .12 * (regional - 4), .17 * (local - 2),
        .45 * log(n3), .55 * log(n4), .35 * log(n5), .2 * log(n6),
        .32 * (n4 > 0), .25 * (n5 > 0), .3 * mix, .6 * rate,
        .3 * log(i3), .4 * log(i4), .25 * log(i5), .65 * recent,
        .35 * (i3 > 0), .25 * (i4 > 0), .15 * recent * m,
        .25 * rate * (q4 - .5), .2 * m * (q4 - .5),
    ]
    if early:
        maximum, mean = col('maxmag'), col('avgmag')
        elapsed = np.maximum(2 - col('last'), 0)
        context += [
            .45 * (maximum - 4), .45 * (mean - 4),
            .3 * np.maximum(maximum - mag, 0), .4 * log(col('energy')),
            .7 * col('radial'), .45 * col('outer'),
            .32 * log(col('d1')), .32 * log(col('d1_4')),
            .55 * log(col('recent')), .3 * log(col('last6')),
            .38 * log(12 * elapsed), .3 * elapsed,
            .12 * log(12 * elapsed) * (mean - 4),
        ]
    else:
        context += [
            .5 * np.log(np.maximum(age, 1) / 20), .3 * log(np.maximum(start - age, 0)),
            .4 * log(lag / 7), .45 * (lag == 0), .25 * (lag > 0) * rate,
            .35 * (i3 > 0) * log(n3), .3 * log(7 * i3 / np.maximum(1, lag)),
            .3 * log(7 * i4 / np.maximum(1, lag)),
        ]

    y = np.asarray(y, float)
    priors = [np.clip(col(name), 1e-9, 1 - 1e-9) for name in ('p4', 'p5', 'p6')]
    baseline = np.clip(logit(priors[0]), -10, 6)
    fixed = [1.5 * constant, .3 * (baseline + 2),
             .28 * ((mag < 3.95) & (n4 == 0))] + context
    p = _fit(baseline, fixed, groups, np.arange(n), (y >= 3.95).astype(float), .27)
    predictions = [p[n:]]

    def multiplicity(prob):
        # Expected count conditional on at least one event under a Poisson law.
        return -np.log1p(-prob) / prob

    for k, count, shrink in ((1, n5, .52), (2, n6, .32)):
        cut = 3.95 + k
        rows = np.flatnonzero(y >= cut - 1)
        # Adjust the prior conditional odds for changes in event frequency.
        prev = priors[k - 1]
        ratio = np.clip(priors[k] / prev, .01, .995)
        base = logit(ratio) + np.log(multiplicity(p) / multiplicity(prev))
        features = [
            .7 * constant, .25 * np.log(multiplicity(p)),
            .23 * (mag >= cut), .23 * (count > 0),
            .19 * ((mag < cut) & (count == 0)),
            .3 * np.log(q5 / .13),
        ] + [shrink * v for v in context]
        conditional = _fit(base, features, groups, rows,
                           (y[rows] >= cut).astype(float), .16 if k == 1 else .1)
        p = p * conditional
        predictions.append(p[n:])
    return np.column_stack(predictions)
