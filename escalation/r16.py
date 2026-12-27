"""Ridge GAM for corrections to the Omori prior's seven-day log hazard.

Pool the three cutoffs in a Bernoulli composite likelihood. A shared smooth
correction learns sequence activity, while hinges in magnitude relative to
the forecast cutoff and a jump at the first observed exceedance allow the
shape to change around each crossing. Fixed feature scales set prior standard
deviations for coefficients under a unit ridge penalty.
"""

import numpy as np
from scipy.linalg import solve


def _design(frame, full):
    def get(name, default=0.0):
        a = np.asarray(frame[name], dtype=float)
        return np.where(np.isfinite(a), a, default)

    mag = get("mag", 5.0)
    age = np.maximum(get("age", 2.0), 0.0)
    start = np.maximum(age, get("start", 2.0))
    depth = np.log1p(np.maximum(0, get("depth")) / 15)
    radius = np.maximum(get("radius", 100.0), 1.0)
    n = {k: np.maximum(get("n" + str(k)), 0.0) for k in range(3, 8)}
    one = np.ones_like(mag)
    activity = np.log1p(n[3])
    above4 = np.log1p(n[4])
    shared = [
        one, .50 * (mag - 5), .32 * np.abs(mag - 5.5),
        .30 * np.maximum(mag - 6.5, 0),
        .36 * (depth - .6), .34 * np.maximum(depth - np.log(5), 0),
        .28 * np.log(radius / 100),
        .40 * np.log((age + .1) / 2.1),
        .45 * np.log((start + .1) / (age + .1)),
        .60 * (activity - 1), .32 * np.maximum(activity - np.log(4), 0),
        .30 * np.maximum(activity - np.log(20), 0),
        .48 * above4, .28 * np.maximum(above4 - np.log(5), 0),
        .32 * (n[4] > 0), .35 * np.log1p(n[5]), .23 * (n[5] > 0),
        .25 * np.log1p(n[6]), .16 * np.log1p(n[7]),
        .38 * (above4 - np.log1p(.1 * n[3])),
    ]
    if full:
        peak = get("maxmag", 3.)
        late = np.log1p(np.maximum(0, n[3] - get("d1")))
        late4 = np.log1p(np.maximum(0, n[4] - get("d1_4")))
        recent = np.log1p(np.maximum(0, get("recent")))
        gap = np.maximum(0, age - get("last"))
        shared.extend([
            .48 * late, .37 * late4, .58 * recent,
            .32 * np.log1p(np.maximum(0, get("last6"))),
            .26 * np.log1p(4 * gap), .31 * np.maximum(.25 - gap, 0) * 4,
            .33 * (recent - np.log1p(.025 * n[3])),
            .42 * (peak - 3.5), .43 * np.maximum(peak - mag, 0),
            .25 * (peak >= mag), .60 * (get("avgmag", 3.4) - 3.4),
            .24 * (np.log1p(np.maximum(0, get("energy"))) - activity),
            .70 * (get("radial", .5) - .5), .43 * (get("outer", .5) - .5),
        ])

    blocks, offsets = [], []
    for k in (4, 5, 6):
        p = np.clip(get("p" + str(k), 10. ** (3 - k)), 1e-10, 1 - 1e-10)
        offset = np.log(-np.log1p(-p))
        offsets.append(offset)
        delta = mag - (k - .05)
        level = k - 4
        terms = [
            .40 * level * one, .27 * (k == 5) * one, .32 * (k == 6) * one,
            .17 * level * (mag - 5), .14 * level * (activity - 1),
            .16 * level * above4, .16 * (offset + 2 + level * np.log(10)),
            .20 * np.maximum(offset + 1, 0),
            .35 * np.maximum(-delta, 0), .28 * np.clip(delta, -.5, .5),
            .19 * (delta >= 0), .25 * (n[k] > 0),
            .19 * np.log(np.maximum(n[k], 1)),
        ]
        if full:
            distance = peak - (k - .05)
            terms.extend([
                .28 * np.maximum(distance, 0), .25 * np.clip(distance, -.5, .5),
                .15 * level * recent, .33 * level * (get("avgmag", 3.4) - 3.4),
            ])
        blocks.append(np.column_stack(shared + terms))
    return np.vstack(blocks), np.concatenate(offsets)


def _fit(x, offset, y):
    # Exact Newton steps for a complementary log-log Bernoulli likelihood.
    # Hessian weights differ for observed events and non-events.
    event = y.T.reshape(-1).astype(bool)
    beta = np.zeros(x.shape[1])

    def evaluate(b):
        eta = offset + x @ b
        h = np.exp(np.clip(eta, -100, 50))
        loss = h[~event].sum() - np.log(-np.expm1(-h[event])).sum()
        return loss + .5 * (b @ b), h

    loss, h = evaluate(beta)
    for _ in range(12):
        v = np.minimum(h[event], 60.)
        a = v / np.expm1(v)
        grad = h.copy()
        grad[event] = -a
        weight = h.copy()
        weight[event] = a * np.maximum(v / -np.expm1(-v) - 1, 0)
        matrix = x.T @ (weight[:, None] * x)
        matrix.flat[::matrix.shape[0] + 1] += 1
        g = x.T @ grad + beta
        step = solve(matrix, g, assume_a="pos", check_finite=False)
        if g @ step < 1e-7:
            break
        for _ in range(15):
            trial = beta - step
            new_loss, new_h = evaluate(trial)
            if new_loss < loss:
                beta, loss, h = trial, new_loss, new_h
                break
            step *= .5
        else:
            break
    return beta


def predict(train, y, test):
    """Return nested seven-day exceedance probabilities in row order."""
    full = "recent" in train
    beta = _fit(*_design(train, full), np.asarray(y))
    x, offset = _design(test, full)
    eta = offset + np.einsum("ij,j->i", x, beta)
    p = -np.expm1(-np.exp(np.clip(eta, -24, 4))).reshape(3, -1).T
    # Equal-weight decreasing isotonic projection for three probabilities.
    a, b, c = p.T
    m = (a + b + c) / 3
    high = np.maximum(np.maximum(a, (a + b) / 2), m)
    low = np.minimum(np.minimum(c, (b + c) / 2), m)
    middle = np.clip(a + b + c - high - low, low, high)
    return np.clip(np.column_stack((high, middle, low)), 1e-10, 1 - 1e-10)
