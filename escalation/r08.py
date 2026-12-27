"""Partially pooled beta recalibration of seven-day earthquake probabilities.

As in recalibrating weather probabilities, log(p) and -log(1-p) can have
different slopes. The prior slopes are both one. Sequence characteristics
modify the log odds, with interactions for activity and its timing. Each
coefficient has a shared Gaussian effect plus a smaller threshold-specific
one, so the rarest event can borrow from the other two. Fit by MAP.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def _design(frame, history):
    def get(key, default=0.0):
        x = np.asarray(frame[key], dtype=float)
        return np.where(np.isfinite(x), x, default)

    p = np.column_stack([get(f"p{k}", 0.1 ** (k - 3)) for k in (4, 5, 6)])
    p = np.clip(p, 1e-9, 1 - 1e-5)
    low, high = np.log(p), -np.log1p(-p)
    offset = low + high
    n3, n4, n5, n6, n7 = [np.maximum(get(f"n{k}"), 0) for k in range(3, 8)]
    observed = np.column_stack((n4, n5, n6))
    mag = np.clip(get("mag", 5.5) - 5.5, -2.5, 3.5)
    depth = np.log1p(np.maximum(get("depth", 15), 0) / 15)
    age = np.maximum(get("age", 2), 0.05)
    delay = np.log((np.maximum(get("start", 2), age) + 0.1) / (age + 0.1))
    a3, a4 = np.log1p(n3), np.log1p(n4)
    # GR would give roughly ten M3+ events per M4+ event.
    balance = np.log1p(n3 / 10) - a4
    activity = np.tanh((a3 - 1.5) / 1.5)
    features = []
    deviations = []

    def add(x, sd, separate=0.26):
        # Scales represent prior standard deviations in log-odds units.
        if x.ndim == 1:
            x = np.broadcast_to(x[:, None], p.shape)
        features.append(sd * x)
        deviations.append(separate)

    add(np.ones_like(p), 0.9, 0.55)
    add(low, 0.32, 0.50)
    add(high, 0.32, 0.50)
    add(mag, 0.42)
    add(np.maximum(mag - 0.5, 0), 0.23)
    add(depth, 0.32)
    add(np.log(np.maximum(get("radius", 100), 1) / 100), 0.32)
    add(np.log(age / 2), 0.32)
    add(delay, 0.35)
    add(a3, 0.43)
    add(a4, 0.34)
    add(balance, 0.37)
    add(np.log1p(n5), 0.24)
    add(np.log1p(n6 + n7), 0.18)
    add((n4 == 0), 0.25)
    add((n3 == 1), 0.22)
    add((observed > 0), 0.22)
    add(mag * activity, 0.16)
    add(depth * activity, 0.15)
    add(mag * np.tanh(balance), 0.15)
    # Allow the response to an already busy sequence to depend on the
    # baseline odds, especially if several large shocks have occurred.
    add(np.tanh(offset / 3) * activity[:, None], 0.32)

    if history:
        day2 = np.maximum(n3 - get("d1"), 0)
        day2_4 = np.maximum(n4 - get("d1_4"), 0)
        late = np.log((day2 + 0.5) / (n3 + 1))
        fresh = np.log1p(np.maximum(get("recent"), 0))
        last = np.clip(get("last") / age, 0, 1)
        radial = np.clip(get("radial", 0.5), 0, 1) - 0.5
        add(late, 0.34)
        add(np.log1p(day2_4), 0.24)
        add(fresh, 0.35)
        add(np.log1p(np.maximum(get("last6"), 0)), 0.22)
        add(last, 0.55)
        add(get("avgmag", 3.5) - 3.5, 0.38)
        add(get("maxmag", 4) - 4, 0.25)
        add(np.log((1 + np.maximum(get("energy"), 0)) / (1 + n3)), 0.28)
        add(radial, 0.58)
        add(get("outer", 0.5), 0.34)
        add(radial * activity, 0.33)
        add((last - 0.5) * np.tanh(balance), 0.35)
        add(np.tanh(fresh) * np.tanh(np.log1p(day2_4)), 0.30)

    return offset, np.stack(features, axis=2), np.asarray(deviations)


def predict(train, y, test):
    history = "recent" in train
    test_offset, z, ratios = _design(test, history)
    if len(train) and len(test):
        offset, x, _ = _design(train, history)
        center = x.mean(axis=0)
        center[:, 0] = 0  # retain intercept
        x -= center
        z -= center
        target = np.asarray(y, dtype=float)

        def loss_grad(params):
            w = params.reshape(4, -1)
            eta = offset + np.einsum("ntd,td->nt", x, w[0] + ratios * w[1:])
            loss = np.logaddexp(0, eta).sum() - np.sum(target * eta)
            g = np.einsum("nt,ntd->td", expit(eta) - target, x)
            grad = np.vstack((g.sum(axis=0), g * ratios)) + w
            return loss + 0.5 * np.sum(w * w), grad.ravel()

        fit = minimize(loss_grad, np.zeros(4 * len(ratios)), jac=True,
                       method="L-BFGS-B", options={"maxiter": 65, "ftol": 1e-9})
        w = fit.x.reshape(4, -1)
        test_offset += np.einsum("ntd,td->nt", z, w[0] + ratios * w[1:])

    # Three-point decreasing isotonic projection pools crossed probabilities.
    a, b, c = np.clip(expit(test_offset), 1e-9, 1 - 1e-9).T
    mean = (a + b + c) / 3
    upper = np.maximum(np.maximum(a, (a + b) / 2), mean)
    lower = np.minimum(np.minimum(c, (b + c) / 2), mean)
    return np.column_stack((upper, np.clip(b, lower, upper), lower))
