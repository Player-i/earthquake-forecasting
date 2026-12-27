"""Source-sink adjustment of weekly exceedance probabilities."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


_CUT = np.array([3.95, 4.95, 5.95])


def _design(frame):
    def col(name):
        return np.asarray(frame[name], dtype=float)[:, None]

    q = np.clip(np.hstack([col("q" + k) for k in "456"]), 1e-10, 1 - 1e-10)
    offset = logit(q)
    fresh = np.maximum(col("mag"), col("maxmag")) < _CUT

    # The surrounding annulus has eight times the area of the inner patch.
    def counts(prefix):
        return np.hstack([col(prefix + k) for k in ("3", "4", "5", "6", "30d")])

    inner = counts("local")
    ring = np.maximum(counts("wide") - inner, 0)
    region = counts("netall")

    # Transfer the chance of advancing one magnitude class down the
    # geographic hierarchy. Sparse upper classes inherit the parent rate.
    def advance(pop, parent, strength):
        return (pop[:, 1:4] + strength * parent) / (pop[:, :3] + strength)

    regional = advance(region, 0.1, 100)
    source = advance(ring, regional, 60)
    resident = advance(inner, source, 35)

    # Compare background arrivals to the baseline expected number of events.
    # Fit separate effects for local activity and potential immigration.
    area = (col("radius") / 100) ** 2
    exposure = (7 / 730) * area / -np.log1p(-q)

    def pressure(pop, rate, size):
        arrivals = pop[:, :1] * np.cumprod(rate, axis=1) / size
        return np.minimum(np.log1p(arrivals * exposure), 4)

    home = pressure(inner, resident, 1)
    away = pressure(ring, source, 8)

    def pulse(pop):
        return np.log((pop[:, 4:] + 3) / (pop[:, :1] * (30 / 730) + 3))

    # Scales specify prior standard deviations of log-odds corrections.
    # Each feature has one coefficient shared by all three thresholds.
    levels = np.arange(3)[None, :]
    geographic = np.cumsum(np.log(resident / regional), axis=1)
    features = [
        0.12 * np.ones_like(q),
        0.07 * levels,
        0.05 * np.clip(offset + 2.5 + 2.3 * levels, -4, 4),
        0.10 * fresh,
        0.20 * home,
        0.12 * away,
        0.12 * away * (col("outer") - 0.5),
        0.05 * np.log((inner[:, :1] + 10) / (ring[:, :1] / 8 + 10)),
        0.10 * pulse(inner),
        0.07 * pulse(ring),
        0.07 * pulse(region),
        0.15 * np.cumsum(np.log(regional / 0.1), axis=1),
        0.23 * geographic,
        0.12 * np.cumsum(np.log(resident / source), axis=1),
        0.12 * geographic * fresh,
    ]
    features.extend(0.09 * (col("net") == i) for i in range(8))
    matrix = np.stack([np.broadcast_to(f, q.shape).ravel() for f in features])
    return offset.ravel(), matrix, fresh.ravel()


def predict(train, y, test):
    """Fit a pooled logistic correction, with extra weight on first crossings."""
    offset, x, fresh = _design(train)
    target = (np.asarray(y)[:, None] >= _CUT).ravel().astype(float)
    weights = np.where(fresh, 1.0, 0.75)

    def objective(beta):
        z = offset + np.einsum("i,ij->j", beta, x)
        loss = np.sum(weights * (np.logaddexp(0, z) - target * z))
        grad = np.einsum("ij,j->i", x, weights * (expit(z) - target))
        return loss + 0.5 * np.sum(beta**2), grad + beta

    fit = minimize(objective, np.zeros(len(x)), jac=True, method="L-BFGS-B",
                   options={"maxiter": 60, "ftol": 1e-10})
    base, design, _ = _design(test)
    p = expit(base + np.einsum("i,ij->j", fit.x, design)).reshape(-1, 3)
    return np.minimum.accumulate(np.clip(p, 1e-10, 1 - 1e-10), axis=1)
