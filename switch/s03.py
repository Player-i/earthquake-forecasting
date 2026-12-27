"""Residual weekly risk from renewal and changes in the aftershock rate."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, softmax


_CUTS = np.array([3.95, 4.95, 5.95])


def _features(frame):
    def get(key):
        return frame[key].to_numpy(dtype=float)

    counts = np.column_stack([get(f"tBin{i}") for i in range(8)])
    peaks = np.column_stack([get(f"peakBin{i}") for i in range(8)])
    n = get("n3")
    u = np.log1p(np.arange(9) * .25 / .03) / np.log1p(2 / .03)

    # Compare constant productivity with a single change at any bin edge.
    # Condition on total count. Cap effective evidence for dependent events.
    tail = np.cumsum(counts[:, ::-1], axis=1)[:, -2::-1, None]
    factor = np.array([.25, 3., 10.])
    norm = 1 + (1 - u[1:-1, None]) * (factor - 1)
    llr = tail * np.log(factor) - n[:, None, None] * np.log(norm)
    llr *= (40 / (40 + n))[:, None, None]
    # Half the prior mass goes to the unchanged rate.
    post = softmax(np.column_stack([np.zeros(len(n)), llr.reshape(len(n), 21)
                                    - np.log(21.)]), axis=1)
    change = np.log(post[:, 0] + np.sum(post[:, 1:] * (factor / norm).ravel(), axis=1))

    # Integrate expected failures over consecutive empty bins, using only
    # counts before the restart. Recent and larger restarts matter more.
    last_end = np.maximum.accumulate(np.where(counts > 0, u[1:], 0.), axis=1)
    prev = np.column_stack([np.zeros(len(n)), last_end[:, :-1]])
    quiet = (u[:-1] - prev) * (1 + np.cumsum(counts, axis=1) - counts) / (.3 + prev)
    burst = -np.expm1(-quiet) * (np.log1p(counts) + np.clip(peaks - 3., 0, 2))
    renewal = np.max(burst * np.exp((np.arange(8) - 7) / 3.), axis=1)

    # Distinguish a still-active burst from a short burst followed by silence.
    idle = np.maximum(2 - get("last"), 0.)
    contrast = np.log((.03 + get("lastGap")) / (.03 + idle))
    marks = get("splitEnergy") - np.log((1 + n - get("d1")) / (1 + get("d1")))
    ring = np.log1p(get("shellLate")) - np.log1p(
        .35 * get("shellEarly") + get("shellPrior") / 730)
    x = np.column_stack([
        change, renewal, .48 * contrast, np.log1p(get("lastClockGap")),
        .4 * (get("restart") - np.log(n)), .45 * get("zClock"),
        .5 * get("scanDown"), .75 * marks, 1.4 * get("trendM"),
        2 * get("daughter"), 2 * get("branch"), ring,
        2 * (get("localSlope") - 1),
    ])
    return np.clip(x, -2.5, 2.5)


def _prior(frame):
    p = frame[["r4", "r5", "r6"]].to_numpy(dtype=float)
    high = frame[["mag", "maxmag"]].to_numpy(dtype=float).max(axis=1)
    return np.clip(p, 1e-9, 1 - 1e-9), np.where(high[:, None] < _CUTS, 1., .4)


def predict(train, y, test):
    p, gate = _prior(train)
    x = _features(train)
    target = np.asarray(y)[:, None] >= _CUTS
    weight = np.array([.55, 1., 1.])
    info = np.sum(weight * gate**2 * p * (1 - p), axis=1)
    center = np.einsum("i,ij->j", info, x) / max(info.sum(), 1e-12)
    x -= center
    base = logit(p)

    # Network intercepts absorb regional calibration errors during estimation
    # only. Share the slopes across magnitude levels to stabilize rare events.
    groups, idx = np.unique(train["net"].to_numpy(), return_inverse=True)
    idx = (3 * idx[:, None] + np.arange(3)).ravel()
    d = x.shape[1]
    penalty = np.repeat([150., 115., 10.], [d, 3, 3 * len(groups)])

    def objective(b):
        score = np.einsum("ij,j->i", x, b[:d])
        eta = base + gate * score[:, None] + b[d:d+3] + b[d+3:][idx].reshape(-1, 3)
        loss = np.sum(weight * (np.logaddexp(0., eta) - target * eta))
        err = weight * (expit(eta) - target)
        shared = np.einsum("ij,i->j", x, np.sum(gate * err, axis=1))
        nuisance = np.bincount(idx, weights=err.ravel(), minlength=3 * len(groups))
        grad = np.concatenate([shared, err.sum(axis=0), nuisance])
        return loss + .5 * np.sum(penalty * b**2), grad + penalty * b

    b = minimize(objective, np.zeros_like(penalty), method="L-BFGS-B",
                 jac=True, options={"maxiter": 32}).x
    p, gate = _prior(test)
    score = np.einsum("ij,j->i", _features(test) - center, b[:d])
    delta = gate * score[:, None] + b[d:d+3]
    out = expit(logit(p) + np.clip(delta, -.7, .7))
    return np.minimum.accumulate(out, axis=1)
