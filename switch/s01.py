"""Conditional change-point and renewal evidence on the Omori clock."""

import numpy as np
from scipy.special import expit, logit, softmax


def _signals(frame):
    bins = frame[[f"tBin{i}" for i in range(8)]].to_numpy(dtype=float)
    n = bins.sum(axis=1)
    edges = np.arange(9) / 4.0
    clock = np.log1p(edges / .03)
    null = np.diff(clock) / clock[-1]
    start = frame["start"].to_numpy(dtype=float)

    # Conditional on n, each candidate supplies eight multinomial cell
    # probabilities and a forecast rate relative to the unchanged process.
    odds = [np.zeros_like(n)]
    future = [np.zeros_like(n)]
    renewal = [False]
    temper = 1 / np.sqrt(1 + n / 18)
    for j in range(1, 8):
        age = np.maximum(edges - edges[j], 0.)
        pulse = np.diff(np.log1p(age / .03))
        pulse /= pulse.sum()
        ratio = (np.log1p(7 / (.03 + start - edges[j]))
                 / np.log1p(7 / (.03 + start))
                 * clock[-1] / np.log1p(age[-1] / .03))
        for mult in (.25, 3., 10.):
            cells = null.copy()
            cells[j:] *= mult
            mass = cells.sum()
            ll = np.einsum("ij,j->i", bins, np.log(cells / mass / null))
            odds.append(temper * ll + np.log(.35 / 21))
            future.append(np.full_like(n, np.log(mult / mass)))
            renewal.append(False)
        for share in (.25, .65):
            cells = (1 - share) * null + share * pulse
            ll = np.einsum("ij,j->i", bins, np.log(cells / null))
            odds.append(temper * ll + np.log(.25 / 14))
            future.append(np.log1p(share * (ratio - 1)))
            renewal.append(True)

    post = softmax(np.asarray(odds), axis=0)
    shift = (post * np.asarray(future)).sum(axis=0)
    fresh = post[renewal].sum(axis=0)
    # A long quiet interval after an apparent increase weakens the case
    # for sustained activity. Magnitude growth supplies a separate signal.
    quiet = np.log1p(frame["lastClockGap"].to_numpy(dtype=float))
    mark = (frame["splitEnergy"].to_numpy(dtype=float)
            - np.log1p(n - bins[:, :4].sum(axis=1))
            + np.log1p(bins[:, :4].sum(axis=1)))
    return np.column_stack((shift, fresh, quiet,
                            np.maximum(shift, 0) * quiet,
                            np.clip(mark, -3, 3)))


def _prior(frame):
    return np.clip(frame[["r4", "r5", "r6"]].to_numpy(dtype=float),
                   1.e-10, 1 - 1.e-10)


def _first(frame, cuts):
    peak = frame[["mag", "maxmag"]].to_numpy(dtype=float).max(axis=1)
    return peak[:, None] < cuts


def predict(train, y, test):
    cuts = np.array([3.95, 4.95, 5.95])
    prior = _prior(test)
    row, level = np.nonzero(_first(train, cuts))
    if not len(row) or not len(test):
        return np.minimum.accumulate(prior, axis=1)

    # Share slopes over first crossings. Profile out regularized nuisance
    # offsets per training network and cutoff, discarding them at prediction.
    p = _prior(train)[row, level]
    base = logit(p)
    target = np.asarray(y)[row] >= cuts[level]
    net = train["net"].to_numpy(dtype=int)[row]
    _, group = np.unique(net * 3 + level, return_inverse=True)
    raw = _signals(train)[row]
    w = p * (1 - p)
    center = np.average(raw, weights=w, axis=0)
    scale = np.sqrt(np.average((raw - center)**2, weights=w, axis=0))
    scale = np.maximum(scale, [.15, .08, .25, .1, .4])
    x = np.clip((raw - center) / scale, -3., 3.)
    beta = np.zeros(x.shape[1])
    offset = np.zeros(group.max() + 1)
    ridge = np.array([90., 180., 140., 200., 160.])
    for _ in range(7):
        fit = expit(base + offset[group] + np.einsum("ij,j->i", x, beta))
        w = fit * (1 - fit)
        error = target - fit
        h = np.bincount(group, weights=w) + 8.
        g = np.bincount(group, weights=error) - 8. * offset
        cross = np.array([np.bincount(group, weights=w * col) for col in x.T])
        grad = np.einsum("ij,i->j", x, error) - ridge * beta - cross @ (g / h)
        info = (np.einsum("ij,ik,i->jk", x, x, w) + np.diag(ridge)
                - (cross / h) @ cross.T)
        step = np.linalg.solve(info, grad)
        adjust = (g - cross.T @ step) / h
        beta += step
        offset += adjust
        if max(abs(step).max(), abs(adjust).max()) < 1.e-6:
            break

    xt = np.clip((_signals(test) - center) / scale, -3., 3.)
    change = np.clip(np.einsum("ij,j->i", xt, beta), -.6, .6)
    corrected = expit(logit(prior) + _first(test, cuts) * change[:, None])
    return np.minimum.accumulate(corrected, axis=1)
