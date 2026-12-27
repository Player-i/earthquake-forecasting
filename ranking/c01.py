"""Within-network pairwise logit update with the supplied forecast as offset."""

import numpy as np
from scipy.special import expit, logit


def _features(df):
    def x(name):
        return np.asarray(df[name], dtype=float)

    log = np.log1p
    n = x("n3")
    peak = np.maximum(x("mag"), x("maxmag"))
    span = x("afSpan")
    step = log(x("meanStep"))
    recent = log(x("recent")) - log(n / 8)
    return peak, np.column_stack([
        recent, log(np.maximum(2 - x("last"), 0) * n), log(x("lastGap") * n),
        log(x("waitingCV")), log(x("minGap") * n**2),
        log(x("stress")), log(x("stress")) - log(x("historyStress")),
        log(x("lastStep")) - step, step - log(span),
        log(x("afRad")) - log(span), log(x("relDepth")), x("axisRatio"),
        np.arcsinh(x("outward") / (2 + span)),
        (x("ups") - x("downs")) / np.sqrt(n), x("upMean"),
        peak - x("mag"), x("drift"), x("peakday") * recent,
        x("rankMag"), (peak - x("nearMax")) * (x("near730") > 0),
        log(x("oldMaxAge")), log(x("core7")) - log(x("core730") / 100),
        log(x("nearDays")) - log(x("near730")),
    ])


def _pairs(net, first, score, hit):
    # Select edges before looking at outcomes. Nearby risks give informative
    # comparisons, while a shuffled pass also identifies the risk slope.
    rng = np.random.default_rng(317)
    left, right = [], []
    for g in np.unique(net):
        for f in (False, True):
            idx = rng.permutation(np.flatnonzero((net == g) & (first == f)))
            by_risk = idx[np.argsort(score[idx], kind="stable")]
            for order in (idx, by_risk):
                for lag in (1, 3, 7, 17, 41, 99):
                    a, b = order[lag:], order[:-lag]
                    keep = hit[a] != hit[b]
                    left.append(a[keep])
                    right.append(b[keep])
    return np.concatenate(left), np.concatenate(right)


def predict(train, y, test):
    if not len(train):
        return np.minimum.accumulate(np.clip(
            np.asarray(test[["r4", "r5", "r6"]]), 1e-10, 1 - 1e-10), axis=1)
    net = np.asarray(train["net"])
    m = len(train)
    a, u = _features(train)
    b, v = _features(test)
    peak = np.r_[a, b]
    raw = np.vstack((u, v))
    shared = np.clip((raw - u.mean(0)) / np.maximum(u.std(0), .08), -3, 3)

    # One ridge-regularized Newton step on conditional pair probabilities.
    # Normalize by the 12 edge sets per threshold to limit repeated evidence.
    d = shared.shape[1] + 2
    info, grad = 1500 * np.eye(d), np.zeros(d)
    levels = []
    for k in (4, 5, 6):
        def odds(prefix):
            name = prefix + str(k)
            return logit(np.clip(np.r_[train[name], test[name]], 1e-10, 1 - 1e-10))

        s = odds("r")
        first = peak < k - .05
        hit = (np.asarray(y) >= k - .05).astype(float)
        X = np.column_stack((shared, s / 2, np.clip(odds("q") - s, -1, 1)))
        i, j = _pairs(net, first[:m], s, hit)
        delta = X[i] - X[j]
        p = expit(s[i] - s[j])
        w = np.where(first[i], 1., .3) / 12
        grad += np.einsum("ij,i->j", delta, w * (hit[i] - p))
        info += np.einsum("ij,ik->jk", delta, (w * p * (1 - p))[:, None] * delta)
        levels.append((X, s, first, hit))

    beta = np.linalg.solve(info, grad)
    forecasts = []
    for X, s, first, hit in levels:
        update = np.einsum("ij,j->i", X, beta)
        # Recenter for marginal calibration within each crossing group.
        # Pool over all networks and shrink the intercept toward zero.
        for f in (False, True):
            mask = first == f
            rows = mask[:m]
            p = expit(s[:m][rows])
            curv = p * (1 - p)
            center = (curv * update[:m][rows]).sum() / (curv.sum() + 1e-8)
            bias = (hit[rows] - p).sum() / (curv.sum() + 650)
            update[mask] = (1 if f else .45) * (update[mask] - center + bias)
        forecasts.append(expit(s[m:] + np.clip(update[m:], -.4, .4)))
    return np.minimum.accumulate(np.column_stack(forecasts), axis=1)
