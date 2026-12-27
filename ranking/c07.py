"""Bradley-Terry updates to prior odds, pooled across magnitude thresholds."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


_LEVELS = np.array([3.95, 4.95, 5.95])


def _inputs(frame):
    def col(name):
        return frame[name].to_numpy(dtype=float)

    prior = np.column_stack([col("r" + str(k)) for k in (4, 5, 6)])
    odds = logit(np.clip(prior, 1e-9, 1 - 1e-9))
    largest = np.maximum(col("mag"), col("maxmag"))
    first = largest[:, None] < _LEVELS
    n = np.maximum(1., col("n3"))
    history = col("near730")
    gap = col("lastGap")
    step = col("lastStep")
    mean_step = np.log1p(col("meanStep") / 3.)
    # Stress relative to the size of the sequence, and the upper-tail
    # frequency of comparable events in the two years before the seed.
    size = col("energy") + 10. ** np.clip(.7 * (col("mag") - 4.), -3., 3.)
    tail = (1. + history * (1. - col("rankMag"))) / (2. + history)
    features = np.column_stack([
        np.log1p(4. * col("stress")) - np.log1p(size),
        np.log1p(5. * col("historyStress")),
        np.maximum(0., col("nearMax") - largest) / (1. + col("oldMaxAge") / 45.),
        -np.log(tail),
        mean_step,
        np.log1p(step / 3.) - mean_step,
        col("outward") / (step + 3.),
        np.log(.05 + col("axisRatio")) * (n - 1.) / (n + 1.),
        np.log1p(col("relDepth") / 5.),
        np.log1p((2. - col("last")) / (.05 + gap)),
        np.log(.04 + gap * n),
        np.log(.01 + col("minGap") * n ** 2),
        np.log1p(col("waitingCV")),
        (col("ups") - col("downs")) / np.sqrt(n),
        col("upMean"),
        col("maxmag") - col("mag"),
    ])
    return features, odds, first


def _matches(x, odds, first, net, y):
    """Pair winners with a stratified uniform sample of losing opponents."""
    rng = np.random.default_rng(707)
    for k, level in enumerate(_LEVELS):
        win = y >= level
        for region in np.unique(net):
            for crossing in (True, False):
                group = (net == region) & (first[:, k] == crossing)
                a = np.flatnonzero(group & win)
                b = np.flatnonzero(group & ~win)
                if not a.size or not b.size:
                    continue
                b = b[np.argsort(odds[b, k], kind="stable")]
                m = min(b.size, 12)
                # A random phase per winner gives equal inclusion probabilities
                # across the whole range of prior odds for losing cases.
                pos = (np.arange(m) + rng.random((a.size, 1))) * (b.size / m)
                j = b[pos.astype(int).ravel()]
                i = np.repeat(a, m)
                offset = odds[i, k] - odds[j, k]
                features = np.column_stack([x[i] - x[j], .03 * offset])
                weight = (1. if crossing else .25) * b.size / (a.size + b.size)
                yield features, offset, np.full(i.size, weight / m)


def _ratings(matches, p):
    initial = np.zeros(p)
    if not matches:
        return initial
    dx, offset, w = (np.concatenate(parts) for parts in zip(*matches))

    def objective(beta):
        margin = offset + np.einsum("ij,j->i", dx, beta)
        loss = np.sum(w * np.logaddexp(0., -margin)) + .5 * np.sum(beta ** 2)
        grad = beta - np.einsum("ij,i->j", dx, w * expit(-margin))
        return loss, grad

    fit = minimize(objective, initial, method="L-BFGS-B", jac=True,
                   options={"maxiter": 20, "ftol": 1e-10})
    return fit.x if np.all(np.isfinite(fit.x)) else initial


def _anchor(odds, change, hits):
    """Restore prior expected wins, then allow a small pooled calibration shift."""
    expected = expit(odds).sum()
    intercept = 0.
    for _ in range(5):
        p = expit(odds + change + intercept)
        info = np.sum(p * (1. - p))
        intercept += (expected - p.sum()) / max(info, 1e-12)
    # One score step with a 0.04-logit prior SD for the calibration shift.
    calibration = np.clip((hits - expected) / (info + 625.), -.08, .08)
    return intercept + calibration


def predict(train, y, test):
    xt, t, test_first = _inputs(test)
    if len(train) == 0:
        return np.minimum.accumulate(expit(t), axis=1)
    y = np.asarray(y)
    x, z, first = _inputs(train)
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), .3)
    # Unit ridge on scaled inputs implies small log-odds updates per feature.
    x = .04 * np.clip((x - center) / scale, -3., 3.)
    xt = .04 * np.clip((xt - center) / scale, -3., 3.)
    pairs = list(_matches(x, z, first, train["net"].to_numpy(), y))
    beta = _ratings(pairs, x.shape[1] + 1)

    def update(features, prior, crossing):
        rating = np.einsum("ij,j->i", features, beta[:-1])
        shift = rating[:, None] + .03 * beta[-1] * (prior + 3.)
        return np.where(crossing, .85, .45) * np.clip(shift, -.55, .55)

    train_shift = update(x, z, first)
    shift = update(xt, t, test_first)
    for k, level in enumerate(_LEVELS):
        for crossing in (True, False):
            rows = first[:, k] == crossing
            target = test_first[:, k] == crossing
            if rows.any():
                hits = np.count_nonzero(y[rows] >= level)
                shift[target, k] += _anchor(z[rows, k], train_shift[rows, k], hits)
            else:
                shift[target, k] = 0.
    return np.minimum.accumulate(expit(t + np.clip(shift, -.45, .45)), axis=1)
