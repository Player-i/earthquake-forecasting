"""Frequency of a reported M3+ week times successive conditional tail probabilities."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier


def _design(frame):
    def col(name):
        return np.asarray(frame[name], dtype=float)

    n, m, h = (col("n" + str(k)) for k in (3, 4, 5))
    i, j, q = (col("inc" + str(k)) for k in (3, 4, 5))
    age, lag, start = map(col, ("age", "lag", "start"))
    mag, depth = map(col, ("mag", "depth"))
    # A high fraction of large reports can indicate missing smaller events.
    share = (m + .4) / (n + 2)
    rate = (i + .3) / (lag + 1)
    x = [mag, col("lat"), col("lon"), depth, col("radius"), col("p4"),
         n, m, h, col("n6"), i, j, q, n - m, i - j, share, n == m,
         i / (n + .1), j / (m + .1), (j + .2) / (i + 1), rate,
         np.log1p(n) - .9 * (mag - 4)]
    if "recent" in frame:
        x.extend(map(col, ("recent", "last6", "last", "d1", "d1_4", "maxmag",
                           "avgmag", "radial", "outer", "energy")))
        x.extend([col("maxmag") - mag, col("recent") / n, col("energy") / n])
        completeness = np.clip(col("avgmag") - 3.8, -1, 1)
    else:
        x.extend([age, start, start - age, lag, rate * age / (n + 1),
                  (j + .1) / (lag + 1), n / age, m / age])
        completeness = (n == m).astype(float)

    # For M5 and M6 share slopes across the two continuation logits. Center
    # on prior thinning ratios and allow extra M4 incompleteness effects.
    tails = []
    for k in (5, 6):
        a, b = col("p" + str(k - 1)), col("p" + str(k))
        ratio = np.divide(b, a, out=np.full_like(b, .1), where=a > 0)
        offset = logit(np.clip(ratio, .025, .995))
        c = np.full_like(n, float(k == 5))
        t = np.column_stack([
            .55 * c, .35 * (1 - c), .18 * (mag - 5),
            .13 * np.log1p(n), .16 * np.log1p(m), .14 * np.log1p(rate),
            .18 * np.log1p(j), .15 * np.log1p(start / 5),
            .12 * np.log1p(np.maximum(depth, 0) / 30),
            .22 * np.log1p(col("n" + str(k))),
            .22 * (mag >= k - .05), .65 * c * (share - .3),
            .42 * c * completeness])
        tails.append((offset, np.nan_to_num(t, nan=0.)))
    return np.column_stack(x), tails


def _conditional(x, labels, test, prior):
    wins = labels.sum()
    if min(wins, len(labels) - wins) < 15:
        return np.full(len(test), (wins + 10 * prior) / (len(labels) + 10))
    model = HistGradientBoostingClassifier(
        learning_rate=.075, max_iter=85, max_leaf_nodes=12, l2_regularization=3.,
        min_samples_leaf=max(30, int(.4 * np.sqrt(len(labels)))),
        early_stopping=False, random_state=6)
    return model.fit(x, labels).predict_proba(test)[:, 1]


def predict(train, y, test):
    if not len(test):
        return np.empty((0, 3))
    x, tails = _design(train)
    z, targets = _design(test)
    y = np.asarray(y)
    active = y >= 2.95
    freq = _conditional(x, active, z, .25)
    p4 = freq * _conditional(x[active], y[active] >= 3.95, z, .25)

    rows = [(off[y >= k - 1.05], t[y >= k - 1.05], y[y >= k - 1.05] >= k - .05)
            for k, (off, t) in zip((5, 6), tails)]
    offset, design, label = (np.concatenate(parts) for parts in zip(*rows))

    def objective(w):
        s = offset + design @ w
        loss = np.sum(np.logaddexp(0., s) - label * s) + .5 * (w @ w)
        return loss, design.T @ (expit(s) - label) + w

    coef = minimize(objective, np.zeros(design.shape[1]), jac=True,
                    method="L-BFGS-B").x
    c5, c6 = (expit(off + t @ coef) for off, t in targets)
    return np.clip(np.column_stack([p4, p4 * c5, p4 * c5 * c6]), 1e-9, 1 - 1e-9)
