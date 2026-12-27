"""Omori offsets with shallow boosted corrections for occurrence and severity."""
import numpy as np
from scipy.special import expit, logit
from sklearn.tree import DecisionTreeRegressor


def _features(frame):
    def col(name):
        return frame[name].to_numpy(dtype=float)

    n, m, h = col("n3"), col("n35"), col("n4")
    late, late4 = n - col("d1"), h - col("d1_4")
    recent, mag, peak = col("recent"), col("mag"), col("maxmag")
    # Different completeness limits make several proxies for productivity useful.
    x = np.column_stack([
        mag, peak, np.maximum(mag, peak), col("depth"), col("radius"),
        n, m, h, col("n45"), col("n5"), col("energy"),
        h + .22*m + .07*n, late, late4, recent, col("last"), col("first"),
        (late + .6)/(n + 3), (recent + .18)/(n + 3), col("peakday"),
        (h + 1)/(n + 10), (m + 1.6)/(n + 5), col("avgmag"), col("minmag"),
        col("radial"), col("outer"), col("conc"),
        *[col("net") == i for i in range(5)]
    ])
    prior = np.column_stack([col("p4"), col("p5"), col("p6")])
    return x, np.clip(prior, 1e-8, 1 - 1e-8)


def _fit(x, p, y, rounds, rate, ridge):
    """Training rows precede query rows. Only training rows determine splits."""
    n = len(y)
    if not n:
        return p
    z = logit(np.clip(p, 1e-6, 1 - 1e-6))
    # Restrict candidate cuts, keeping resolution in the active tail.
    bins = np.empty(x.shape, dtype=np.float32, order="F")
    q = np.r_[np.arange(0, 1, .025), .99, .995, .999]
    for j, v in enumerate(x.T):
        bins[:, j] = np.searchsorted(np.unique(np.quantile(v[:n], q)), v)
    train = np.ascontiguousarray(bins[:n])
    for i in range(rounds):
        prob = expit(z[:n])
        grad = y - prob
        hess = prob * (1 - prob)
        weight = np.maximum(hess, .04)
        tree = DecisionTreeRegressor(max_depth=2, max_features=.62,
                                     min_samples_leaf=80, random_state=404+i)
        tree.fit(train, grad / weight, sample_weight=weight)
        leaf = tree.apply(bins)
        g = np.bincount(leaf[:n], weights=grad)
        h = np.bincount(leaf[:n], weights=hess)
        z += rate * np.clip(g / (h + ridge), -1.5, 1.5)[leaf]
    return expit(z[n:])


def predict(train, y, test):
    a, b = _features(train)
    c, d = _features(test)
    y = np.asarray(y, dtype=float)
    x, prior = np.vstack([a, c]), np.vstack([b, d])
    p4 = _fit(np.column_stack([x, prior[:, 0]]), prior[:, 0],
              y >= 3.95, 62, .11, 6.)

    # Pool both transitions P(M >= k+1 | M >= k). The Omori ratio captures
    # saturation in productive sequences even when the upper class is rare.
    fit_rows, query_rows, labels = [], [], []
    for j in range(2):
        keep = y >= 3.95 + j
        ratio = np.clip(prior[:, j+1] / prior[:, j], .001, .999)
        features = np.column_stack([x, prior[:, j], x[:, 2] - j,
                                    np.full(len(x), j), ratio])
        fit_rows.append(features[:len(y)][keep])
        query_rows.append(features[len(y):])
        labels.append(y[keep] >= 4.95 + j)
    stacked = np.vstack(fit_rows + query_rows)
    r = _fit(stacked, stacked[:, -1], np.concatenate(labels), 37, .085, 9.)
    r5, r6 = np.split(r, 2)
    return np.clip(np.column_stack([p4, p4*r5, p4*r5*r6]), 1e-12, 1 - 1e-12)
