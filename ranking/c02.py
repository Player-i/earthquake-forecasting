"""A shared proportional hazards adjustment for advancing earthquake sequences."""
import numpy as np


def _design(df):
    def x(name):
        return df[name].to_numpy(dtype=float)

    n = x("n3")
    direction = x("outward") / (1 + x("lastStep"))
    travel = np.tanh(x("dr") * x("radius") / (2 + x("meanStep")))
    advance = (direction + travel) * (1 - x("axisRatio")) * (n - 1) / (n + 1)

    # Inverse b-positive from upward jump excess, relative to regional GR.
    survival = (x("local4") + 3) / (x("local3") + 30)
    excess = -1 / np.log(np.clip(survival, .01, .5))
    u = x("ups")
    tail = np.log((4 + u * np.maximum(0, x("upMean") - .2) / excess) / (4 + u))
    balance = (u - x("downs")) / np.sqrt(2 + n)

    # Contrast the latest interval with earlier activity on an Omori clock.
    span = np.log1p(2 / .05)
    end = np.log((2 + .05) / np.maximum(.05, x("last") - x("lastGap") + .05))
    tempo = np.log((2 + span) / (2 + n * end))
    load = np.log((.1 + x("stress")) / (.1 + x("historyStress")))
    burst = np.log((1 + x("core7")) / (1 + (x("core730") - x("core7")) * 7 / 723))
    features = np.column_stack((advance, tail, balance, tempo, load, burst))

    prob = np.clip(np.column_stack([x("r" + k) for k in "456"]), 1e-10, 1 - 1e-10)
    first = np.maximum(x("mag"), x("maxmag"))[:, None] < np.array([3.95, 4.95, 5.95])
    return features, -np.log1p(-prob), first


def predict(train, y, test):
    X, h, first = _design(train)
    T, ht, ft = _design(test)
    event = np.asarray(y)[:, None] >= np.array([3.95, 4.95, 5.95])
    p = -np.expm1(-h)
    weight = np.where(first, 1., .3)
    score = weight * h / p * (event - p)
    fisher = weight * h**2 * (1 - p) / p

    # One ridge Fisher step. Remove network means in training only.
    net = np.asarray(train["net"])
    gram = np.zeros((X.shape[1], X.shape[1]))
    rhs = np.zeros(X.shape[1])
    offset = np.zeros_like(ht)
    centers = np.zeros((*ht.shape, X.shape[1]))
    for k in range(3):
        for flag in (True, False):
            rows = first[:, k] == flag
            target = ft[:, k] == flag
            w, g = fisher[rows, k], score[rows, k]
            Z = X[rows]
            centers[target, k] = np.sum(w[:, None] * Z, axis=0) / max(1e-10, w.sum())
            offset[target, k] = g.sum() / (400 + w.sum())
            _, group = np.unique(net[rows], return_inverse=True)
            total = np.bincount(group, weights=w)
            means = np.zeros((len(total), Z.shape[1]))
            np.add.at(means, group, w[:, None] * Z)
            Z -= (means / np.maximum(total[:, None], 1e-10))[group]
            gram += np.einsum("ij,ik,i->jk", Z, Z, w)
            rhs += np.einsum("ij,i->j", Z, g)

    variance = np.diag(gram) / max(1., fisher.sum())
    beta = np.linalg.solve(gram + 225 * np.diag(np.maximum(.01, variance)), rhs)
    change = offset + np.einsum("ijk,k->ij", T[:, None, :] - centers, beta)
    adjusted = ht * np.exp(np.clip(change, -.45, .45) * np.where(ft, 1., .5))
    result = np.clip(-np.expm1(-adjusted), 1e-10, 1 - 1e-10)
    return np.minimum.accumulate(result, axis=1)
