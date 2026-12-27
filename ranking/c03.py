"""Network-balanced, one-step logistic correction to the supplied prior."""

import numpy as np
from scipy.special import expit, logit


_CUTOFF = np.array([3.95, 4.95, 5.95])


def _design(frame):
    def x(name):
        return frame[name].to_numpy(dtype=float)

    prior = np.column_stack([x(f"r{k}") for k in (4, 5, 6)])
    prior = np.clip(prior, 1e-9, 1 - 1e-9)
    gap = _CUTOFF - np.maximum(x("mag"), x("maxmag"))[:, None]
    n = x("n3")
    late = np.exp(2 * (x("last") - 2))
    step = np.log1p(x("meanStep") / 4)
    stress = np.log1p(10 * x("stress"))
    history = np.log1p(10 * x("historyStress"))
    local = np.log1p(x("near730"))
    burst = np.log((.05 + x("lastGap") * n) / (.05 + x("last")))
    jumps = (x("ups") - x("downs")) / np.sqrt(n)
    tight = np.exp(-x("lastStep") / 6)
    old = np.maximum(3, x("nearMax")) - .55 * np.log10(1 + x("oldMaxAge"))
    common = np.column_stack([
        stress / 1.5, stress - np.log1p(5 * x("energy")), history - .5 * local,
        old, np.log1p(x("near7")) - .35 * local, 2 * x("rankMag"),
        step, np.log1p(x("lastStep") / 4) - step, 2 * tight * late,
        np.tanh(x("outward") / 5), np.log1p(x("relDepth") / 5),
        np.log1p(n) * x("axisRatio"), np.log1p(x("waitingCV")),
        late * np.maximum(-burst, 0), np.tanh(burst),
        jumps, x("upMean") * np.sqrt(x("ups") / n),
        np.tanh(x("maxmag") - x("mag")) * x("peakday"),
    ])
    margin = np.exp(-np.abs(gap) * 2)
    features = np.column_stack([
        np.repeat(common, 3, axis=0), margin.ravel(),
        (margin * late[:, None]).ravel(), (logit(prior) / 3).ravel(),
    ])
    return prior.ravel(), (gap > 0).ravel(), features.clip(-4, 4)


def predict(train, y, test):
    p, first, X = _design(train)
    q, future, Z = _design(test)
    # Profile out intercepts for each network, cutoff and crossing status.
    strata = 2 * (np.arange(p.size) % 3) + first
    target = 2 * (np.arange(q.size) % 3) + future
    _, codes = np.unique(train["net"].to_numpy(), return_inverse=True)
    net = np.repeat(codes, 3)
    groups = 6 * net + strata
    info = p * (1 - p)
    hit = (y[:, None] >= _CUTOFF).ravel()
    mass = np.bincount(net, info)
    balance = (30 + mass) ** -.5
    weight = balance[net] * np.where(first, 1., .4)
    weight *= info.sum() / max(1e-8, np.sum(info * weight))

    def means(group, w, count):
        total = np.bincount(group, w, minlength=count)
        sums = np.array([np.bincount(group, w * v, minlength=count) for v in X.T]).T
        return sums / np.maximum(total[:, None], 1e-10)

    Z -= means(strata, info * weight, 6)[target]
    X -= means(groups, info, 6 * mass.size)[groups]
    # Shared slopes with a ridge prior and an extra penalty along directions
    # where the network score contributions disagree.
    score = (hit - p) * weight
    U = np.array([np.bincount(net, score * v) for v in X.T]).T
    share = np.bincount(net, weight * info)
    spread = U - np.outer(share / max(1e-8, share.sum()), U.sum(axis=0))
    H = np.einsum("ij,ik->jk", X, X * (info * weight)[:, None])
    H += 180 * np.eye(X.shape[1]) + .6 * spread.T @ spread
    beta = np.linalg.solve(H, U.sum(axis=0))
    delta = np.einsum("ij,j->i", Z, beta).clip(-.5, .5)
    out = expit(logit(q) + np.where(future, .85, .5) * delta)
    return np.minimum.accumulate(out.reshape(-1, 3), axis=1)
