"""Spatial reporting regimes and a partially pooled weekly exceedance logit."""
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.special import expit, logit


def _xyz(frame):
    lat, lon = np.radians(frame[["lat", "lon"]].to_numpy(float)).T
    return 6371 * np.column_stack((np.cos(lat) * np.cos(lon),
                                   np.cos(lat) * np.sin(lon), np.sin(lat)))


def predict(train, y, test):
    tree = cKDTree(_xyz(train))
    marks = train[["n3", "n4", "n5"]].to_numpy(float)
    # Sublinear weight keeps a single swarm from defining its region.
    marks = marks / np.sqrt(np.maximum(1, marks[:, :1]))
    early = "recent" in train

    def features(f, fitting):
        d, j = tree.query(_xyz(f), k=np.arange(1, min(32 + fitting, len(train)) + 1))
        w = (1 + d / 150) ** -2
        if fitting:
            w[j == np.arange(len(f))[:, None]] = 0
        a, b, c = np.einsum("ij,ijk->ik", w, marks[j]).T
        # Smooth local mark ratios, then update the first with this sequence.
        q, r = (b + .9) / (a + 3), (c + .45) / (b + 3)
        mag, depth, radius, age, start, lag, p = f[
            ["mag", "depth", "radius", "age", "start", "lag", "p4"]].to_numpy(float).T
        n, m, h, g, i, u, v = f[
            ["n3", "n4", "n5", "n6", "inc3", "inc4", "inc5"]].to_numpy(float).T
        local = (m + 6 * q) / (n + 6)
        L = np.log1p
        x = [mag, np.maximum(mag - 5, 0), L(np.maximum(depth, 0) / 10),
             L(radius), logit(np.clip(p, 1e-7, 1 - 1e-7)), L(n), L(m), L(h), L(g),
             L(i), L(u), L(v), np.log(q), np.log(r), np.log(local),
             L(4 * n * local), L(4 * i * local), q * mag, q * L(n)]
        if early:
            recent, last6, last, mx, avg, radial, outer, energy = f[
                ["recent", "last6", "last", "maxmag", "avgmag", "radial",
                 "outer", "energy"]].to_numpy(float).T
            x += [L(4 * recent), L(last6), L(12 * np.maximum(age - last, 0)),
                  mx, avg, np.maximum(mx - mag, 0), radial, outer, L(energy),
                  L(12 * recent * local)]
        else:
            x += [L(age), L(start), L(start - age), L(lag), lag == 0,
                  L(i * age / np.maximum(lag, 1)), L(u * age / np.maximum(lag, 1)),
                  L(7 * n * local / age)]
        return np.column_stack(x)

    x = features(train, True)
    center, scale = x.mean(0), np.maximum(.3, x.std(0))
    x = np.clip((x - center) / scale, -8, 8)
    target = (np.asarray(y)[:, None] >= np.array([3.95, 4.95, 5.95])).astype(float)
    hits = target.sum(0)
    base = logit((hits + .5) / (len(x) + 1))
    gain = np.minimum(12, np.sqrt((hits[0] + 1) / (hits + 1)))
    # One shared coefficient per feature plus shrunken threshold adjustments.
    mix = np.vstack((np.ones(3), .25 * np.eye(3)))

    def objective(theta):
        b = theta[3:].reshape(-1, 4)
        z = x @ (b @ mix) + base + gain * theta[:3]
        err = expit(z) - target
        loss = np.logaddexp(0, z).sum() - (target * z).sum()
        loss += 4 * (b * b).sum() + .25 * np.sum((gain * theta[:3]) ** 2)
        db = (x.T @ err) @ mix.T + 8 * b
        return loss, np.r_[gain * err.sum(0) + .5 * gain**2 * theta[:3], db.ravel()]

    result = minimize(objective, np.zeros(3 + 4 * x.shape[1]), jac=True,
                      method="L-BFGS-B", options={"maxiter": 75})
    t = result.x
    xt = np.clip((features(test, False) - center) / scale, -8, 8)
    prob = expit(xt @ (t[3:].reshape(-1, 4) @ mix) + base + gain * t[:3])
    return np.minimum.accumulate(np.clip(prob, 1e-9, 1 - 1e-9), axis=1)
