"""Cascade continuation with a local background and pooled magnitude thinning."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.spatial.distance import cdist


def _prob(x, offset, labels, penalty):
    """Ridge logistic calibration about a physical offset."""
    n = len(labels)
    center = x[:n].mean(0) if n else np.zeros(x.shape[1])
    scale = np.maximum(.45, x[:n].std(0)) if n else 1.
    design = np.column_stack((np.ones(len(x)), (x - center) / scale))
    a = design[:n]
    ridge = np.full(design.shape[1], float(penalty))
    ridge[0] = penalty / 6

    def loss(w):
        z = offset[:n] + a @ w
        value = np.logaddexp(0., z).sum() - labels @ z + .5 * (w * ridge) @ w
        return value, a.T @ (expit(z) - labels) + ridge * w

    fit = minimize(loss, np.zeros(len(ridge)), jac=True, method='L-BFGS-B',
                   options={'maxiter': 50, 'ftol': 1e-8})
    return expit(np.clip(offset + design @ fit.x, -16, 16))


def predict(train, y, test):
    n = len(train)
    def col(k):
        return np.concatenate((np.asarray(train[k], float), np.asarray(test[k], float)))

    log = np.log1p
    m, a, start, lag, depth = map(col, ('mag', 'age', 'start', 'lag', 'depth'))
    n3, n4, n5, n6 = map(col, ('n3', 'n4', 'n5', 'n6'))
    lp = logit(np.clip(col('p4'), 1e-7, 1 - 1e-7))
    lat, lon = np.radians(col('lat')), np.radians(col('lon'))
    xyz = np.column_stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)))
    landmarks = xyz[np.random.default_rng(707).choice(n, 28)]
    d = cdist(xyz, landmarks, 'sqeuclidean')
    region = np.exp(-d / .025) + np.exp(-d / .0006)
    base = [m, log(n3), log(n4), log(n5), log(a), log(np.maximum(depth, 0)),
            log(col('radius')), log(start-a), region]
    features = base + [log(n6), (m-5).clip(0), (m-6).clip(0), lp,
                       lp.clip(0), (lp+2).clip(0), lag == 0, n4 > 0, n5 > 0]

    def cascade(count, recent, window):
        # Conditional arrival likelihood under flat vs Omori timing.
        c = .08
        exposure = log(a/c)
        frac = log(window/(a-window+c)) / exposure
        flat = window / a
        evidence = recent*np.log((flat+1e-8)/(frac+1e-8))
        evidence += (count-recent)*np.log((1-flat+1e-8)/(1-frac+1e-8))
        weight = expit(-1.4 + evidence / (1 + count/30))
        decay = log(7/(start+c)) / exposure
        rate = (count+.4)*((1-weight)*decay + weight*7/a)
        # Excess arrivals may themselves initiate a younger cascade.
        t = .5*window
        burst = (recent-count*frac).clip(0)*log(7/(start-a+t+c)) / (log(t/c)+1e-6)
        return [log(rate), log(burst), weight, log(recent), log(rate+burst)]

    features += cascade(n3, col('inc3'), lag) + cascade(n4, col('inc4'), lag)
    features += [log(col('inc5'))]
    if 'recent' in train:
        peak = col('maxmag')
        features += cascade(n3, col('last6'), np.full_like(a, .25))
        features += [log(col('recent')), log(32*(a-col('last')).clip(0)), peak,
                     col('avgmag'), peak-m, peak > m, log(col('energy')),
                     col('radial'), col('outer'), peak.clip(4)]
        base += [peak, col('avgmag'), col('radial')]

    y = np.asarray(y, dtype=float)
    p = _prob(np.column_stack(features), lp, (y >= 3.95).astype(float), 12)
    # Under gamma mixing with shape one, conditional thinning odds are
    # 1 / (9*(1-p)). Learn shared departures using both magnitude steps.
    i, j, k = np.flatnonzero(y >= 3.95), np.flatnonzero(y >= 4.95), np.arange(n, len(p))
    idx = np.r_[i, j, k, k]
    step = np.repeat([0., 1., 0., 1.], [len(i), len(j), len(k), len(k)])
    q = p[idx] / (1 + 9*step*(1-p[idx]))
    offset = -np.log(9) - np.log1p(-q)
    x = np.column_stack((np.column_stack(base)[idx], step, offset, (m[idx]-step-5).clip(0)))
    labels = np.r_[y[i] >= 4.95, y[j] >= 5.95].astype(float)
    r, s = np.split(_prob(x, offset, labels, 26)[len(labels):], 2)
    return np.column_stack((p[n:], p[n:]*r, p[n:]*r*s))
