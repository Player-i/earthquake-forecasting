"""Ridge proportional hazards at half-magnitude cuts, sharing the rate correction.

The two slope changes allow for missing small shocks and a varying upper tail.
"""

import numpy as np
from scipy.optimize import minimize


def predict(train, y, test):
    cuts = np.arange(3.5, 6.1, .5)
    basis = np.column_stack((np.ones(6), (4.5 - cuts).clip(0), (cuts - 4.5).clip(0)))
    log = np.log1p

    def design(frame):
        def get(*names):
            return (frame[name].to_numpy(dtype=float) for name in names)

        m, depth, age, start, lag = get('mag', 'depth', 'age', 'start', 'lag')
        n, k, j, big = get('n3', 'n4', 'n5', 'n6')
        i, a, b = get('inc3', 'inc4', 'inc5')
        small = (n - k) / np.maximum(n, 1)
        rate = log(n) - log(age)
        x = [np.ones(len(m)), m - 4.5, (m - 5).clip(0), log(depth.clip(0) / 15),
             log(age), log((start - age).clip(0)), log(n), log(k), log(j), log(big),
             small, (k > 0), (j > 0), rate.clip(0), log(i), log(a), log(b), lag == 0]
        if 'recent' in train:
            peak, avg, last, recent, last6 = get('maxmag', 'avgmag', 'last', 'recent', 'last6')
            radial, outer, energy = get('radial', 'outer', 'energy')
            x += [avg - 4, log(energy), radial, outer, log(recent), log(last6),
                  last, log(10 * (age - last).clip(0)), recent / np.maximum(n, 1)]
        else:
            peak = np.select([big > 0, j > 0, k > 0], [6.3, 5.3, 4.3], 3.3)
            x += [log(lag), log(i / np.maximum(lag, 1)), log(k / age)]
        # Bursts near the seed magnitude may signal a newly active sequence.
        share = 1 - log(20 * (age - lag).clip(0)) / log(20 * age)
        burst = (log(i + 2 * a) - log(share * (n + 2 * k))).clip(0, 3)
        match = (peak - m + .8).clip(0, 1)
        x += [peak - 4, match, (peak - m).clip(0), burst, burst * match]
        h4, h5, h6 = (np.log(-log(-p.clip(1e-12, 1 - 1e-12)))
                      for p in get('p4', 'p5', 'p6'))
        offset = np.column_stack((1.5*h4 - .5*h5, h4, .5*(h4+h5), h5, .5*(h5+h6), h6))
        return np.nan_to_num(np.column_stack(x)), offset

    X, base = design(train)
    hit = np.asarray(y)[:, None] >= cuts - .05
    weight = np.array([.35, 1., .7, 1., .65, 1.])
    penalty = np.tile([6., 50., 110.], (X.shape[1], 1))
    penalty[0] = [.3, 1., 10.]
    risk = np.exp(base.clip(-25, 0)) * weight
    center = risk.sum(1) @ X / risk.sum()
    center[0] = 0.
    X -= center
    scale = 1 / np.sqrt(penalty + (X**2).T @ (risk @ (basis**2)))

    def objective(z):
        coef = z.reshape(scale.shape) * scale
        hazard = np.exp((base + X @ coef @ basis.T).clip(-40, 12))
        pos = hazard[hit]
        loss = hazard.sum(0) @ weight - np.sum((pos + np.log(-np.expm1(-pos))) * weights_hit)
        hazard[hit] = -pos / np.expm1(pos.clip(max=700))
        grad = X.T @ ((hazard * weight) @ basis) + penalty * coef
        return loss + .5 * (penalty * coef**2).sum(), (grad * scale).ravel()

    weights_hit = np.broadcast_to(weight, hit.shape)[hit]
    fit = minimize(objective, np.zeros(scale.size), jac=True, method='L-BFGS-B',
                   options={'maxiter': 42})
    Xt, prior = design(test)
    eta = prior[:, 1::2] + (Xt - center) @ (fit.x.reshape(scale.shape) * scale) @ basis[1::2].T
    prob = -np.expm1(-np.exp(eta.clip(-24, 4)))
    return np.minimum.accumulate(prob.clip(1e-10, 1 - 1e-10), axis=1)
