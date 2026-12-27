"""Detect local rate shifts and bends in the reported magnitude distribution."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def _features(frame):
    def c(name):
        return frame[name].to_numpy(dtype=float)

    def change(recent, total, days):
        # Compare against a constant-rate process conditional on the 730d total.
        return np.log((recent + 2) / (days * total / 730 + 2))

    x = []
    for area in ('netall', 'wide', 'local'):
        n, h, m, u, v = [c(area + k) for k in ('3', '35', '4', '45', '5')]
        # Half-magnitude steps should have similar retention under a power law.
        # A bend near the lower cutoff suggests missing or rounded small events.
        bend = np.log((h + 6) / (n + 19)) - np.log((u + 2) / (m + 6))
        x.extend([bend, np.log((m + 4) / (n + 40)),
                  np.log((v + 3) / (m + 30)), change(c(area + '30d'), n, 30)])

    for area in ('core', 'near'):
        n = c(area + '730')
        scores = [change(c(area + str(d)), n, d) for d in (1, 7, 30, 365)]
        # The peak detects bursts across time scales. Separate sustained shifts.
        x.extend([np.maximum.reduce(scores), scores[2], scores[3],
                  np.log1p(c(area + 'Days')), np.log((n + 2) / (c(area + 'Days') + 2)),
                  np.log((c(area + '4yr') + 2) / (n + 20))])

    # Gauge the background contribution relative to the existing forecast.
    f4 = (c('local4') + 4) / (c('local3') + 40)
    n = c('core730')
    m = n * (c('core4yr') + 25 * f4) / (n + 25)
    background = -np.expm1(-7 * m / 730)
    x.extend([np.log1p(background / np.maximum(c('q4'), .005)),
              np.log1p(c('core30') / (1 + c('n3'))),
              np.log1p(n / (20 + c('n3'))),
              c('coreFrac') * np.minimum(n / 10, 1)])
    return np.column_stack(x)


def predict(train, y, test):
    def offset(frame):
        return logit(np.clip(frame[['q4', 'q5', 'q6']].to_numpy(float), 1e-8, 1 - 1e-8))

    if not len(train):
        return expit(offset(test))
    x = _features(train)
    net = train['net'].to_numpy(int)
    # Remove persistent network differences already reflected in the baseline.
    centers = np.tile(30 * x.mean(axis=0), (10, 1))
    np.add.at(centers, net, x)
    centers /= 30 + np.bincount(net, minlength=10)[:, None]
    x -= centers[net]
    scale = np.maximum(x.std(axis=0), .2)

    def design(a):
        z = np.clip(a / scale, -3, 3)
        return np.column_stack((np.ones(len(a)), z))

    x = design(x)
    base = offset(train)
    target = (np.asarray(y)[:, None] >= np.array([3.95, 4.95, 5.95]))
    penalty = np.full(x.shape[1], 180.)
    penalty[0] = 100.

    def objective(beta):
        z = base + np.einsum('ij,j->i', x, beta)[:, None]
        loss = np.sum(np.logaddexp(0, z) - target * z)
        residual = (expit(z) - target).sum(axis=1)
        grad = np.einsum('ij,i->j', x, residual)
        return loss + .5 * np.sum(penalty * beta**2), grad + penalty * beta

    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B',
                   options={'maxiter': 40})
    new = design(_features(test) - centers[test['net'].to_numpy(int)])
    shift = np.einsum('ij,j->i', new, fit.x)
    # A single odds multiplier preserves ordering for every case.
    return expit(offset(test) + np.clip(shift, -.85, .85)[:, None])
