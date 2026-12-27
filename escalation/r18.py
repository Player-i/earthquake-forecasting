"""Local empirical corrections to the Gamma-Poisson forecast.

Overlapping grids form neighborhoods on physical scales. Each cell gets a
Gaussian random intercept on the log odds scale, fitted by penalized
likelihood. Shared cells estimate changes in activity across magnitudes.
Separate cells at each threshold compare already-crossed sequences with
each other and still-quiet sequences with each other. Sparse cells shrink
toward the shared forecast, and unseen cells contribute zero.
"""

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, logit


def predict(train, y, test):
    n = len(train)
    size = n + len(test)

    def col(name):
        a = np.concatenate((np.asarray(train[name], float),
                            np.asarray(test[name], float)))
        return np.nan_to_num(a, nan=0., posinf=1e6, neginf=0.)

    base = np.column_stack([col(key) for key in ('p4', 'p5', 'p6')])
    base = np.clip(base, 1e-10, 1. - 1e-10)
    if not n or not len(test):
        return np.minimum.accumulate(base[n:], axis=1)

    rows = np.arange(size)

    def cells(sd, *axes, shifts=3):
        # Averaging shifted grids smooths the discontinuities at cell edges.
        parts = []
        for j in range(shifts):
            key = np.zeros(size, dtype=np.int64)
            for i, x in enumerate(axes):
                shift = ((j * (-1)**i + .5) % shifts) / shifts
                b = np.clip(np.floor(x + shift), -120, 120).astype(np.int64)
                key = key * 257 + b
            support = np.unique(key[:n])
            idx = np.minimum(np.searchsorted(support, key), len(support) - 1)
            value = (support[idx] == key) * (sd / np.sqrt(shifts))
            parts.append(sparse.csr_matrix((value, (rows, idx)),
                                           shape=(size, len(support))))
        return sparse.hstack(parts, format='csr')

    mag = col('mag') / .8
    count = np.log1p(col('n3')) / 1.2
    big = np.log1p(col('n4')) / .95
    depth = np.log1p(col('depth').clip(0) / 15)
    delay = np.log1p((col('start') - col('age')).clip(0))
    common = [
        cells(.7, shifts=1), cells(.42, mag), cells(.55, count),
        cells(.36, big), cells(.28, depth), cells(.23, delay),
        cells(.22, np.log1p(col('radius')) / .65),
        cells(.32, mag, count), cells(.30, count, big),
        cells(.35, (col('n5') > 0).astype(float), shifts=1),
    ]
    if 'recent' in train:
        late = (col('n3') - col('d1')).clip(0)
        late4 = (col('n4') - col('d1_4')).clip(0)
        common.extend([
            cells(.42, np.log1p(late)),
            cells(.34, np.log1p(5 * col('recent'))),
            cells(.32, np.log1p(late4)),
            cells(.29, np.log((late + .5) / (col('n3') + 2))),
            cells(.25, col('last') / .7),
            cells(.30, (col('maxmag') - col('mag')) / .8),
            cells(.24, col('radial') / .35),
            cells(.22, col('avgmag') / .45),
        ])
    shared = sparse.hstack(common, format='csr')

    individual = []
    for k, scale in zip((4, 5, 6), (1., 1., .65)):
        # Keep the two states disjoint at every shift of the grid.
        crossed = (col('n' + str(k)) > 0).astype(float)
        local = [cells(.45, shifts=1), cells(.32, crossed, shifts=1),
                 cells(.25, mag, crossed), cells(.25, count, crossed),
                 cells(.26, mag, count, crossed), cells(.2, big)]
        individual.append(scale * sparse.hstack(local, format='csr'))

    def design(s):
        return sparse.hstack((sparse.vstack([shared[s]] * 3),
                              sparse.block_diag([a[s] for a in individual])),
                             format='csr')

    X = design(slice(0, n))
    offset = logit(base[:n].T.ravel())
    labels = np.asarray(y, float).T.ravel()

    def objective(w):
        logits = offset + X @ w
        loss = np.sum(np.logaddexp(0., logits) - labels * logits)
        grad = X.T @ (expit(logits) - labels)
        return loss + .5 * np.sum(w * w), grad + w

    fit = minimize(objective, np.zeros(X.shape[1]), jac=True, method='L-BFGS-B',
                   options={'maxiter': 45, 'ftol': 1e-8})
    correction = (design(slice(n, None)) @ fit.x).reshape(3, -1).T
    p = expit(logit(base[n:]) + correction)
    return np.minimum.accumulate(np.clip(p, 1e-10, 1. - 1e-10), axis=1)
