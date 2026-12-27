"""Use the timing of better-detected events to check apparent rate changes."""

import numpy as np
from scipy.special import expit, logit


def _column(frame, name):
    return np.asarray(frame[name], dtype=float)


def _allocate(capacity, minimum, total):
    # A bin peak certifies at least one mark. Spread the remaining marks
    # over the unused places in bins known to contain such marks.
    room = np.maximum(capacity - minimum, 0)
    extra = np.maximum(total - minimum.sum(axis=1), 0)
    share = np.minimum(extra / np.maximum(room.sum(axis=1), 1), 1)
    return minimum + room * share[:, None]


def _features(frame):
    def col(name):
        return _column(frame, name)

    bins = np.column_stack([col(f'tBin{i}') for i in range(8)])
    peaks = np.column_stack([col(f'peakBin{i}') for i in range(8)])
    # Preserve the known M4 day split when estimating M3.45+ counts.
    daily = [col('d1_4'), col('n4') - col('d1_4')]
    large = []
    for day, total in enumerate(daily):
        window = slice(4 * day, 4 * day + 4)
        hit = (peaks[:, window] >= 3.95).astype(float)
        large.append(_allocate(bins[:, window] * hit, hit, total))
    hit = (peaks >= 3.45).astype(float)
    marked = _allocate(bins * hit, np.maximum(hit, np.hstack(large)), col('n35'))

    # Average the evidence from three nested late windows. The expected
    # shares use the same Omori clock as the supplied change statistics.
    frac = np.log(2.03 / np.array([1.03, 1.53, 1.78])) / np.log(2.03 / .03)

    def late(counts):
        return np.cumsum(counts[:, ::-1], axis=1)[:, [3, 1, 0]]

    def tilt(counts):
        mu = counts.sum(axis=1, keepdims=True) * frac
        z = (late(counts) - mu) / np.sqrt(.6 + mu * (1 - frac))
        return np.arcsinh(z).mean(axis=1)

    n, m = col('n3'), col('n35')
    tail = late(bins) / np.maximum(n[:, None], 1)
    # Under exchangeable marks the tail count is hypergeometric.
    var = (m * (n - m) / np.maximum(n - 1, 1))[:, None] * tail * (1 - tail)
    excess = (late(marked) - m[:, None] * tail) / np.sqrt(.4 + var)
    shift = .5 * (np.tanh(excess).mean(axis=1)
                  + np.tanh(col('trendM') * np.sqrt(n) / .9))
    rise = np.tanh(np.logaddexp(0, col('switchBF')) / 3)
    shell = col('shellEarly') + col('shellLate')
    background = np.minimum(shell, 2 * col('shellPrior') / 730)
    expected = .5 * background + frac[0] * (shell - background)
    outside = np.arcsinh((col('shellLate') - expected) / np.sqrt(1 + expected))

    # Pool the pre-seed mark distribution from broad to local catalogs.
    # For a complete exponential tail the two half-unit survival ratios
    # should agree. Disagreement allows for missing or rounded low marks.
    rates = np.array([10**-.5, .1, .01, .001])
    for area, strength in (('netall', 100), ('wide', 160), ('local', 80)):
        counts = np.column_stack([col(area + k) for k in ('35', '4', '5', '6')])
        rates = (counts + strength * rates) / (col(area + '3')[:, None] + strength)
    low = rates[:, 0]
    curvature = np.tanh(2 * np.log(low**2 / rates[:, 1]))
    # First crossings exclude all observed marks at or above the target.
    high = rates[:, 1:]
    chance = (low[:, None] - high) / np.maximum(1 - high, 1e-8)
    mu = n[:, None] * chance
    richness = np.arcsinh((m[:, None] - mu) / np.sqrt(.6 + mu * (1 - chance)))

    shared = np.column_stack([
        .07 * tilt(bins), .07 * tilt(marked), .08 * shift,
        .11 * rise * shift, .06 * curvature, .08 * rise * curvature,
        .07 * outside, .06 * rise,
    ])
    return np.clip(shared, -.2, .2), np.clip(.065 * richness, -.2, .2)


def _rows(frame, mask):
    i, j = np.nonzero(mask)
    shared, richness = _features(frame)
    return np.column_stack([shared[i], richness[i, j]])


def _fit(x, offset, target, group):
    # Separate nuisance intercepts absorb network-by-threshold calibration
    # drift. Eliminate these in the Newton step and discard after fitting.
    slope = np.zeros(x.shape[1])
    bias = np.zeros(group.max() + 1)
    for _ in range(5):
        p = expit(offset + bias[group] + np.einsum('ij,j->i', x, slope))
        score = target - p
        w = p * (1 - p)
        sg = np.bincount(group, score) - 6 * bias
        hg = np.bincount(group, w) + 6
        cross = np.column_stack([np.bincount(group, w * f) for f in x.T])
        grad = np.einsum('ij,i->j', x, score) - slope - cross.T @ (sg / hg)
        hess = np.einsum('ij,ik->jk', x * w[:, None], x) + np.eye(len(slope))
        hess -= cross.T @ (cross / hg[:, None])
        step = np.linalg.solve(hess, grad)
        slope += step
        bias += np.clip((sg - cross @ step) / hg, -1., 1.)
    return slope


def predict(train, y, test):
    cuts = np.array([3.95, 4.95, 5.95])

    def baseline(frame):
        prob = np.column_stack([_column(frame, k) for k in ('r4', 'r5', 'r6')])
        peak = np.maximum(_column(frame, 'mag'), _column(frame, 'maxmag'))
        return np.clip(prob, 1e-10, 1 - 1e-10), peak[:, None] < cuts

    r, eligible = baseline(train)
    result, apply = baseline(test)
    if eligible.any() and apply.any():
        i, j = np.nonzero(eligible)
        groups = np.unique(_column(train, 'net')[i], return_inverse=True)[1] * 3 + j
        p = r[eligible]
        x = _rows(train, eligible)
        center = np.average(x, axis=0, weights=p * (1 - p))
        x = np.column_stack([np.full(len(x), .065), x - center])
        coef = _fit(x, logit(p), np.asarray(y)[i] >= cuts[j], groups)
        z = _rows(test, apply) - center
        delta = .065 * coef[0] + np.einsum('ij,j->i', z, coef[1:])
        result[apply] = expit(logit(result[apply]) + .45 * np.tanh(delta / .45))
    return np.minimum.accumulate(result, axis=1)
