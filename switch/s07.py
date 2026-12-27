"""Omori restarts and conditional magnitude extremes as corrections to r."""

import numpy as np
from scipy.special import expit, logit, softmax


_CUT = np.array([3.95, 4.95, 5.95])


def _renewal(bins):
    # Condition on the total count. Each alternative moves part of the
    # productivity to a second Omori process at an interior bin boundary.
    edges = np.arange(9) / 4
    elapsed = np.maximum(edges[None, :] - edges[:-1, None], 0)
    mass = np.log1p(elapsed / .03)
    profiles = np.diff(mass) / mass[:, -1:]
    future = np.log1p(7 / (.03 + elapsed[:, -1])) / mass[:, -1]
    fraction = np.array([.2, .5, .8])[:, None, None]
    ratios = 1 + fraction * (profiles[1:] / profiles[0] - 1)
    gain = 1 + fraction[:, :, 0] * (future[1:] / future[0] - 1)
    ll = np.einsum('ij,abj->iab', bins, np.log(ratios)).reshape(len(bins), 21)
    # Give the unchanged clock three times the combined alternative mass.
    posterior = softmax(np.column_stack((np.zeros(len(bins)), ll - np.log(63))), axis=1)
    return np.einsum('ij,j->i', posterior[:, 1:], np.log(gain.ravel()))


def _features(frame):
    def col(name):
        return frame[name].to_numpy(dtype=float)[:, None]

    r = np.column_stack([col('r' + k) for k in '456'])
    offset = logit(np.clip(r, 1e-10, 1 - 1e-10))
    first = np.maximum(col('mag'), col('maxmag')) < _CUT
    bins = np.column_stack([col('tBin' + str(j)) for j in range(8)])
    late_peak = np.maximum.reduce([col('peakBin' + str(j)) for j in range(4, 8)])
    renewal = 2 * _renewal(bins)[:, None]

    # Exponential scale of the magnitude excess, pooled over nested regions.
    def scale(prefix, suffix, mean, prior, strength):
        n = col(prefix + suffix)
        sample = np.clip(col(prefix + mean) - 2.95, .15, 1.)
        return (n * sample + strength * prior) / (n + strength)

    network = scale('netall', '3', 'avg', .434, 200)
    wide = scale('wide', '3', 'avg', network, 120)
    local = scale('local', '3', 'avg', wide, 60)
    near = scale('near', '730', 'M3mean', local, 30).clip(.25, .8)

    # In a first-crossing case each mark is truncated at the target. Under
    # independent marks the conditional CDF of the maximum is uniform.
    limit = _CUT - 2.95
    survival = first * np.exp(-limit / near)
    mass = 1 - survival

    def extreme(peak, count):
        cdf = -np.expm1(-np.maximum(peak - 2.95, 0) / near) / mass
        return np.where(count > 0, 3.46 * (cdf.clip(0, 1) ** count - .5), 0.)

    n = col('n3')
    peak = extreme(col('maxmag'), n)
    late = extreme(late_peak, bins[:, 4:].sum(axis=1, keepdims=True))
    mean = near - limit * survival / mass
    sd = np.sqrt(near ** 2 - limit ** 2 * survival / mass ** 2)
    shift = (col('avgmag') - 2.95 - mean) * np.sqrt(np.minimum(n, 30)) / sd
    terms = [renewal, peak, late, shift.clip(-3, 3), renewal * late,
             5 * np.log(near / network), .4 * offset.clip(-12, 8)]
    return offset, first, np.stack(np.broadcast_arrays(*terms), axis=-1)


def predict(train, y, test):
    """Fit a single regularized Fisher step with shared slopes across targets."""
    if len(test) == 0:
        return np.empty((0, 3))
    base, first, x = _features(train)
    risk = expit(base)
    residual = (np.asarray(y)[:, None] >= _CUT) - risk
    variance = risk * (1 - risk)
    net = train['net'].to_numpy(dtype=int)
    h = np.eye(x.shape[-1]) * 160
    score = np.zeros(len(h))
    centers = np.zeros((3, 2, len(h)))
    intercept = np.zeros(3)
    for k in range(3):
        for flag, strength in [(False, .4), (True, 1.)]:
            use = first[:, k] == flag
            if not use.any():
                continue
            w, e, a = variance[use, k], residual[use, k], x[use, k]
            centers[k, int(flag)] = np.einsum('i,ij->j', w, a) / w.sum()
            if flag:
                intercept[k] = e.sum() / (w.sum() + 250)
            # Profile out network intercepts for slope estimation only.
            group = net[use]
            total = np.bincount(group, weights=w)
            for j in range(len(h)):
                sums = np.bincount(group, weights=w * a[:, j])
                a[:, j] -= sums[group] / total[group]
            score += strength * np.einsum('i,ij->j', e, a)
            h += strength ** 2 * np.einsum('i,ij,ik->jk', w, a, a)

    coef = np.linalg.solve(h, score)
    base, first, x = _features(test)
    x -= centers[np.arange(3), first.astype(int)]
    delta = np.einsum('ijk,k->ij', x, coef) * np.where(first, 1., .4)
    corrected = expit(base + np.clip(delta + intercept * first, -.45, .45))
    return np.minimum.accumulate(corrected, axis=1)
