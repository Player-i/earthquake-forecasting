import numpy as np

from m4.model import combine, separate


def propose(x, p):
    """Raise conditional M3-only persistence for excess low-magnitude reports."""
    small, big = separate(p)
    n, total, floor, mc, age, start = x[
        ["n3", "cat_count", "min_mag", "mcat", "age", "start"]
    ].to_numpy(float).T

    # With b=1, convert excess reports to M3+ equivalents. Half weight
    # and cap the increment at the observed count because foreshocks can enter.
    fraction = 10.0 ** np.clip(np.maximum(floor, mc) - 3, -3, 0)
    excess = np.clip(total * fraction - n, 0, n)
    extra = 0.5 * (1 - fraction) * excess

    # Gamma–Omori predictive survival conditional on no M4+ next week.
    past = np.log1p(age / 0.01)
    future = np.log1p(7 / (start + 0.01))
    exposure = np.log1p(0.9 * future / (1 + past + 0.1 * future))
    return combine(1 - (1 - small) * np.exp(-extra * exposure), big)
