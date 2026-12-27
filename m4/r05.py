import numpy as np

from m4.model import combine, separate


def propose(x, p):
    """Raise conditional M3-only risk when the full M3+ count implies persistence."""
    small, big = separate(p)
    n = x.n3.to_numpy(float)
    observed = np.log1p(x.age.to_numpy(float) / 0.01)
    future = np.log1p(7.0 / (x.start.to_numpy(float) + 0.01))

    # Gamma(0.5, 1) Omori productivity. With b=1, conditioning on no
    # M4+ adds a tenth of the coming week's exposure to the posterior rate.
    rate = 1.0 + observed + 0.1 * future
    risk = -np.expm1(-(n + 0.5) * np.log1p(0.9 * future / rate))
    weight = np.maximum(n - 2.0, 0.0) / (n + 3.0)
    return combine(small + weight * np.maximum(risk - small, 0.0), big)
