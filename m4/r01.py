import numpy as np

from m4.model import combine, separate


def propose(x, p):
    """Temper low-count M3-only risk with a Gamma–Poisson Omori forecast."""
    small, big = separate(p)
    count = (x.n3 - x.n4).to_numpy(float)
    age = x.age.to_numpy(float)
    start = x.start.to_numpy(float)

    # Integrate 1/(t+c) in days with a Gamma(shape=0.5, rate=1) prior.
    observed = np.log1p(age / 0.01)
    future = np.log1p(7.0 / (start + 0.01))
    risk = -np.expm1(-(count + 0.5) * np.log1p(future / (observed + 1.0)))
    weight = 4.0 / (4.0 + count)
    return combine(small - weight * np.maximum(small - risk, 0.0), big)
