import numpy as np


def shift(x, p):
    """Reward broad footprints and discount sparse activity at intermediate radii."""
    radius = np.maximum(x["radius"].fillna(10).to_numpy(dtype=float), 10.0)
    excess_sq = (radius / 10.0 - 1.0) ** 2
    broad = excess_sq / (excess_sq + 9.0)
    intermediate = 4.0 * excess_sq / (1.0 + excess_sq) ** 2

    prob = np.clip(np.asarray(p, dtype=float).reshape(-1), 0.0, 1.0 - 1e-12)
    weekly_rate = -np.log1p(-prob)
    density = weekly_rate * (10.0 / radius) ** 2
    sparse = 0.04 / (0.04 + density)
    return 1.5 * broad - intermediate * sparse
