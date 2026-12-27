import numpy as np

from m4.model import combine, separate


def propose(x, p):
    """Temper M4+ odds for unusually productive, small-event dominated sequences."""
    small, big = separate(p)
    mag, mc, age, n, m = x[["mag", "mcat", "age", "n3", "n4"]].to_numpy(float).T

    # Båth's gap, b=1 and the observed fraction of one year's Omori exposure.
    exposure = np.log1p(age / 0.01) / np.log1p(365 / 0.01)
    expected = exposure * 10.0 ** (mag - 1.2 - np.maximum(3.0, mc))
    excess = np.maximum(np.log((n + 3) / (expected + 3)), 0)

    # Shrink the M4+ deficit toward zero by one expected large event.
    typical = n * 10.0 ** np.clip(mc - 4, -1, 0)
    deficit = np.maximum(typical - m, 0) / (1 + typical)
    moderate = 1 / (1 + 10.0 ** (mag - 6))
    factor = np.exp(-moderate * deficit * np.minimum(excess, np.log(4)))
    return combine(small, big * factor / (1 - big + big * factor))
