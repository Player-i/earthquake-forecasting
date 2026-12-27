import numpy as np


def forecast(x):
    """Gamma-Poisson Omori forecast using early M4+ counts and mainshock productivity."""
    mag = np.asarray(x["mag"], dtype=float)
    count = np.asarray(x["n4"], dtype=float)
    age = np.asarray(x["age"], dtype=float)
    start = np.asarray(x["start"], dtype=float)

    # Integrated modified Omori rate with p = 1.1 and c = 0.02 days.
    def exposure(lo, hi):
        return ((lo + 0.02) ** -0.1 - (hi + 0.02) ** -0.1) / 0.1

    # Prior mean of two early M4+ events for an M6 mainshock.
    mean = 2.0 * 10.0 ** (0.9 * (mag - 6.0))
    shape = 0.6
    rate = shape / mean + exposure(0.0, age) / exposure(0.0, 2.0)
    future = exposure(start, start + 7.0) / exposure(0.0, 2.0)
    return -np.expm1(-(shape + count) * np.log1p(future / rate))
