import numpy as np


def forecast(x):
    """Predict weekly M4+ occurrence from a gamma-mixed Omori productivity rate."""
    age = np.maximum(np.asarray(x.age, dtype=float), 0.0)
    start = np.maximum(np.asarray(x.start, dtype=float), age)
    mag = np.clip(np.asarray(x.mag, dtype=float), 0.0, 10.0)
    n3 = np.asarray(x.n3, dtype=float)
    n4 = np.asarray(x.n4, dtype=float)

    # Broad gamma prior on the M3+ rate per unit of logarithmic time.
    shape = 0.4
    mean = 0.02 * 10.0 ** (0.8 * (mag - 3.0))
    c = 0.05
    exposure = np.log(age + c) - np.log(c)
    week = np.log1p(7.0 / (start + c))

    # Shrink the observed M4+ fraction toward Gutenberg-Richter b = 1.
    fraction = (n4 + 3.0) / (n3 + 30.0)
    rate = shape / mean + exposure
    # Integrate out productivity using the negative binomial zero probability.
    log_zero = -(shape + n3) * np.log1p(week * fraction / rate)
    return np.clip(-np.expm1(log_zero), 0.0, 1.0)
