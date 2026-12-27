import numpy as np


def forecast(x):
    """Update a magnitude-based productivity prior with M3+ counts and project Omori decay."""
    mag = np.clip(x["mag"].to_numpy(dtype=float), 0.0, 10.0)
    age = np.maximum(x["age"].to_numpy(dtype=float), 0.0)
    start = np.maximum(x["start"].to_numpy(dtype=float), age)
    n3 = np.maximum(x["n3"].to_numpy(dtype=float), 0.0)

    # Integrated (t + c)^(-p) exposure, normalized to the first week.
    c, q = 0.05, 0.1  # q = p - 1
    week = -np.expm1(-q * np.log1p(7.0 / c))
    seen = -np.expm1(-q * np.log1p(age / c)) / week
    future = (c / (start + c)) ** q * (-np.expm1(-q * np.log1p(7.0 / (start + c)))) / week

    # Gamma prior on first-week M3+ intensity, Gutenberg-Richter b = 1.
    mean = 3.0 * 10.0 ** (0.85 * (mag - 5.0))
    shape = 0.5
    rate = shape / mean + seen
    log_zero = -(shape + n3) * np.log1p(0.1 * future / rate)
    return np.clip(-np.expm1(log_zero), 0.0, 1.0)
