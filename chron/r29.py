import numpy as np


def forecast(x):
    """Discount weekly M4+ hazard for Omori decay between cutoff and forecast start."""
    age = np.maximum(np.asarray(x["age"], dtype=float), 0.0)
    start = np.maximum(np.asarray(x["start"], dtype=float), age)
    p = np.clip(np.asarray(x["climbed4"], dtype=float), 0.0, 1.0 - 1e-15)

    # Integrate a 1/(t+c) rate over the delayed and immediate seven-day windows.
    c = 0.05
    ratio = np.log1p(7.0 / (start + c)) / np.log1p(7.0 / (age + c))
    return -np.expm1(ratio * np.log1p(-p))
