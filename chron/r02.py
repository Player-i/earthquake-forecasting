import numpy as np


def forecast(x):
    """Predict weekly M4+ occurrence under an Omori process with Gamma productivity."""
    age = np.maximum(x["age"].to_numpy(dtype=float), 0.0)
    start = np.maximum(x["start"].to_numpy(dtype=float), age)
    count = np.maximum(x["n4"].to_numpy(dtype=float), 0.0)
    mag = np.clip(x["mag"].to_numpy(dtype=float), 0.0, 10.0)

    # Integrate (1 + t/c)^(-1.1) up to a common scale.
    c = 0.05
    observed = -np.expm1(-0.1 * (np.log(age + c) - np.log(c)))
    future = (c / (start + c)) ** 0.1 * -np.expm1(-0.1 * np.log1p(7 / (start + c)))
    day_one = -np.expm1(-0.1 * np.log1p(1 / c))

    # Broad Gamma prior with magnitude-dependent mean first-day count.
    shape = 0.5
    mean_first_day = 0.25 * 10 ** (0.8 * (mag - 5))
    rate = shape * day_one / mean_first_day
    log_zero = -(shape + count) * np.log1p(future / (rate + observed))
    return np.clip(-np.expm1(log_zero), 0.0, 1.0)
