import numpy as np


def forecast(x):
    """Blend learned weekly risk with an Omori rate corrected for missing M3 events."""
    age = np.maximum(x["age"].to_numpy(dtype=float), 0.0)
    start = np.maximum(x["start"].to_numpy(dtype=float), age)
    n3 = x["n3"].to_numpy(dtype=float)
    # Gutenberg-Richter b=1, limiting extrapolation to the target magnitude.
    missing_band = np.clip(x["mcat"].to_numpy(dtype=float) - 3.0, 0.0, 1.0)
    observed_m4_rate = n3 * 10.0 ** (missing_band - 1.0)
    # Integrate p=1 Omori decay with a small early-time offset.
    exposure = np.log1p(np.maximum(age, 0.01) / 0.05)
    weekly = np.log1p(7.0 / (start + 0.05))
    count_risk = -np.expm1(-observed_m4_rate * (weekly / exposure))
    learned = np.clip(x["climbed4"].to_numpy(dtype=float), 0.0, 1.0)
    return 0.75 * learned + 0.25 * count_risk
