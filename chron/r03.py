import numpy as np


def forecast(x):
    """Thin Omori-projected counts to M4+ using completeness and a unit Gutenberg–Richter slope."""
    age = np.clip(x["age"].to_numpy(dtype=float), 1e-6, 1e8)
    start = np.clip(x["start"].to_numpy(dtype=float), age, 1e8)
    count = np.clip(x["n3"].to_numpy(dtype=float), 1, 1e12)
    threshold = np.clip(x["mcat"].to_numpy(dtype=float), 3, 8)

    # Integrate a 1/(t+c) rate over observed and future intervals, in days.
    observed = np.log1p(age / 0.05)
    future = np.log1p(7.0 / (start + 0.05))
    # Above M4 completeness, extrapolate down to include missed M4 events.
    ratio = 10.0 ** (threshold - 4.0) * future / observed
    # Average the Poisson zero-event probability over a Jeffreys-prior posterior.
    return -np.expm1(-(count + 0.5) * np.log1p(ratio))
