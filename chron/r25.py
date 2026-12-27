import numpy as np


def forecast(x):
    """Average Omori posterior predictions over log-spaced short-time offsets."""
    age = np.maximum(x["age"].to_numpy(dtype=float), 1e-8)
    start = np.maximum(x["start"].to_numpy(dtype=float), age)
    n = np.maximum(x["n3"].to_numpy(dtype=float), 1.0)

    # With a scale-invariant productivity prior, the count alone leaves
    # the offset prior unchanged and gives a Gamma(n, exposure) posterior.
    offsets = np.geomspace(0.001, 0.3, 9)
    probability = np.zeros_like(age)
    for c in offsets:
        exposure = np.log1p(age / c)
        future = np.log1p(7.0 / (start + c))
        # Gutenberg-Richter b = 1 thins M3+ events to M4+ at a rate of 0.1.
        probability -= np.expm1(-n * np.log1p(0.1 * future / exposure))
    return np.clip(probability / offsets.size, 0.0, 1.0)
