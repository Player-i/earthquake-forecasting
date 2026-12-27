import numpy as np


def forecast(x):
    """Average weekly M4+ probabilities over plausible Omori decay powers."""
    age = np.clip(np.asarray(x.age, dtype=float), 1e-8, 1e8)
    start = np.clip(np.asarray(x.start, dtype=float), 0, 1e8)
    base = np.clip(np.asarray(x.climbed4, dtype=float), 0, 1 - 1e-15)
    hazard = -np.log1p(-base)

    # Match cumulative activity through cutoff for each decay power.
    # Integrate (t + c)^(-p) with a common early-time offset of 0.01 day.
    q = 1 - np.array([0.9, 1.1, 1.3])[:, None]
    past = np.expm1(q * np.log1p(age / 0.01))
    future = np.exp(q * np.log1p(start / 0.01)) * np.expm1(
        q * np.log1p(7 / (start + 0.01))
    )
    transfer = future / past
    # Treat the learned hazard as the central p=1.1 scenario.
    probs = -np.expm1(-hazard * (transfer / transfer[1]))
    return np.average(probs, axis=0, weights=[1, 2, 1])
