import numpy as np


def forecast(x):
    """Blend learned ETAS with a count forecast amplified by within-week triggering."""
    base = np.clip(x["v5294"].to_numpy(dtype=float), 0, 1 - 1e-12)
    etas = np.clip(x["climbed4"].to_numpy(dtype=float), 0, 1 - 1e-12)
    t = np.maximum(x["start"].to_numpy(dtype=float), 0) + 0.02

    # Approximate the first generation's arrival density by an Omori decay.
    # Each subsequent generation has less time left to trigger descendants.
    u = (np.arange(14) + 0.5) * 0.5
    weights = 1 / (t[:, None] + u)
    gain = np.ones_like(u)
    generation = np.ones_like(u)
    for k in range(1, 7):
        # Integrated Omori kernel with p=1.15, c=0.02 d and branching ratio 0.6.
        generation *= 0.6 * (1 - (1 + (7 - u) / (0.02 * k)) ** -0.15)
        gain += generation
    amplification = (weights @ gain) / weights.sum(axis=1)

    # Give the explicit cascade limited weight since ETAS already includes it.
    log_survival = 0.75 * np.log1p(-etas) + 0.25 * amplification * np.log1p(-base)
    return np.clip(-np.expm1(log_survival), 0, 1)
