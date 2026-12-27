import numpy as np


def forecast(x):
    """Combine weekly M4+ survival across a main sequence and overlapping M5+ clusters."""
    p = np.clip(np.asarray(x.climbed4, dtype=float), 0.0, 1.0 - 1e-12)
    mag = np.asarray(x.mag, dtype=float)
    # Approximate secondary productivity by magnitude bin, capped at the parent rate.
    relative = np.zeros_like(p)
    for level, count in ((5, x.n5 - x.n6), (6, x.n6 - x.n7), (7, x.n7)):
        relative += np.asarray(count, dtype=float) * np.power(
            10.0, 0.8 * np.clip(level + 0.3 - mag, -12.0, 0.0)
        )
    # Attribute only the secondary share of the hazard to additional clusters,
    # as the pooled sequence estimate already includes their observed events.
    extra = relative / (1.0 + relative)
    return -np.expm1((1.0 + extra) * np.log1p(-p))
