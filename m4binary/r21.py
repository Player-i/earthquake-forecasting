import numpy as np


def shift(x, p):
    """Boost M3-only histories when learned odds exceed GR-thinned Poisson odds."""
    n3 = x["n3"].to_numpy(dtype=float)
    n4 = x["n4"].to_numpy(dtype=float)
    learned = x["climbed4"].to_numpy(dtype=float)
    eligible = (n3 > 0) & (n4 == 0) & (learned > 0) & (learned <= 1)
    out = np.zeros(len(x), dtype=float)

    # With b = 1, one in ten M3+ events reaches M4+ at equal exposure.
    baseline = -np.expm1(-0.1 * n3[eligible])
    risk = learned[eligible]
    # Twice the normalized odds difference is bounded and locally log-odds scaled.
    above = risk > baseline
    gain = np.zeros_like(risk)
    a, b = risk[above], baseline[above]
    gain[above] = 2 * (a - b) / (a * (1 - b) + b * (1 - a))
    out[eligible] = gain
    return out
