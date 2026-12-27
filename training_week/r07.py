import numpy as np


def forecast(x):
    """Tilt baseline hazard by a shrunk Gutenberg–Richter slope from M4+ and M5+ counts."""
    p = np.asarray(x["p0"], dtype=float)
    n4 = np.asarray(x["n4"], dtype=float)
    n5 = np.asarray(x["n5"], dtype=float)
    # A b=1 prior contributes 20 M4+ events, of which two reach M5.
    b = -np.log10((n5 + 2.0) / (n4 + 20.0))
    # Larger aftershocks can seed additional generations of triggering.
    multiplier = 10.0 ** (0.25 * (1.0 - b))
    return 1.0 - (1.0 - p) ** multiplier
