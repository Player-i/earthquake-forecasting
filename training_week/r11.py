import numpy as np


def forecast(x):
    """Tilt ETAS odds by excess secondary productivity of M4+ aftershock marks."""
    p = np.asarray(x["p0"], dtype=float)
    n4, n5, n6, n7 = (np.asarray(x[k], dtype=float)
                      for k in ("n4", "n5", "n6", "n7"))

    # Each magnitude unit multiplies triggering productivity by 10**0.8.
    # Use nested count increments, saturating at M7.
    q = 10**0.8
    marked = n4 + (q - 1) * (n5 + q * n6 + q**2 * n7)
    # Center on the expected productivity given n4 under a b=1 mark law.
    expected = n4 * (1 + (q - 1) * (0.1 + q * 0.01 + q**2 * 0.001))
    # Dilute with the mainshock contribution and temper for overlap with ETAS.
    primary = q ** (np.asarray(x["mag"], dtype=float) - 4)
    tilt = np.sqrt((primary + marked) / (primary + expected))
    return p * tilt / (1 - p + p * tilt)
