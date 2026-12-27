import numpy as np


def shift(x, p):
    """Allow for triggering from rupture segments beyond the observation radius."""
    mag = np.asarray(x["mag"], dtype=float)
    radius = np.asarray(x["radius"], dtype=float)
    # Wells & Coppersmith (1994), subsurface rupture length in km, all slip types.
    half_length = 0.5 * 10.0 ** (0.59 * mag - 2.44)
    overlap = half_length / (half_length + np.maximum(radius, 0.0))
    # Local counts help resolve productivity even in a narrow aperture.
    counts = np.asarray(x["n3"], dtype=float) + np.asarray(x["n4"], dtype=float)
    uncertainty = 1.0 / np.sqrt(1.0 + np.maximum(counts, 0.0))
    incoming = overlap * (0.45 + 0.45 * uncertainty)
    dilution = 0.15 * (1.0 - overlap) ** 2
    return np.nan_to_num(incoming - dilution).ravel()
