import numpy as np


def shift(x, p):
    """Reduce sequence productivity near the free surface, averaging over 4 km depth error."""
    z = np.maximum(x["depth"].to_numpy(dtype=float), 0.0)
    # Gaussian confinement deficit with an 8 km scale, blurred by location error.
    width = np.hypot(8.0, 4.0)
    deficit = (8.0 / width) * np.exp(-0.5 * (z / width) ** 2)
    activity = np.maximum(x["n3"].to_numpy(dtype=float), 0.0) + np.maximum(
        x["n4"].to_numpy(dtype=float), 0.0
    )
    return np.nan_to_num(np.log1p(-0.6 * deficit * activity / (1.0 + activity)))
