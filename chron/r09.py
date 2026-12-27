import numpy as np


def forecast(x):
    """Discount weekly M4+ hazard when the rupture extends beyond the forecast circle."""
    mag = np.clip(x["mag"].to_numpy(dtype=float), 0.0, 10.0)
    radius = np.maximum(x["radius"].to_numpy(dtype=float), 0.01)
    length = 10.0 ** (-2.44 + 0.59 * mag)  # Wells–Coppersmith subsurface length in km
    # Smooth approximation to the fraction of a centered rupture inside the circle.
    fraction = 1.0 / np.hypot(1.0, (0.5 * length) / radius)
    # Temper the correction because observed local activity already reflects some loss.
    p = np.clip(x["climbed4"].to_numpy(dtype=float), 0.0, 1.0 - 1e-12)
    return -np.expm1(np.sqrt(fraction) * np.log1p(-p))
