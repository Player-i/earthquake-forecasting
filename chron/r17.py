import numpy as np


def forecast(x):
    """Soften M4 threshold counts for magnitude error and tenth-unit rounding."""
    p = np.clip(np.asarray(x.climbed4, dtype=float), 0, 1 - 1e-15)
    n3 = np.asarray(x.n3, dtype=float)
    n4 = np.asarray(x.n4, dtype=float)
    n5 = np.asarray(x.n5, dtype=float)

    # Approximate threshold crossings under b=1 and 0.1 magnitude RMS error.
    # A uniform rounding error adds variance 0.1**2 / 12.
    sigma = np.hypot(0.1, 0.1 / np.sqrt(12))
    crossing = np.log(10) * sigma / np.sqrt(2 * np.pi)
    # Balance crossings in the expected 10:1 ratio of adjacent magnitude bins.
    # Disable the correction where M3 completeness is poor.
    weight = np.clip((4 - np.asarray(x.mcat, dtype=float)), 0, 1)
    delta = crossing * ((n3 - n4) / 10 - (n4 - n5))
    ratio = 1 + weight * delta / (1 + n4)
    return -np.expm1(np.log1p(-p) * np.sqrt(np.clip(ratio, 0.5, 2)))
