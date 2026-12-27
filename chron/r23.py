import numpy as np


def forecast(x):
    """Adjust weekly ETAS hazard for excess productivity of the largest catalog event."""
    p = np.clip(x.climbed4.to_numpy(dtype=float), 0.0, 1.0 - 1e-15)
    n = np.maximum(x.n3.to_numpy(dtype=float), 1.0)
    largest = x.cat_maxmag.to_numpy(dtype=float)
    mag = x.mag.to_numpy(dtype=float)

    # Under b=1 Gutenberg-Richter, the typical M3+ maximum grows as log10(n).
    typical = 3.0 + np.log10(n) + 0.25
    # Compare secondary productivity with the mainshock on an alpha=0.8 scale.
    observed = 10.0 ** (0.8 * np.clip(largest - mag, -10.0, 0.5))
    expected = 10.0 ** (0.8 * np.clip(typical - mag, -10.0, 0.5))
    # Shrink because the catalog can contain foreshocks and ETAS uses magnitudes.
    factor = ((1.0 + observed) / (1.0 + expected)) ** 0.25
    return -np.expm1(factor * np.log1p(-p))
