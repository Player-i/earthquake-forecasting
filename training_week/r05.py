import numpy as np


def forecast(x):
    """Blend learned ETAS with a Båth-law maximum prior scaled by Omori decay."""
    mag = np.asarray(x["mag"], dtype=float)
    start = np.asarray(x["start"], dtype=float)
    p0 = np.asarray(x["p0"], dtype=float)

    # Treat the typical largest aftershock as the median annual maximum.
    # A Poisson count above that magnitude has mean log(2), with b = 1.
    annual_m4 = np.log(2.0) * 10.0 ** (mag - 1.2 - 4.0)
    c = 0.02
    week_share = np.log1p(7.0 / (start + c)) / np.log1p(365.0 / c)
    prior = -np.expm1(-annual_m4 * week_share)
    return 0.85 * p0 + 0.15 * prior
