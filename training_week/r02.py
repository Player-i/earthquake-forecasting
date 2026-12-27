import numpy as np


def forecast(x):
    """Thin an Omori M3+ forecast by the beta-binomial posterior mean M4+ fraction."""
    n3 = np.asarray(x["n3"], dtype=float)
    n4 = np.asarray(x["n4"], dtype=float)
    age = np.asarray(x["age"], dtype=float)
    start = np.asarray(x["start"], dtype=float)

    # A b=1 Gutenberg-Richter prior gives one M4+ per ten M3+ events.
    fraction = (n4 + 1.0) / (n3 + 10.0)
    # Integrate the p=1 Omori rate over the future and observed windows.
    c = 0.03  # days
    future_n3 = n3 * np.log1p(7.0 / (start + c)) / np.log1p(age / c)
    return -np.expm1(-future_n3 * fraction)
