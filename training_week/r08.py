import numpy as np


def forecast(x):
    """Pool learned and raw ETAS risks using early M4-equivalent activity."""
    p0 = np.asarray(x["p0"], dtype=float)
    raw = np.asarray(x["etas"], dtype=float)
    n3 = np.asarray(x["n3"], dtype=float)
    n4 = np.asarray(x["n4"], dtype=float)

    # Average direct counts and a b=1 Gutenberg-Richter proxy, since
    # the nested catalogs measure the same activity and M3 coverage varies.
    activity = 0.5 * (n4 + 0.1 * n3)
    weight = 0.5 * activity / (activity + 2.0)
    return np.clip((1.0 - weight) * p0 + weight * raw, 0.0, 1.0)
