import numpy as np


def shift(x, p):
    """Raise M4+ odds for productive swarms with a deficit of large aftershocks."""
    n3 = x["n3"].fillna(0).to_numpy(dtype=float).clip(min=0)
    n4 = x["n4"].fillna(x["n3"]).to_numpy(dtype=float).clip(min=0)
    mag = x["mag"].to_numpy(dtype=float)
    mc = x["mcat"].to_numpy(dtype=float)
    count = x["cat_count"].fillna(0).to_numpy(dtype=float).clip(min=0)

    # Båth's magnitude gap and b=1 give a reference M3+ productivity.
    expected = 10.0 ** (mag - 1.2 - 3.0)
    excess = np.maximum(n3 - expected, 0.0) / np.maximum(n3, 1.0)
    reserve = excess * np.maximum(0.1 * n3 - n4, 0.0)
    radius_growth = np.cbrt(1.0 + reserve) - 1.0

    quality = count / (count + 10.0) * 10.0 ** (-np.maximum(mc - 3.0, 0.0))
    return np.nan_to_num(quality * radius_growth * np.exp(-n4), nan=0.0)
