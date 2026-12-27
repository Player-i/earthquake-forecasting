import numpy as np


def shift(x, p):
    """Boost active, well-recorded swarms with an unusually long absence of M4s."""
    n3 = x["n3"].fillna(0).to_numpy(dtype=float).clip(min=0)
    n4 = x["n4"].to_numpy(dtype=float)
    age = x["age"].fillna(np.inf).to_numpy(dtype=float).clip(min=0)
    mcat = x["mcat"].fillna(np.inf).to_numpy(dtype=float)

    # With b=1 each M3+ mark has a 10% chance of reaching M4.
    surprise = -n3 * np.log1p(-0.1)
    activity = n3 / (n3 + age + 1.0)
    completeness = np.power(10.0, -np.maximum(mcat - 3.0, 0.0))
    return (n4 == 0) * np.log1p(surprise) * activity * completeness
