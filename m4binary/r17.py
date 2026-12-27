import numpy as np


def shift(x, p):
    """Thin the implied Poisson rate above M4 using Gutenberg–Richter b=1."""
    mc = x["mcat"].to_numpy(dtype=float)
    missing = (x["n4"].to_numpy() == 0) & np.isfinite(mc) & (mc > 4)
    delta = np.zeros(len(x))
    rate = -np.log1p(-np.clip(np.asarray(p)[missing], 1e-12, 1 - 1e-12))
    retained = 10.0 ** (4 - mc[missing])
    delta[missing] = np.log(np.expm1(rate * retained)) - np.log(np.expm1(rate))
    return delta
