import numpy as np

from m4.model import combine, separate


def propose(x, p):
    """Discount conditional M3-only hazard for incomplete reporting below M4."""
    small, big = separate(p)
    mc = x.mcat.to_numpy(float)
    mc = np.where(np.isfinite(mc), mc, 3.0)

    # Fraction of M3–4 marks below Mcat under Gutenberg–Richter with b=1.
    missing = (1 - 10.0 ** (-np.clip(mc - 3, 0, 1))) / 0.9
    # Half correction since reports already inform the incumbent. Above M4,
    # taper by the expected share of M4+ marks still above the catalog floor.
    scale = 1 - 0.5 * missing * 10.0 ** (-np.maximum(mc - 4, 0))
    with np.errstate(divide="ignore"):
        adjusted = -np.expm1(scale * np.log1p(-np.clip(small, 0, 1)))
    return combine(adjusted, big)
