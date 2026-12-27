import numpy as np

from m4.model import combine, separate
from oaf.panel import angle


def propose(x, p):
    """Treat a displaced circle center as evidence of distributed M4+ triggering."""
    small, big = separate(p)
    distance = 111.12 * angle(*x[["lat", "lon", "reg_lat", "reg_lon"]].to_numpy(float).T)
    radius = x.radius.to_numpy(float)
    # The disk swept out to the offset spans a fraction (d/R)^2 of the
    # forecast area. Allow up to one additional independent source of hazard.
    valid = np.isfinite(distance) & (radius > 0)
    ratio = np.divide(distance, radius, out=np.zeros_like(distance), where=valid)
    exposure = np.minimum(ratio, 1.) ** 2
    with np.errstate(divide="ignore"):
        adjusted = -np.expm1((1. + exposure) * np.log1p(-big))
    return np.where(exposure[:, None] > 0, combine(small, adjusted), p)
