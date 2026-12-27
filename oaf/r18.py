"""Boost both weekly hazards when an active sequence's circle is far off-center."""

import numpy as np


def propose(x, p):
    data = x[["lat", "lon", "reg_lat", "reg_lon", "radius", "n3"]].to_numpy(
        dtype=float, na_value=np.nan
    )
    q = np.array(p, dtype=float, copy=True)
    use = np.isfinite(data).all(axis=1) & (data[:, 4] > 0.) & (data[:, 5] >= 1.)
    lat, lon, center_lat, center_lon, radius, n = data[use].T
    north = center_lat - lat
    east = (center_lon - lon + 180.) % 360. - 180.
    east *= np.cos(np.radians((lat + center_lat) / 2.))
    distance = 111.12 * np.hypot(north, east)

    # The circle center is a proxy for migration. Emphasize large offsets
    # and shrink toward zero displacement with one event at the mainshock.
    offset = np.minimum(distance / radius, 1.) * n / (n + 1.)
    scale = 1. + .5 * offset ** 2
    with np.errstate(divide="ignore"):
        q[use] = -np.expm1(np.log1p(-q[use]) * scale[:, None])
    return q
