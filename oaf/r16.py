"""Shrink conditional M4+ risk toward raw ETAS for circles wholly outside SCEDC."""

import numpy as np


def propose(x, p):
    data = x[["reg_lat", "reg_lon", "radius", "etas3", "etas4"]].to_numpy(
        dtype=float, na_value=np.nan
    )
    lat, lon, radius, e3, e4 = data.T
    q = np.array(p, dtype=float, copy=True)

    # Distance to stockman.panel.RECT in the local coordinates of oaf.transfer.
    dx = np.maximum(np.abs((lon + 118. + 180.) % 360. - 180.) - 4., 0.)
    dy = np.maximum(np.abs(lat - 34.5) - 2.5, 0.)
    distance = 111.12 * np.hypot(dx * np.cos(np.radians(lat)), dy)
    use = (np.isfinite(data).all(axis=1) & (radius > 0.) & (distance > radius)
           & (e3 > 0.) & (e4 >= 0.) & (e4 <= e3))

    # Retain seven eighths of the incumbent and all of its M3+ activity.
    target = q[use, 0] * (e4[use] / e3[use])
    q[use, 1] += (target - q[use, 1]) / 8.
    return q
