"""Surface displacement of a buried point dislocation in an elastic half-space
(Okada 1985, BSSA 75, point-source formulas). Used here to build realistic templates
for the synthetic tests. For the real-data replication, use the same Green's functions
as the paper (PYACS) so the templates match theirs.
"""
from __future__ import annotations

import numpy as np


def okada_point(east_km, north_km, depth_km, strike_deg, dip_deg, rake_deg, nu=0.25):
    """Displacement (east, north, up) at the surface per unit potency.

    Station coordinates are relative to the epicenter. Strike is clockwise from north and
    the fault dips to the right of the strike direction (Aki and Richards convention);
    rake 90 is a thrust, rake 0 left-lateral strike-slip. Units follow the inputs
    (displacement per unit slip times area, divided by km^2).
    """
    th = np.radians(strike_deg)
    dl = np.radians(dip_deg)
    rk = np.radians(rake_deg)
    e = np.asarray(east_km, dtype=np.float64)
    n = np.asarray(north_km, dtype=np.float64)
    x = e * np.sin(th) + n * np.cos(th)            # along strike
    y = -e * np.cos(th) + n * np.sin(th)           # perpendicular (fault dips toward -y)
    d = float(depth_km)
    sd, cd = np.sin(dl), np.cos(dl)
    p = y * cd + d * sd
    q = y * sd - d * cd
    R = np.sqrt(x * x + y * y + d * d)
    a = 1.0 - 2.0 * nu                              # mu / (lambda + mu)
    Rd = R + d
    I1 = a * y * (1.0 / (R * Rd**2) - x * x * (3 * R + d) / (R**3 * Rd**3))
    I2 = a * x * (1.0 / (R * Rd**2) - y * y * (3 * R + d) / (R**3 * Rd**3))
    I3 = a * x / R**3 - I2
    I4 = a * (-x * y * (2 * R + d) / (R**3 * Rd**2))
    I5 = a * (1.0 / (R * Rd) - x * x * (2 * R + d) / (R**3 * Rd**2))
    U1, U2 = np.cos(rk), np.sin(rk)
    c = 1.0 / (2.0 * np.pi)
    R5 = R**5
    ux = -U1 * c * (3 * x * x * q / R5 + I1 * sd) - U2 * c * (3 * x * p * q / R5 - I3 * sd * cd)
    uy = -U1 * c * (3 * x * y * q / R5 + I2 * sd) - U2 * c * (3 * y * p * q / R5 - I1 * sd * cd)
    uz = -U1 * c * (3 * x * d * q / R5 + I4 * sd) - U2 * c * (3 * d * p * q / R5 - I5 * sd * cd)
    ue = ux * np.sin(th) - uy * np.cos(th)
    un = ux * np.cos(th) + uy * np.sin(th)
    return ue, un, uz
