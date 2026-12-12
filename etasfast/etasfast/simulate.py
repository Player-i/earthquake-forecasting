"""Weekly catalogue simulation in C, with the sampling rules of etas.simulation.simulate_catalog_continuation."""
import ctypes

import numpy as np
from shapely.geometry import Polygon

from etas.inversion import polygon_surface

from .core import C, lib, ci, cd, time_integral

_d = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
lib.ef_simulate.argtypes = [ci, ctypes.c_uint64, cd, cd, ci, _d, _d, _d, _d, _d, _d, cd, cd, cd,
                            cd, ci, _d, _d, _d, cd, cd, ci, _d, _d, ci, _d, _d, _d, cd, _d]

THETA_KEYS = ("log10_k0", "a", "log10_c", "omega", "log10_tau", "log10_d", "gamma", "rho")


def simulate_window(params, t0, t1, hist_t, hist_lat, hist_lon, hist_m, coords, mc_min, beta, m_max=9.55,
                    bg_rate=0.0, cand_lat=None, cand_lon=None, cand_p=None, scale_deg=0.1, disks=(), nsim=1000, seed=0,
                    R=6378.1):
    """Simulate nsim catalogues of the window [t0, t1) (days) continuing the history (times in days,
    degrees, magnitudes). Returns counts (nsim x (3 + n_disks)): events in the region in the window
    (all, background, triggered), then within each disk (lat, lon, radius_km)."""
    th = np.array([params[k] for k in THETA_KEYS], float)
    k0, a, c, om, tau, d, gam, rho = 10 ** th[0], th[1], 10 ** th[2], th[3], 10 ** th[4], 10 ** th[5], th[6], th[7]
    hist_t, hist_m = np.asarray(hist_t, float), np.asarray(hist_m, float)
    mp = hist_m - mc_min
    to_start = np.clip(t0 - hist_t, 0, None)
    to_end = t1 - hist_t
    T = time_integral(c, om, tau, to_start, to_end)
    hexp = np.where(to_end > to_start, k0 * np.exp(a * mp) * np.pi * (d * np.exp(gam * mp)) ** (-rho) / rho * T, 0.0)
    poly = Polygon(coords)
    pl = np.asarray(coords, float)
    lo_la, lo_lo, hi_la, hi_lo = poly.bounds
    rect = Polygon([[lo_la, lo_lo], [hi_la, lo_lo], [hi_la, hi_lo], [lo_la, hi_lo]])
    rect_ratio = float(polygon_surface(rect) / polygon_surface(poly))
    if cand_lat is None:
        cand_lat = cand_lon = cand_p = np.zeros(0)
    disks = np.asarray(disks, float).reshape(-1, 3)
    out = np.empty((nsim, 3 + len(disks)))
    lib.ef_simulate(nsim, seed, t0, t1, len(hist_t), C(hist_t), C(hist_lat), C(hist_lon), C(hist_m), C(hexp), C(th),
                    mc_min, beta, m_max, bg_rate, len(cand_lat), C(cand_lat), C(cand_lon), C(cand_p), scale_deg, rect_ratio,
                    len(pl), C(pl[:, 0]), C(pl[:, 1]), len(disks), C(disks[:, 0]), C(disks[:, 1]), C(disks[:, 2]), R, out)
    return out
