"""Weekly forecasts in C: direct expected counts per sub-bin of each week, the triggered density at
points, the Gaussian background density, and the within-week cascade.

Matches the forecast engine used for the strong-ETAS scores (exact first generation; later generations
by the renewal equation on NB sub-bins), with the per-week Python loops replaced by C.
"""
import numpy as np

from .core import C, lib, ci, cd

_d = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
lib.ef_window.argtypes = [ci, _d, cd, _d, _d, ci, _d, _d, _d, _d] + [cd] * 9 + [_d]
lib.ef_gauss_density.argtypes = [ci, _d, _d, ci, _d, _d, _d, cd, cd, _d]
lib.ef_strong_weeks.argtypes = [ci, _d, ci, _d, _d, cd, cd, cd, cd, ci, cd, cd, cd, _d]
lib.ef_basic_weeks.argtypes = [ci, _d, ci, _d, _d, cd, cd, cd, cd, ci, cd, cd, cd, _d]


def strong_weeks(s0, tj, prod, c, omega, tau, bg_day, NB=28, recent=60.0, week=7.0):
    """Direct expected counts (W x NB) per sub-bin of each week starting at s0 (days); events (tj sorted,
    days) with in-region productivity prod; background bg_day events per day."""
    s0 = C(s0)
    out = np.empty((len(s0), NB))
    lib.ef_strong_weeks(len(s0), s0, len(tj), C(tj), C(prod), c, omega, tau, bg_day, NB, week / NB, recent, week, out)
    return out


def basic_weeks(s0, tj, wj, K, c, p, mu, NB=28, recent=60.0, week=7.0):
    """The same for the basic temporal ETAS (kernel K wj (t + c)^-p, background mu per day)."""
    s0 = C(s0)
    out = np.empty((len(s0), NB))
    lib.ef_basic_weeks(len(s0), s0, len(tj), C(tj), C(wj), K, c, p, mu, NB, week / NB, recent, week, out)
    return out


def cascade(IA, Dd):
    """Apply the renewal-equation cascade (IA = inv(I - A)) to direct counts Dd (W x NB): returns the
    cascade factor and the total expected count per week."""
    N = Dd @ IA.T
    tot = N.sum(1)
    return tot / Dd.sum(1), tot


lib.hot_window.argtypes = lib.ef_window.argtypes


def window(t0, h, qla, qlo, t, la, lo, mp, k0, a, c, omega, tau, d, gamma, rho, R=6378.1, reference=False):
    """Triggered density (per km^2) integrated over [t0, t0 + h) at query points (degrees), from events
    before t0 (t sorted). Vectorized over events (hot.c); reference=True: the scalar loop checked against
    the package (same formula)."""
    out = np.empty(len(t0))
    f = lib.ef_window if reference else lib.hot_window
    f(len(t0), C(t0), h, C(np.radians(qla)), C(np.radians(qlo)), len(t), C(t), C(np.radians(la)),
      C(np.radians(lo)), C(mp), k0, a, c, omega, tau, d, gamma, rho, R, out)
    return out


def gauss_density(qla, qlo, la, lo, w, bw_sq, R=6378.1):
    """sum_i w_i N(r; bw) per km^2 at query points (degrees)."""
    out = np.empty(len(qla))
    lib.ef_gauss_density(len(qla), C(np.radians(qla)), C(np.radians(qlo)), len(la), C(np.radians(la)), C(np.radians(lo)),
                         C(w), bw_sq, R, out)
    return out
