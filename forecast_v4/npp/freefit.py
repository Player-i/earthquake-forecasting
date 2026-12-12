"""ETAS with a free (place-dependent) background, ETH style, fitted with etasfast (the etas package's EM with
free_background=True: background probabilities smoothed by a Gaussian kernel of variance bw_sq km^2), on the
benchmark's catalog, region, magnitude rounding, Mc and windows."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import gc
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, REPO_ROOT + "/forecast_v4/npp")
sys.path.insert(0, REPO_ROOT + "/etasfast")
import npp  # noqa: E402


def fit_free(W, dat, timewindow_end, bw_km, tol=None):
    """Free-background ETAS on [auxiliary_start, timewindow_end) with targets after timewindow_start.
    Returns the parameters, the background components (fitted target quakes; weights = background probability /
    window days; NaN probabilities, i.e. quakes with no possible parent, count as background) and the kernel's
    reference magnitude (mc - delta_m / 2, as in the fit)."""
    import etasfast as ef
    cfg = dat["cfg"]
    cat = pd.read_csv(os.path.normpath(f"{W}/{npp.REPO_REL}/Experiments/ETAS/{cfg['fn_catalog']}"))
    z = ef.Zone(cat, dat["poly_xy"], mc=cfg["mc"], delta_m=cfg["delta_m"], auxiliary_start=cfg["auxiliary_start"],
                timewindow_start=cfg["timewindow_start"], timewindow_end=timewindow_end,
                coppersmith_multiplier=cfg["coppersmith_multiplier"], earth_radius=6378.1, bw_sq=float(bw_km) ** 2)
    res = ef.fit(z, cfg["theta_0"], free_background=True, tol=tol)
    pbg = np.asarray(res["P_background"], float).copy()
    nan = ~np.isfinite(pbg)
    pbg[nan] = 1.0
    out = dict(theta={k: v for k, v in res["theta"].items()}, m_ref=float(z.mc_min),
               bg=dict(la=np.degrees(z.t_lat), lo=np.degrees(z.t_lon), w=pbg / z.T, bw_sq=float(bw_km) ** 2),
               n_nan=int(nan.sum()), iterations=int(res["iterations"]), invert_s=float(res["invert_s"]),
               n_hat=float(res["n_hat"]), T=float(z.T), n_t=int(z.n_t), n_pairs=int(z.n_pairs), bw_km=float(bw_km))
    del z, res
    gc.collect()
    return out


def base_from(dat, f):
    return npp.Base(dat, params=f["theta"], m_ref=f["m_ref"], bg=f["bg"])


def window_ll(B, T1, T2):
    """Region-convention log-likelihood per quake of base B on [T1, T2): sum ln rate (quakes before each, t_j < t_i)
    minus the expected count in R."""
    idx = np.nonzero((B.t >= T1) & (B.t < T2))[0]
    lam, _ = B.rate(B.t[idx], B.la[idx], B.lo[idx])
    Lam = float(B.expected_region([T1, T2])[0])
    return float((np.log(lam).sum() - Lam) / idx.size), int(idx.size), float(Lam)
