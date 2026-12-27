"""ETAS-adaptive: ETAS with an adaptive background in the style of Helmstetter, Kagan and Jackson (2007) and Zhuang,
Ogata and Vere-Jones (2002). New file (pre-publication step 4); imports the frozen modules without changing them.

Fit: the etas package's EM as etasfast runs it (same catalog filtering, source-target pairs, triggering kernel,
maximization step and stopping rule), with the free background replaced by a variable-bandwidth Gaussian kernel
estimate: each fitted quake i carries N(r; bw_i), bw_i = max(distance to its k-th nearest other fitted quake, floor),
weighted by its background probability. In the expectation step the background at quake j is the leave-one-out sum
over all other fitted quakes (earlier and later): with bandwidths down to 0.05 km a quake's own kernel would otherwise
make it its own background. Forecast background: mu(x) = sum_i pbg_i N(x - x_i; bw_i) / T over the fitted quakes.
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import ctypes
import gc
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = REPO_ROOT + "/forecast_v4/npp"
sys.path.insert(0, HERE)
sys.path.insert(0, REPO_ROOT + "/etasfast")
import npp  # noqa: E402

_SO = f"{HERE}/libadapt.so"
if not os.path.exists(_SO) or os.path.getmtime(_SO) < os.path.getmtime(f"{HERE}/adapt.c"):
    subprocess.run(["gcc", "-O3", "-march=native", "-fno-math-errno", "-fopenmp", "-shared", "-fPIC", "-o", _SO,
                    f"{HERE}/adapt.c", "-lm"], check=True)
_lib = ctypes.CDLL(_SO)
_dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_i64 = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
_i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
ci, cd, vp = ctypes.c_int, ctypes.c_double, ctypes.c_void_p
_lib.bg_pairs.argtypes = [ci, ci, _dp, _dp, _dp, cd, cd, _i64, vp, vp]
_lib.bg_scatter.argtypes = [ci, _i64, _i32, _dp, _i32, _dp, _dp]
_lib.trig_pass.argtypes = [ci, _i64, _i32, _dp, _dp, _dp, ci, cd, cd, cd, cd, cd, cd, cd, cd, _dp, _dp]
_lib.kde_var_at.argtypes = [ci, _dp, _dp, ci, _i64, _dp, _dp, _dp, _dp, _dp, cd, cd, _dp]
_lib.fin_gauss_var.argtypes = [ci, _dp, _dp, _dp, ci, ci, ctypes.c_uint64, cd, ci, _dp, _dp, _dp]
# etasfast's fused pass 2 of the expectation step (w <- P_ij, lhat, sums, maximization-step moments), own handle
from etasfast import core as _core  # Build the library on a clean checkout.
_ef = ctypes.CDLL(_core.lib._name)
_ef.hot_estep2m.argtypes = [ci, vp, vp, vp, vp, vp, vp, vp, vp, vp, cd, cd, cd, vp, vp]
_ef.hot_estep2m.restype = None
C_ = lambda x, t=np.float64: np.ascontiguousarray(x, dtype=t)
P_ = lambda a: a.ctypes.data
RE = npp.RE
CUT = 4.5          # Gaussian kernels cut at 4.5 bandwidths (mass beyond: exp(-10.1) = 4e-5)
KGRID = (2, 5, 10, 20)
FGRID = (0.05, 0.2)


def knn_bw(la, lo, k, floor):
    """Distance (km) from each point to its k-th nearest other point, at least floor."""
    from scipy.spatial import cKDTree
    lar, lor = np.radians(la), np.radians(lo)
    xyz = np.c_[np.cos(lar) * np.cos(lor), np.cos(lar) * np.sin(lor), np.sin(lar)] * RE
    d, _ = cKDTree(xyz).query(xyz, k=k + 1)
    arc = 2 * RE * np.arcsin(np.minimum(d[:, k] / (2 * RE), 1.0))
    return np.maximum(arc, floor)


def bg_structure(la, lo, bw, cut=CUT):
    """Leave-one-out kernel values between fitted quakes (rows and columns in latitude order; orig maps back)."""
    o = np.argsort(la, kind="stable").astype(np.int32)
    las, los, bws = C_(la[o]), C_(lo[o]), C_(bw[o])
    n = o.size
    offs = np.zeros(n + 1, np.int64)
    _lib.bg_pairs(0, n, las, los, bws, cut, RE, offs, None, None)
    offs = np.cumsum(offs)
    nbr, kv = np.empty(int(offs[-1]), np.int32), np.empty(int(offs[-1]))
    _lib.bg_pairs(1, n, las, los, bws, cut, RE, offs, nbr.ctypes.data, kv.ctypes.data)
    return dict(n=n, offs=offs, nbr=nbr, kv=kv, orig=C_(o, np.int32))


def estep_adapt(z, theta, pbg_prev, S):
    """etasfast's expectation step with the leave-one-out adaptive background (xi = zeta = 1)."""
    from etasfast.core import KM
    th = np.asarray(theta[2:], float)
    logk0, a, c, om, tau, d, gam, rho = th[0] * np.log(10), th[1], 10 ** th[2], th[3], 10 ** th[4], 10 ** th[5], th[6], th[7]
    w, trig = np.empty(z.n_pairs), np.empty(z.n_t)
    _lib.trig_pass(z.n_s, z.offs, z.p_tgt, z.p_s2, z.p_dt, z.s_m, z.n_t, logk0, a, c, om, tau, d, gam, rho, w, trig)
    bgs = np.empty(z.n_t)
    _lib.bg_scatter(S["n"], S["offs"], S["nbr"], S["kv"], S["orig"], C_(pbg_prev), bgs)
    m = bgs / z.T
    has = z.has_pair.astype(bool)
    tot = np.where(has, trig + m, m)
    with np.errstate(divide="ignore", invalid="ignore"):
        pbg = m / tot
        invz = C_(np.where(has & (tot > 0), 1.0 / tot, 0.0))
    lhat, sums3 = np.empty(z.n_s), np.empty(3)
    ms, mt = np.empty(z.n_s * (KM + 1)), np.full(KM + 1, np.nan)
    _ef.hot_estep2m(z.n_s, P_(z.offs), P_(z.p_tgt), P_(z.p_s2), P_(z.p_dt), P_(z.s_m), P_(invz), P_(w), P_(lhat), P_(sums3),
                    d, gam, c, P_(ms), P_(mt))
    n_hat = float(np.nansum(pbg))
    return dict(w=w, lhat=lhat, mu=m, tot=tot, P_background=pbg, n_hat=n_hat, i_hat=0.0, sums3=sums3, ms=ms, mt=mt)


def fit_adaptive(W, dat, timewindow_end, k, floor, tol=1e-3, max_iterations=500):
    """EM fit on [auxiliary_start, timewindow_end) (targets after timewindow_start), from the benchmark's theta_0."""
    import time
    import etasfast as ef
    from etasfast.fit import PARAMS, _conv_diff, _mstep
    t0 = time.perf_counter()
    cfg = dat["cfg"]
    cat = pd.read_csv(os.path.normpath(f"{W}/{npp.REPO_REL}/Experiments/ETAS/{cfg['fn_catalog']}"))
    z = ef.Zone(cat, dat["poly_xy"], mc=cfg["mc"], delta_m=cfg["delta_m"], auxiliary_start=cfg["auxiliary_start"],
                timewindow_start=cfg["timewindow_start"], timewindow_end=timewindow_end,
                coppersmith_multiplier=cfg["coppersmith_multiplier"], earth_radius=6378.1, bw_sq=1.0)
    la, lo = np.degrees(z.t_lat), np.degrees(z.t_lon)
    bw = knn_bw(la, lo, k, floor)
    S = bg_structure(la, lo, bw)
    theta = [cfg["theta_0"].get(p) for p in PARAMS]
    pbg = np.full(z.n_t, 0.1)
    diff, it = 100.0, 0
    while diff >= tol and it < max_iterations:
        e = estep_adapt(z, theta, pbg, S)
        pbg = e["P_background"]
        new, _ = _mstep(z, theta, e, "newton")
        diff = _conv_diff(theta, new, z.area * z.T)
        theta = new
        it += 1
    e = estep_adapt(z, theta, pbg, S)
    p = np.asarray(e["P_background"], float).copy()
    nan = ~np.isfinite(p)
    p[nan] = 1.0
    out = dict(theta=dict(zip(PARAMS, theta)), m_ref=float(z.mc_min), k=int(k), floor=float(floor),
               comps=dict(la=la, lo=lo, w=p / z.T, bw=bw), n_nan=int(nan.sum()), iterations=it, n_hat=float(e["n_hat"]),
               T=float(z.T), n_t=int(z.n_t), nnz=int(S["offs"][-1]), bw_median=float(np.median(bw)),
               fit_s=float(time.perf_counter() - t0))
    del z, S, e
    gc.collect()
    return out


class AdaptiveBase(npp.Base):
    """npp.Base (the frozen class) with the adaptive background in place of a uniform or fixed-bandwidth one."""

    def __init__(self, dat, f, cut=CUT, seed=11, kr=32, kth=16):
        super().__init__(dat, params=f["theta"], m_ref=f["m_ref"], bg=None)
        c = f["comps"]
        bw = np.asarray(c["bw"], float)
        grp = np.floor(np.log2(bw / bw.min())).astype(int)
        o = np.lexsort((np.asarray(c["la"], float), grp))
        grp = grp[o]
        ug, start = np.unique(grp, return_index=True)
        goff = C_(np.r_[start, grp.size], np.int64)
        b = dict(la=C_(np.asarray(c["la"], float)[o]), lo=C_(np.asarray(c["lo"], float)[o]), w=C_(np.asarray(c["w"], float)[o]),
                 bw=C_(bw[o]), goff=goff, gbw=C_([bw[o][goff[g]:goff[g + 1]].max() for g in range(ug.size)]), ng=int(ug.size),
                 cut=float(cut))
        fg = np.empty(b["la"].size)
        pxy = dat["poly_xy"]
        _lib.fin_gauss_var(fg.size, b["la"], b["lo"], b["bw"], kr, kth, seed + 1, npp.KM_DEG, len(pxy), C_(pxy[:, 0]),
                           C_(pxy[:, 1]), fg)
        b["fin"] = fg
        b["wR"] = b["w"] * fg
        self.bg = b
        self.bg_day_R = float(b["wR"].sum())
        self.bg_day_P = float(b["w"].sum())

    def mu_at(self, qla, qlo):
        qla, qlo = C_(np.atleast_1d(qla)), C_(np.atleast_1d(qlo))
        b = self.bg
        out = np.empty(qla.size)
        _lib.kde_var_at(qla.size, qla, qlo, b["ng"], b["goff"], b["gbw"], b["la"], b["lo"], b["w"], b["bw"], b["cut"], RE, out)
        return out

    def bg_points(self, n, rng, max_tries=100000):
        b = self.bg
        pr = b["wR"] / b["wR"].sum()
        j = rng.choice(b["la"].size, size=n, p=pr)
        la, lo = np.full(n, np.nan), np.full(n, np.nan)
        todo = np.arange(n)
        tries = 0
        while todo.size and tries < max_tries:
            if tries and tries % 50 == 0:
                j[todo] = rng.choice(b["la"].size, size=todo.size, p=pr)
            jj = j[todo]
            sd = b["bw"][jj]
            cla = b["la"][jj] + rng.normal(0, 1, todo.size) * sd / npp.KM_DEG
            clo = b["lo"][jj] + rng.normal(0, 1, todo.size) * sd / (npp.KM_DEG * np.cos(np.radians(b["la"][jj])))
            ok = npp.pip(self.poly_xy, cla, clo)
            la[todo[ok]] = cla[ok]
            lo[todo[ok]] = clo[ok]
            todo = todo[~ok]
            tries += 1
        k = np.isfinite(la)
        return la[k], lo[k]
