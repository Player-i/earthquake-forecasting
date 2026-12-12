"""Step 3: strong-ETAS expected counts and observed counts on a 1-degree grid per zone, by week, plus the
catalog features of results/ai_catalog_preregistration.md.

The expected counts mirror slowslip/forecast_test.zone_tables (same quadrature, time integrals and cascade
factor), with grid cells in place of alarm disks.
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")) if "__file__" in globals() else _os.getcwd())
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
import shapely
from scipy import ndimage
from shapely.geometry import Polygon

sys.path.insert(0, REPO_ROOT + "/slowslip")
from forecast_test import NQ, quad_points  # noqa: E402

CELL = 1.0
MCOUNT = 4.95                  # magnitude floor for feature counts
N_EXT = 261                    # weeks of expected counts before 2010-01-01 (from 2004-12-31)
N_BACK = 1044                  # weeks of observed counts before 2010-01-01 (from 1989-12-29)


def cell_share(plat, plon, poly, lat0, lon0, ni, nj):
    """Sparse (rows x cells): share of each row's quadrature points inside the polygon, by grid cell
    (cell id = i * nj + j, i and j counted from lat0 and lon0 in CELL steps)."""
    n, P = plat.shape
    fl, fo = plat.ravel(), plon.ravel()
    idx = np.nonzero(np.isfinite(fl) & np.isfinite(fo) & (np.abs(fl) < 90))[0]
    idx = idx[shapely.contains_xy(poly, fl[idx], fo[idx])]
    i = np.clip(np.floor((fl[idx] - lat0) / CELL).astype(int), 0, ni - 1)
    j = np.clip(np.floor((fo[idx] - lon0) / CELL).astype(int), 0, nj - 1)
    return sp.coo_matrix((np.full(idx.size, 1.0 / P), (idx // P, i * nj + j)), shape=(n, ni * nj)).tocsr()


def zone_grid(z, pj, g, Strong, efc, time_integral):
    """Expected M >= mc counts per cell and week (E0, cascade included) on the extended week grid
    (N_EXT weeks before the study's 883), the background share, and the zone's quakes with cell ids."""
    sw0 = g["sw"]
    sw = np.concatenate([sw0[0] - 7.0 * np.arange(N_EXT, 0, -1), sw0])
    szn = Strong(z, pj, g["FITS"], g)
    k0, a_, c_, om, tau, d_, gm, rh = g["P"](szn.par)
    poly = Polygon(g["zones"][z]["coords"])
    shapely.prepare(poly)
    minla, minlo, maxla, maxlo = poly.bounds
    lat0, lon0 = np.floor(minla), np.floor(minlo)
    ni, nj = int(np.ceil(maxla) - lat0), int(np.ceil(maxlo) - lon0)
    u = (np.arange(NQ) + 0.5) / NQ
    D = d_ * np.exp(gm * szn.mp)
    radii = np.sqrt(D[:, None] * ((1 - u[None, :]) ** (-1.0 / rh) - 1))
    F = cell_share(*quad_points(szn.la, szn.lo, radii), poly, lat0, lon0, ni, nj)
    bm = szn.bm
    rb = np.sqrt(bm["bw_sq"]) * np.sqrt(-2 * np.log(1 - u))
    Fb = cell_share(*quad_points(bm["la"], bm["lo"], np.tile(rb, (len(bm["la"]), 1))), poly, lat0, lon0, ni, nj)
    BG = np.asarray(Fb.T @ bm["w"]).ravel()
    ev = g["zone_events"](z)
    ev = ev[shapely.contains_xy(poly, ev.latitude.to_numpy(), ev.longitude.to_numpy())].copy()
    ev["i"] = np.clip(np.floor((ev.latitude.to_numpy() - lat0) / CELL).astype(int), 0, ni - 1)
    ev["j"] = np.clip(np.floor((ev.longitude.to_numpy() - lon0) / CELL).astype(int), 0, nj - 1)
    ev["cid"] = ev.i * nj + ev.j
    used = np.unique(np.concatenate([F.indices, np.nonzero(BG > 0)[0], ev.cid.to_numpy()]))
    prodfull = k0 * np.exp(a_ * szn.mp) * np.pi * D ** (-rh) / rh
    KT = np.zeros((len(szn.tj), len(sw)))
    for i in range(len(szn.tj)):
        wk = np.nonzero(sw > szn.tj[i])[0]
        if wk.size:
            st0 = sw[wk] - szn.tj[i]
            KT[i, wk] = prodfull[i] * time_integral(c_, om, tau, st0, st0 + 7.0)
    direct = 7.0 * BG[used][:, None] + np.asarray(F[:, used].T @ KT)
    Ds = efc.strong_weeks(sw, szn.tj, szn.prod, c_, om, tau, szn.bg_day, NB=g["NB"])
    CF, Cs = efc.cascade(szn.IA, Ds)
    with np.errstate(invalid="ignore", divide="ignore"):
        bgshare = np.where(direct > 0, 7.0 * BG[used][:, None] / direct, 1.0)
    pos = -np.ones(ni * nj, int)
    pos[used] = np.arange(used.size)
    ev["c"] = pos[ev.cid.to_numpy()]
    return dict(z=z, sw=sw, lat0=lat0, lon0=lon0, ni=ni, nj=nj, cells=used, E0=(CF[None, :] * direct).astype(np.float32),
                bgshare=bgshare.astype(np.float32), check=direct.sum(0) / Ds.sum(1), mc=float(g["ZMC"][z]),
                beta=float(g["BETA"][z]), ev=ev[["t", "magnitude", "depth", "i", "j", "c"]].reset_index(drop=True))


def _block(A, zg):
    """3 x 3 block sums of a (cells x weeks) array on the zone grid."""
    ni, nj = zg["ni"], zg["nj"]
    full = np.zeros((ni * nj,) + A.shape[1:], A.dtype)
    full[zg["cells"]] = A
    full = full.reshape((ni, nj) + A.shape[1:])
    s = ndimage.uniform_filter(full.astype(np.float64), size=(3, 3) + (1,) * (A.ndim - 1), mode="constant") * 9
    return s.reshape((ni * nj,) + A.shape[1:])[zg["cells"]]


def _block_max(A, zg, fill):
    ni, nj = zg["ni"], zg["nj"]
    full = np.full((ni * nj,) + A.shape[1:], fill, A.dtype)
    full[zg["cells"]] = A
    full = full.reshape((ni, nj) + A.shape[1:])
    s = ndimage.maximum_filter(full, size=(3, 3) + (1,) * (A.ndim - 1), mode="constant", cval=fill)
    return s.reshape((ni * nj,) + A.shape[1:])[zg["cells"]]


FEATURES = ["log10_E5", "bg_share",
            "n_cell_1", "n_cell_4", "n_cell_13", "n_cell_52", "n_cell_260", "n_cell_520",
            "n_blk_4", "n_blk_52", "n_blk_520",
            "res_cell_4", "res_cell_52", "res_cell_260", "res_blk_4", "res_blk_52", "res_blk_260",
            "mmax_blk_1", "mmax_blk_4", "mmax_blk_52", "log10_days_since_M6_blk",
            "depth_blk", "b_proxy_blk", "n_zone_1"]


def features(zg, S0w, n_weeks=883, mts=(5.0, 5.5, 6.0, 7.0), e_off=None):
    """Feature table for every (cell, week) of n_weeks weeks starting at S0w, with expected and observed
    counts for each target threshold. Everything is from quakes before the week began. e_off: index of the
    first week in zg's expected-count grid (default N_EXT, the study's 2010-01-01 start)."""
    e_off = N_EXT if e_off is None else e_off
    C = zg["cells"].size
    ev = zg["ev"]
    ev = ev[ev.c >= 0]
    cg0 = S0w - 7.0 * N_BACK
    nw = N_BACK + n_weeks
    kc_all = np.floor((ev.t.to_numpy() - cg0) / 7).astype(int)
    okc = (kc_all >= 0) & (kc_all < nw)
    m = ev.magnitude.to_numpy()
    sel = okc & (m >= MCOUNT)
    cnt = np.zeros((C, nw), np.float32)
    np.add.at(cnt, (ev.c.to_numpy()[sel], kc_all[sel]), 1)
    big = np.zeros((C, nw), np.float32)
    s55 = okc & (m >= 5.5)
    np.add.at(big, (ev.c.to_numpy()[s55], kc_all[s55]), 1)
    dep = np.zeros((C, nw), np.float32)
    np.add.at(dep, (ev.c.to_numpy()[sel], kc_all[sel]), ev.depth.to_numpy()[sel])
    mmax = np.full((C, nw), 4.0, np.float32)
    np.maximum.at(mmax, (ev.c.to_numpy()[sel], kc_all[sel]), m[sel].astype(np.float32))
    zero = np.zeros((C, 1), np.float64)
    cum = np.concatenate([zero, np.cumsum(cnt, 1, dtype=np.float64)], 1)        # cum[:, k] = sum of weeks < k
    cum_b = _block(cum, zg)
    cumbig_b = _block(np.concatenate([zero, np.cumsum(big, 1, dtype=np.float64)], 1), zg)
    cumdep_b = _block(np.concatenate([zero, np.cumsum(dep, 1, dtype=np.float64)], 1), zg)
    k = np.arange(n_weeks)
    kc = N_BACK + k                                                              # count-grid index of each week
    ke = e_off + k                                                               # expected-grid index
    E0 = zg["E0"].astype(np.float64)
    P495 = np.exp(-zg["beta"] * (MCOUNT - zg["mc"]))
    cumE = np.concatenate([zero, np.cumsum(E0 * P495, 1)], 1)
    cumE_b = _block(cumE, zg)
    X = {}
    E5 = E0[:, ke] * np.exp(-zg["beta"] * (5.0 - zg["mc"]))
    X["log10_E5"] = np.log10(np.maximum(E5, 1e-10))
    X["bg_share"] = zg["bgshare"][:, ke]
    for L in (1, 4, 13, 52, 260, 520):
        X[f"n_cell_{L}"] = np.log1p(cum[:, kc] - cum[:, kc - L])
    for L in (4, 52, 520):
        X[f"n_blk_{L}"] = np.log1p(cum_b[:, kc] - cum_b[:, kc - L])
    for L in (4, 52, 260):
        n_c, e_c = cum[:, kc] - cum[:, kc - L], cumE[:, ke] - cumE[:, ke - L]
        X[f"res_cell_{L}"] = np.log((n_c + 1) / (e_c + 1))
        n_b, e_b = cum_b[:, kc] - cum_b[:, kc - L], cumE_b[:, ke] - cumE_b[:, ke - L]
        X[f"res_blk_{L}"] = np.log((n_b + 1) / (e_b + 1))
    mm_b = _block_max(mmax, zg, np.float32(4.0))
    rm = {L: pd.DataFrame(mm_b.T).rolling(L, min_periods=1).max().to_numpy().T for L in (1, 4, 52)}
    for L in (1, 4, 52):
        X[f"mmax_blk_{L}"] = rm[L][:, kc - 1]
    # days since the last M6+ in the block, before each week start
    sw = S0w + 7.0 * k
    ev6 = ev[ev.magnitude >= 6.0]
    last = np.full((C, n_weeks), np.nan)
    cid_of = {(i, j): c for c, (i, j) in enumerate(zip(zg["cells"] // zg["nj"], zg["cells"] % zg["nj"]))}
    for c, (i, j) in enumerate(zip(zg["cells"] // zg["nj"], zg["cells"] % zg["nj"])):
        sel6 = (np.abs(ev6.i.to_numpy() - i) <= 1) & (np.abs(ev6.j.to_numpy() - j) <= 1)
        if sel6.any():
            ts = np.sort(ev6.t.to_numpy()[sel6])
            p = np.searchsorted(ts, sw, side="left")
            ok = p > 0
            last[c, ok] = sw[ok] - ts[p[ok] - 1]
    X["log10_days_since_M6_blk"] = np.log10(np.clip(np.nan_to_num(last, nan=7305.0), 1.0, 7305.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        X["depth_blk"] = np.where(cum_b[:, kc] > 0, cumdep_b[:, kc] / cum_b[:, kc], np.nan)
        n520 = cum_b[:, kc] - cum_b[:, kc - 520]
        X["b_proxy_blk"] = (cumbig_b[:, kc] - cumbig_b[:, kc - 520] + 0.3) / (n520 + 1)
    zone1 = cnt.sum(0)
    X["n_zone_1"] = np.broadcast_to(np.log1p(zone1[kc - 1])[None, :], (C, n_weeks))
    Xa = np.stack([np.asarray(X[f], np.float32) for f in FEATURES], -1)          # C x weeks x features
    # targets: observed and expected counts per threshold
    k10 = np.floor((ev.t.to_numpy() - S0w) / 7).astype(int)
    N, E = {}, {}
    for Mt in mts:
        s = (k10 >= 0) & (k10 < n_weeks) & (m >= Mt - 1e-9)
        Nm = np.zeros((C, n_weeks), np.float32)
        np.add.at(Nm, (ev.c.to_numpy()[s], k10[s]), 1)
        N[Mt] = Nm
        E[Mt] = (E0[:, ke] * np.exp(-zg["beta"] * (Mt - zg["mc"]))).astype(np.float32)
    return Xa, N, E
