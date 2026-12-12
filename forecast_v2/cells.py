"""Forecast v2, AI step: per 1-degree cell and week (the grid of aicat/grid.py), the expected counts of the
blended forecast updated after every quake, which are the offset of the weekly AI correction, and the two new
weekly features. Everything a feature uses is known when its week begins; the offset is not, and is used
only as the offset, which is what makes the score of the corrected forecast exact.

Blend = w_s strong (stretched, updated after every quake) + w_b basic ETAS + w_m map, as in score.py.
Per cell and week:
- strong: each quake's in-zone productivity x the time integral of its kernel over the part of the week after
  it, spread over cells by its kernel's in-zone shares (16 x 16 quadrature points per kernel, per line point
  for stretched ones), plus the background's cell shares x 7 days (scaled to the zone's background rate);
- basic: the zone's basic-ETAS count for the week (quakes inside the week included) x the map's cell shares;
- map: the period's daily rate x 7 x the map's cell shares.
The map of a week is the one its scoring period uses (score.MAP_END); weeks before 2005 use the 2000-2004 map.
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")) if "__file__" in globals() else _os.getcwd())
import sys

import numpy as np
import scipy.sparse as sp
import shapely

sys.path.insert(0, REPO_ROOT + "/slowslip")
sys.path.insert(0, REPO_ROOT + "/aicat")
sys.path.insert(0, REPO_ROOT + "/forecast_v2")
from forecast_test import NQ, quad_points  # noqa: E402
import grid as gd  # noqa: E402
import engine as eng  # noqa: E402
import score as sc  # noqa: E402

NEW_FEATURES = ["log10_hours_since_quake_blk", "spread_rate_blk"]


def cell_pos(zg):
    pos = -np.ones(zg["ni"] * zg["nj"], int)
    pos[zg["cells"]] = np.arange(zg["cells"].size)
    return pos


def to_cells(plat, plon, zg, poly, pos, normalize=True):
    """Sparse (rows x cells): each row's points inside the polygon and in a grid cell, as shares of the row's
    in-zone points (normalize) or of all its points."""
    n, P = plat.shape
    fl, fo = plat.ravel(), plon.ravel()
    idx = np.nonzero(np.isfinite(fl) & np.isfinite(fo) & (np.abs(fl) < 90))[0]
    idx = idx[shapely.contains_xy(poly, fl[idx], fo[idx])]
    i = np.clip(np.floor((fl[idx] - zg["lat0"]) / gd.CELL).astype(int), 0, zg["ni"] - 1)
    j = np.clip(np.floor((fo[idx] - zg["lon0"]) / gd.CELL).astype(int), 0, zg["nj"] - 1)
    c = pos[i * zg["nj"] + j]
    ok = c >= 0
    M = sp.coo_matrix((np.ones(int(ok.sum())), (idx[ok] // P, c[ok])), shape=(n, zg["cells"].size)).tocsr()
    if not normalize:
        return M / P
    tot = np.asarray(M.sum(1)).ravel()
    return sp.diags(np.where(tot > 0, 1.0 / np.maximum(tot, 1.0), 0.0)) @ M, tot > 0


def parent_shares(zd, zg, stretch, pos):
    """Rows: each quake's in-zone kernel split over cells (sum 1), stretched for big quakes; and the
    productivities the engine uses with that stretch."""
    rh = zd["par"][7]
    u = (np.arange(NQ) + 0.5) / NQ
    radii = np.sqrt(zd["D"][:, None] * ((1 - u[None, :]) ** (-1.0 / rh) - 1))
    F, ok = to_cells(*quad_points(zd["la"], zd["lo"], radii), zg, zd["poly"], pos)
    prod = zd["prod"].copy()
    lines = eng.rupture_lines(zd, stretch)
    F = F.tolil()
    if lines is not None:
        b = lines["idx"]
        prod[b] = zd["prodfull"][b] * lines["fin"]
        pl, po = quad_points(lines["la"].ravel(), lines["lo"].ravel(), np.repeat(radii[b], eng.NLINE, axis=0))
        Fl, okl = to_cells(pl.reshape(b.size, -1), po.reshape(b.size, -1), zg, zd["poly"], pos)
        Fl = Fl.tolil()
        for r, i in enumerate(b):
            F.rows[i], F.data[i] = Fl.rows[r], Fl.data[r]
            ok[i] = okl[r]
    own = pos[np.clip(np.floor((zd["la"] - zg["lat0"]) / gd.CELL).astype(int), 0, zg["ni"] - 1) * zg["nj"]
              + np.clip(np.floor((zd["lo"] - zg["lon0"]) / gd.CELL).astype(int), 0, zg["nj"] - 1)]
    for i in np.nonzero(~ok & (own >= 0))[0]:                 # no in-zone quadrature point: own cell
        F.rows[i], F.data[i] = [int(own[i])], [1.0]
    return F.tocsr(), prod, own


def weekly_integrals(t, weeks, coef, f_int, delay=0.0):
    """(quakes x weeks): coef_i x the integral of quake i's time kernel over the part of each week more than
    `delay` after it."""
    K = np.zeros((t.size, weeks.size))
    for i in range(t.size):
        w0 = int(np.searchsorted(weeks + 7.0, t[i] + delay, side="right"))
        if w0 < weeks.size and coef[i] > 0:
            s = weeks[w0:]
            K[i, w0:] = coef[i] * f_int(np.maximum(s - t[i], delay), s + 7.0 - t[i])
    return K


def kernel_shares(la, lo, w, bw_sq, zg, poly, pos):
    """Gaussian kernels (centres, weights, bandwidth^2) split over cells, in-zone part only (Rayleigh radii)."""
    u = (np.arange(NQ) + 0.5) / NQ
    rb = np.sqrt(bw_sq) * np.sqrt(-2 * np.log(1 - u))
    M = to_cells(*quad_points(la, lo, np.tile(rb, (len(la), 1))), zg, poly, pos, normalize=False)
    return np.asarray(M.T @ w).ravel()


def blend_cell_weeks(zd, zg, stretch, weights, maps, weeks, delay=0.0):
    """Expected M >= mc counts of the blend per cell (rows, zg['cells'] order) and week (columns)."""
    pos = cell_pos(zg)
    k0, a, c, om, tau, d, gm, rh = zd["par"]
    F, prod, own = parent_shares(zd, zg, stretch, pos)
    strong = np.asarray(F.T @ weekly_integrals(zd["t"], weeks, prod, lambda lo, hi: eng.TI(c, om, tau, lo, hi), delay))
    bm = zd["bm"]
    BG = kernel_shares(bm["la"], bm["lo"], bm["w"], bm["bw_sq"], zg, zd["poly"], pos)
    strong += 7.0 * (BG * zd["bg_day"] / BG.sum())[:, None]
    b = zd["basic"]
    Fb = lambda x: (b["c"] ** (1 - b["p"]) - (x + b["c"]) ** (1 - b["p"])) / (b["p"] - 1)
    basic_w = b["mu"] * 7.0 + weekly_integrals(zd["t"], weeks, b["K"] * b["w"], lambda lo, hi: Fb(hi) - Fb(lo), delay).sum(0)
    ush = {}
    for w_ in ("rep", "fit", "test"):
        smap = maps[w_][0]
        s_ = kernel_shares(smap["la"], smap["lo"], smap["w"], smap["bw_sq"], zg, zd["poly"], pos)
        ush[w_] = s_ / s_.sum() if s_.sum() > 0 else np.full(s_.size, 1.0 / s_.size)
    per = np.where(weeks < sc.B_FIT, "rep", np.where(weeks < sc.B_TEST, "fit", "test"))
    U = np.stack([ush[p] for p in per], 1)
    cref = np.array([maps[p][1] for p in per])
    ws, wb, wm = weights
    return ws * strong + wb * basic_w[None, :] * U + wm * (cref * 7.0)[None, :] * U, dict(strong=strong, basic_w=basic_w, U=U, cref=cref, own=own, prod=prod)


def new_features(zd, zg, weeks, own, a0=1.0):
    """Per cell and week start: log10 hours since the last M4.95+ quake in the 3 x 3 block (capped at 20
    years), and the block's spread rate: the forecast-weighted mean productivity multiplier of earlier quakes
    with epicentres in the block (prior a0), 1 where none."""
    C = zg["cells"].size
    pos = cell_pos(zg)
    ci, cj = zg["cells"] // zg["nj"], zg["cells"] % zg["nj"]
    t, m = zd["t"], zd["m"]
    hours = np.full((C, weeks.size), 20 * 365.25 * 24.0)
    ei = np.clip(np.floor((zd["la"] - zg["lat0"]) / gd.CELL).astype(int), 0, zg["ni"] - 1)
    ej = np.clip(np.floor((zd["lo"] - zg["lon0"]) / gd.CELL).astype(int), 0, zg["nj"] - 1)
    big = m >= gd.MCOUNT - 1e-9
    for c_ in range(C):
        sel = big & (np.abs(ei - ci[c_]) <= 1) & (np.abs(ej - cj[c_]) <= 1)
        if sel.any():
            ts = np.sort(t[sel])
            p = np.searchsorted(ts, weeks, side="left")
            okp = p > 0
            hours[c_, okp] = np.minimum((weeks[okp] - ts[p[okp] - 1]) * 24.0, hours[c_, okp])
    k0, a, c, om, tau, d, gm, rh = zd["par"]
    RE = np.zeros((C, weeks.size))
    EE = np.zeros((C, weeks.size))
    ok_own = own >= 0

    def cb(b, k, n, lam):
        if k == 0:
            return
        s0 = weeks[b]
        E = zd["prod"][:k] * eng.TI(c, om, tau, np.maximum(s0 - t[:k], 0.0), s0 + 7.0 - t[:k])
        rho = (a0 + n) / (a0 + lam)
        okk = ok_own[:k]
        EE[:, b] = np.bincount(own[:k][okk], weights=E[okk], minlength=C)
        RE[:, b] = np.bincount(own[:k][okk], weights=(rho * E)[okk], minlength=C)
    eng.run_strong(zd, weeks, a0=a0, on_bound=cb)
    REb, EEb = gd._block(RE, zg), gd._block(EE, zg)
    spread = np.where(EEb > 1e-12, REb / np.maximum(EEb, 1e-300), 1.0)
    return np.stack([np.log10(np.maximum(hours, 1.0)), spread], -1).astype(np.float32)
