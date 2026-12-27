"""Forecast v3, step 1: how far can catalog data beat strong ETAS?

Strong ETAS (the study's per-zone fit, updated after every quake, optionally with a reporting delay) gives
an intensity lam_E(x, t) for quakes of M >= the zone's completeness mc. A correction G(x, t) = exp(f(x, t))
from catalog features gives lam = G lam_E. Its score against ETAS for targets of M >= Mt in a window is
    S = sum over targets of f(x_i, t_i) - Pt(Mt) * integral of (G - 1) lam_E,  Pt = e^{-beta (Mt - mc)},
and the integral is estimated with control points drawn from lam_E itself (r per unit expected count):
    integral of (G - 1) lam_E  ~  (1 / r) * sum over controls of (G_j - 1).
f is fitted by telling targets from controls (logistic loss): with control weights Pt_z / Pt_ref the
log-odds are f + ln(Pt_ref / r) (Baddeley et al.'s logistic route to point-process likelihoods).
Everything a feature uses is a quake reported before the moment forecast (t_j < t - delay).
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")) if "__file__" in globals() else _os.getcwd())
import ctypes
import glob
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Polygon
from scipy.spatial import cKDTree

sys.path.insert(0, REPO_ROOT + "/forecast_v2")
sys.path.insert(0, REPO_ROOT + "/etasfast")
import engine as eng  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
_SO = f"{HERE}/libfeat.so"
if not os.path.exists(_SO) or os.path.getmtime(_SO) < os.path.getmtime(f"{HERE}/featc.c"):
    subprocess.run(["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-o", _SO, f"{HERE}/featc.c", "-lm"],
                   check=True)
_lib = ctypes.CDLL(_SO)
_dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_lib.feats.argtypes = [ctypes.c_int, _dp, _dp, _dp, ctypes.c_double, ctypes.c_int, _dp, _dp, _dp, _dp, _dp, _dp]
_lib.feat_count.restype = ctypes.c_int
NF_C = _lib.feat_count()
C_ = lambda x: np.ascontiguousarray(x, dtype=np.float64)

C_NAMES = ([f"n_r{r}_t{t}" for r in (25, 75, 200) for t in (1, 7, 30, 365, 3650)]
           + [f"mmax_r{r}_t{t}" for r in (75, 200) for t in (1, 30, 365, 3650)]
           + ["days_last_r25", "days_last_r75", "days_last_r200", "days_m6_r75", "days_m6_r200", "days_m7_r500",
              "mmax_r500_t730", "dist_last_1d", "dist_last_30d", "sum_exc_r150", "n_r150_t3650", "sum_dep_r75",
              "n_r75_t3650_d", "mom_r200_t30", "mom_r200_t365"])
assert len(C_NAMES) == NF_C


def catalog_features(qt, qla, qlo, delay, cat):
    """(n x NF_C) raw C features; cat: dict of time-sorted t, la, lo (degrees), m, dep."""
    out = np.empty((len(qt), NF_C))
    _lib.feats(len(qt), C_(qt), C_(np.radians(qla)), C_(np.radians(qlo)), float(delay), len(cat["t"]), C_(cat["t"]),
               C_(np.radians(cat["la"])), C_(np.radians(cat["lo"])), C_(cat["m"]), C_(cat["dep"]), out)
    return out


def tidy(F):
    """Raw C features to model features (logs, means)."""
    d = pd.DataFrame(F, columns=C_NAMES)
    o = pd.DataFrame(index=d.index)
    for c_ in C_NAMES[:15]:
        o["log1p_" + c_] = np.log1p(d[c_])
    for c_ in C_NAMES[15:23] + ["mmax_r500_t730"]:
        o[c_] = d[c_].where(d[c_] > 0, np.nan)
    for c_ in ["days_last_r25", "days_last_r75", "days_last_r200", "days_m6_r75", "days_m6_r200", "days_m7_r500"]:
        o["log10_" + c_] = np.log10(np.maximum(d[c_], 1.0 / 1440.0))
    o["log10_dist_last_1d"] = np.log10(np.maximum(d["dist_last_1d"], 0.1))
    o["log10_dist_last_30d"] = np.log10(np.maximum(d["dist_last_30d"], 0.1))
    o["mean_exc_r150"] = (d["sum_exc_r150"] / d["n_r150_t3650"]).where(d["n_r150_t3650"] >= 5, np.nan)
    o["mean_dep_r75"] = (d["sum_dep_r75"] / d["n_r75_t3650_d"]).where(d["n_r75_t3650_d"] >= 1, np.nan)
    o["log10_mom_r200_t30"] = np.log10(d["mom_r200_t30"] + 1e-6)
    o["log10_mom_r200_t365"] = np.log10(d["mom_r200_t365"] + 1e-6)
    return o


def raw_catalog(g, z):
    """All downloaded quakes of the zone (M4.5+), time-sorted, zone-local longitudes as in the study."""
    c = pd.read_csv(f"{g['Z']}/cat_{g['safe'](z)}.csv", parse_dates=["time"])
    c["magnitude"] = np.round(c.magnitude, 1)
    c["t"] = (c.time - g["D0"]) / pd.Timedelta(days=1)
    c = c.sort_values("t").reset_index(drop=True)
    return dict(t=c.t.to_numpy(), la=c.latitude.to_numpy(), lo=c.longitude.to_numpy(), m=c.magnitude.to_numpy(),
                dep=c.depth.to_numpy(dtype=float), id=c.id.to_numpy())


def zone_extras(g, z):
    """Polygon, background model and the parameter file of the study's strong ETAS fit."""
    pj = json.load(open(f"{g['FITS']}/parameters_{g['safe'](z)}_freebg_full.json"))
    return dict(poly=Polygon(g["zones"][z]["coords"]), bm=g["background_model"](pj, g["FITS"]), pj=pj)


def trig_at(g, zd, qt, qla, qlo, delay):
    """Triggered strong-ETAS density (M >= mc, per day per km^2) at query points from quakes reported by then
    (t_j < qt - delay), via the C rate with times shifted by the delay: c -> c + delay, k0 -> k0 e^{-delay/tau}."""
    k0, a, c, om, tau, d, gm, rh = zd["par"]
    out = np.empty(len(qt))
    g["st"].st_rate(len(qt), C_(qt), C_(np.radians(qla)), C_(np.radians(qlo)), len(zd["t"]), C_(zd["t"] + delay),
                    C_(np.radians(zd["la"])), C_(np.radians(zd["lo"])), C_(zd["mp"]),
                    k0 * np.exp(-delay / tau), a, c + delay, om, tau, d, gm, rh, g["REARTH"], out)
    return out


def expected_parts(g, zd, ex, T1, T2, delay):
    """Background expected count, in-zone background component weights, and each quake's expected
    aftershocks (M >= mc, in zone) inside [T1, T2), counting only after the delay."""
    k0, a, c, om, tau, d, gm, rh = zd["par"]
    bm = ex["bm"]
    fin_bg = g["fin_gauss"](bm["la"], bm["lo"], np.sqrt(bm["bw_sq"]), ex["poly"])
    wb = bm["w"] * fin_bg
    t = zd["t"]
    sel = t < T2 - delay
    E = np.zeros(t.size)
    if sel.any():
        lo = np.maximum(T1 - t[sel], delay)
        hi = T2 - t[sel]
        ok = hi > lo
        Es = np.zeros(int(sel.sum()))
        Es[ok] = zd["prod"][sel][ok] * eng.TI(c, om, tau, lo[ok], hi[ok])
        E[sel] = Es
    return wb, wb.sum() * (T2 - T1), E


def _in_poly(poly, la, lo):
    return shapely.contains_xy(poly, la, lo)


def sample_controls(g, zd, ex, T1, T2, delay, r, rng, max_tries=200):
    """Control points drawn from strong ETAS's intensity over [T1, T2): about r per unit expected count.
    Returns (t, la, lo, Lam) with Lam the expected M >= mc count the controls represent."""
    k0, a, c, om, tau, d, gm, rh = zd["par"]
    wb, Lbg, E = expected_parts(g, zd, ex, T1, T2, delay)
    Ltr = E.sum()
    Lam = Lbg + Ltr
    n = int(round(r * Lam))
    nb, nt = rng.multinomial(n, [Lbg / Lam, Ltr / Lam])
    bm, poly = ex["bm"], ex["poly"]
    # background: component by in-zone weight, Gaussian offset, keep in-zone points
    sd = np.sqrt(bm["bw_sq"])
    out_t, out_la, out_lo = [], [], []
    if nb:
        # wb already includes each Gaussian's in-zone fraction. Redraw offsets
        # for rejected points while keeping the chosen component fixed.
        j = rng.choice(wb.size, size=nb, p=wb / wb.sum())
        la = np.empty(nb)
        lo = np.empty(nb)
        todo = np.arange(nb)
        for _ in range(max_tries):
            jj = j[todo]
            la[todo] = bm["la"][jj] + rng.normal(0, sd, todo.size) / 111.195
            lo[todo] = bm["lo"][jj] + rng.normal(0, sd, todo.size) / (111.195 * np.cos(np.radians(bm["la"][jj])))
            keep = _in_poly(poly, la[todo], lo[todo])
            todo = todo[~keep]
            if not todo.size:
                break
        if todo.size:
            raise RuntimeError(f"Failed to place {todo.size} background controls in the zone after {max_tries} tries")
        out_la.append(la)
        out_lo.append(lo)
        out_t.append(rng.uniform(T1, T2, nb))
    # triggered: parent by expected count, time from its truncated kernel, place from its distance kernel
    counts = rng.multinomial(nt, E / Ltr) if Ltr > 0 else np.zeros(E.size, int)
    par_ = np.nonzero(counts)[0]
    if par_.size:
        tpar = zd["t"][par_]
        lo_ = np.maximum(T1 - tpar, delay)
        hi_ = T2 - tpar
        K = 256
        x = np.linspace(0.0, 1.0, K)[None, :]
        grid = np.exp(np.log(lo_ + c)[:, None] + x * (np.log(hi_ + c) - np.log(lo_ + c))[:, None]) - c
        grid[:, 0] = lo_
        grid[:, -1] = hi_
        cum = eng.TI(c, om, tau, np.repeat(lo_, K), grid.ravel()).reshape(par_.size, K)
        cum = cum / cum[:, -1:]
        rep = np.repeat(np.arange(par_.size), counts[par_])
        u = rng.random(rep.size)
        s = np.array([np.interp(u[i], cum[rep[i]], grid[rep[i]]) for i in range(rep.size)])
        ts = tpar[rep] + s
        D2 = zd["D"][par_][rep]
        la0, lo0 = zd["la"][par_][rep], zd["lo"][par_][rep]
        la_s = np.full(rep.size, np.nan)
        lo_s = np.full(rep.size, np.nan)
        todo = np.arange(rep.size)
        tries = 0
        while todo.size and tries < max_tries:
            uu = rng.random(todo.size)
            th = rng.random(todo.size) * 2 * np.pi
            rr = np.sqrt(D2[todo] * ((1 - uu) ** (-1.0 / rh) - 1))
            la = la0[todo] + rr * np.cos(th) / 111.195
            lo = lo0[todo] + rr * np.sin(th) / (111.195 * np.cos(np.radians(la0[todo])))
            keep = _in_poly(poly, la, lo) & (np.abs(la) < 89.9)
            la_s[todo[keep]] = la[keep]
            lo_s[todo[keep]] = lo[keep]
            todo = todo[~keep]
            tries += 1
        ok = np.isfinite(la_s)
        out_t.append(ts[ok]); out_la.append(la_s[ok]); out_lo.append(lo_s[ok])
    t_ = np.concatenate(out_t) if out_t else np.zeros(0)
    la_ = np.concatenate(out_la) if out_la else np.zeros(0)
    lo_ = np.concatenate(out_lo) if out_lo else np.zeros(0)
    return t_, la_, lo_, Lam


class Slab:
    """Slab2 depth and dip at a point (nearest grid node within 40 km), and distance to the nearest
    slab node shallower than 15 km (a trench proxy)."""

    def __init__(self, slab_dir, every=2):
        def load(kind):
            pts, val = [], []
            for f in sorted(glob.glob(f"{slab_dir}/*_slab2_{kind}_*.xyz")):
                dd = pd.read_csv(f, header=None, names=["lon", "lat", "v"]).dropna().to_numpy()[::every]
                pts.append(dd[:, :2]); val.append(dd[:, 2])
            p = np.concatenate(pts)
            return p, np.concatenate(val)
        pd_, vd = load("dep")
        pp, vp = load("dip")
        self.vd, self.vp = vd, vp
        self.td = cKDTree(eng._xyz(pd_[:, 1], (pd_[:, 0] + 180) % 360 - 180))
        self.tp = cKDTree(eng._xyz(pp[:, 1], (pp[:, 0] + 180) % 360 - 180))
        sh = vd > -15.0
        self.tt = cKDTree(eng._xyz(pd_[sh, 1], (pd_[sh, 0] + 180) % 360 - 180))

    def __call__(self, lat, lon_real):
        q = eng._xyz(lat, lon_real)
        chord = lambda km: 2 * np.sin(km / (2 * 6371.0))
        dd, i = self.td.query(q, distance_upper_bound=chord(40.0))
        depth = np.where(np.isfinite(dd), -self.vd[np.minimum(i, self.vd.size - 1)], np.nan)
        dp_, ip = self.tp.query(q, distance_upper_bound=chord(40.0))
        dip = np.where(np.isfinite(dp_), self.vp[np.minimum(ip, self.vp.size - 1)], np.nan)
        dt_, _ = self.tt.query(q, distance_upper_bound=chord(2000.0))
        dist = np.where(np.isfinite(dt_), 2 * 6371.0 * np.arcsin(np.minimum(dt_ / 2, 1.0)), 2000.0)
        return depth, dip, dist


class GlobalActivity:
    """Counts of quakes anywhere in the 57 zones (deduplicated by id) before t - delay."""

    def __init__(self, cats):
        ids, t, m = [], [], []
        for cat in cats:
            ids.append(cat["id"]); t.append(cat["t"]); m.append(cat["m"])
        d = pd.DataFrame(dict(id=np.concatenate(ids), t=np.concatenate(t), m=np.concatenate(m))).drop_duplicates("id")
        self.t6 = np.sort(d.t[d.m >= 5.95].to_numpy())
        self.t7 = np.sort(d.t[d.m >= 6.95].to_numpy())

    def __call__(self, qt, delay):
        known6 = np.searchsorted(self.t6, qt - delay)
        known7 = np.searchsorted(self.t7, qt - delay)
        out = {}
        for T in (7.0, 30.0):
            out[f"log1p_global_m6_t{int(T)}"] = np.log1p(known6 - np.searchsorted(self.t6, qt - T))
        out["log1p_global_m7_t365"] = np.log1p(known7 - np.searchsorted(self.t7, qt - 365.0))
        return out
