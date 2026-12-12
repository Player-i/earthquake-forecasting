"""Forecast v2: strong ETAS updated after every quake, with two causal upgrades.

Per zone, over the zone catalogue in time order (1990 on):
- rate at each quake from every earlier quake, st_lib's kernel
  k0 e^{a m'} e^{-dt/tau} (dt + c)^{-1-omega} (r^2 + d e^{gamma m'})^{-1-rho}, haversine r (R = 6378.1 km),
  plus the fitted background density (st_lib.bg_density);
- expected count (compensator) up to any time: background rate x time, plus each earlier quake's in-zone
  productivity x the time integral of its kernel.
Upgrades, both using only quakes before the moment forecast:
- spread rates (a0 < inf): quake i's aftershock rate is scaled by (a0 + n_i) / (a0 + L_i(t)), with n_i the
  aftershocks it has had so far (branching probabilities at their times) and L_i(t) their expected number
  under strong ETAS. Between quakes the compensator is exact: (a0 + n_i) ln((a0 + L_i(b)) / (a0 + L_i(a))).
- rupture shapes (stretch > 0): quakes of M >= M_STRETCH spread their distance kernel evenly over NLINE
  points on a line through the epicentre along the local Slab2 strike, length stretch x 10^(RL_A + RL_B M) km.
  The kernel's total is unchanged; its in-zone share is re-estimated as in st_lib.fin_kernel.
Basic ETAS (time only, spread by the map) and the map itself are closed-form (basic_rates, map_rates).
All rates are per day per km^2 for quakes of M >= the zone's completeness; Pt scales them to a target size.
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")) if "__file__" in globals() else _os.getcwd())
import glob
import json
import sys

import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree

sys.path.insert(0, REPO_ROOT + "/etasfast")
from etasfast.core import time_integral as TI  # noqa: E402

R_EARTH = 6378.1
M_STRETCH = 6.5
RL_A, RL_B = -2.44, 0.59      # subsurface rupture length, all slip types (Wells and Coppersmith 1994)
NLINE = 11


def hav_km(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    s1, s2 = np.sin(0.5 * (la2 - la1)), np.sin(0.5 * (lo2 - lo1))
    h = np.minimum(s1 * s1 + np.cos(la1) * np.cos(la2) * s2 * s2, 1.0)
    return 2.0 * R_EARTH * np.arcsin(np.sqrt(h))


def _xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


class SlabStrike:
    """Strike (degrees from north) of the nearest Slab2 point within max_km, else NaN."""

    def __init__(self, slab_dir, every=3):
        pts, val = [], []
        for f in sorted(glob.glob(f"{slab_dir}/*_slab2_str_*.xyz")):
            d = pd.read_csv(f, header=None, names=["lon", "lat", "v"]).dropna().to_numpy()[::every]
            pts.append(d[:, :2]); val.append(d[:, 2])
        p = np.concatenate(pts)
        self.v = np.concatenate(val)
        self.tree = cKDTree(_xyz(p[:, 1], (p[:, 0] + 180) % 360 - 180))

    def __call__(self, lat, lon, max_km=150.0):
        dist, i = self.tree.query(_xyz(lat, lon), distance_upper_bound=2 * np.sin(max_km / (2 * 6371.0)))
        out = np.full(len(np.atleast_1d(lat)), np.nan)
        ok = np.isfinite(dist)
        out[ok] = self.v[i[ok]]
        return out


def prep_zone(z, g, slab=None):
    """Everything the scorers need for zone z, from st_lib (passed as g = its globals)."""
    pj = json.load(open(f"{g['FITS']}/parameters_{g['safe'](z)}_freebg_full.json"))
    szn = g["StrongZone"](z, pj, g["FITS"])
    ev = g["zone_events"](z)
    k0, a, c, om, tau, d, gm, rh = g["P"](szn.par)
    zd = dict(z=z, t=szn.tj, la=szn.la, lo=szn.lo, m=ev.magnitude.to_numpy(), mp=szn.mp, par=(k0, a, c, om, tau, d, gm, rh),
              prod=szn.prod.copy(), fin=szn.fin.copy(), bg_day=float(szn.bg_day), mu_ev=g["bg_density"](szn.bm, szn.la, szn.lo),
              poly=szn.poly, L0=g["zones"][z]["L0"], mc=float(g["ZMC"][z]), beta=float(g["BETA"][z]), szn=szn, bm=szn.bm)
    zd["A"] = k0 * np.exp(a * szn.mp)
    zd["D"] = d * np.exp(gm * szn.mp)
    zd["prodfull"] = zd["A"] * np.pi * zd["D"] ** (-rh) / rh
    b = g["basic"]["full"]
    zd["basic"] = dict(mu=float(b["mu"][g["ZN"].index(z)]), K=float(b["K"]), c=float(b["c"]), p=float(b["p"]),
                       w=np.exp(b["alpha"] * (zd["m"] - (zd["mc"] - 0.05))))
    big = np.nonzero(zd["m"] >= M_STRETCH - 1e-9)[0]
    zd["big"] = big
    zd["strike"] = slab(zd["la"][big], ((zd["lo"][big] + zd["L0"] + 180) % 360) - 180) if (slab is not None and big.size) else np.full(big.size, np.nan)
    return zd


def rupture_lines(zd, stretch, K=128, seed=0):
    """Line points (n x NLINE) for big quakes with a known strike, and their in-zone kernel shares."""
    big = zd["big"][np.isfinite(zd["strike"])]
    if stretch <= 0 or big.size == 0:
        return None
    s = np.isfinite(zd["strike"])
    phi = np.radians(zd["strike"][s])
    L = stretch * 10 ** (RL_A + RL_B * zd["m"][big])
    pos = ((np.arange(NLINE) + 0.5) / NLINE - 0.5)[None, :] * L[:, None]
    la = zd["la"][big][:, None] + pos * np.cos(phi)[:, None] / 111.195
    lo = zd["lo"][big][:, None] + pos * np.sin(phi)[:, None] / (111.195 * np.cos(np.radians(zd["la"][big]))[:, None])
    rng = np.random.default_rng(seed)
    rh = zd["par"][7]
    pick = rng.integers(0, NLINE, (big.size, K))
    u = rng.random((big.size, K)); th = rng.random((big.size, K)) * 2 * np.pi
    r = np.sqrt(zd["D"][big][:, None] * ((1 - u) ** (-1 / rh) - 1))
    cla = np.take_along_axis(la, pick, 1); clo = np.take_along_axis(lo, pick, 1)
    pla = cla + r * np.cos(th) / 111.195
    plo = clo + r * np.sin(th) / (111.195 * np.cos(np.radians(cla)))
    fin = shapely.contains_xy(zd["poly"], pla.ravel(), plo.ravel()).reshape(big.size, K).mean(1)
    return dict(idx=big, la=la, lo=lo, fin=fin)


def spatial(zd, k, parents, lines):
    """Distance-kernel values at quake k from the given parents (indices), line-averaged for stretched ones."""
    rh = zd["par"][7]
    r2 = hav_km(zd["la"][k], zd["lo"][k], zd["la"][parents], zd["lo"][parents]) ** 2
    sp = (r2 + zd["D"][parents]) ** (-(1.0 + rh))
    if lines is not None:
        pos = np.searchsorted(parents, lines["idx"])
        inl = (pos < parents.size)
        inl[inl] = parents[pos[inl]] == lines["idx"][inl]
        if inl.any():
            q = np.nonzero(inl)[0]
            r2l = hav_km(zd["la"][k], zd["lo"][k], lines["la"][q], lines["lo"][q]) ** 2
            sp[pos[q]] = np.mean((r2l + zd["D"][lines["idx"][q]][:, None]) ** (-(1.0 + rh)), 1)
    return sp


def run_strong(zd, bounds, a0=np.inf, stretch=0.0, keep=False, on_bound=None, delay=0.0):
    """Triggered rate at every quake (from all earlier ones) and the cumulative triggered expected count at
    each time in `bounds`, for spread-rate prior a0 (inf: plain strong ETAS) and rupture stretch.
    keep=True also returns each quake's final productivity multiplier and aftershock count.
    on_bound(b, k, n, lam): called at each bound (spread-rate mode only) with the bound's index, the number
    of earlier quakes k, their aftershock counts so far and their expected counts so far (read-only).
    delay (days, plain mode only): a quake starts to count only `delay` after it happened, as for a forecaster
    whose catalogue arrives late; its aftershocks before then get no rate from it and no expected count."""
    t = zd["t"]
    N = t.size
    k0, a, c, om, tau, d, gm, rh = zd["par"]
    prod = zd["prod"].copy()
    lines = rupture_lines(zd, stretch)
    if lines is not None:
        prod[lines["idx"]] = zd["prodfull"][lines["idx"]] * lines["fin"]
    bounds = np.asarray(bounds, float)
    trig = np.zeros(N)
    plain = np.isinf(a0)
    if plain:
        for k in range(1, N):
            par = np.arange(k)
            dt = t[k] - t[:k]
            ok = dt > delay
            if ok.any():
                p_ = par[ok]
                trig[k] = np.sum(zd["A"][p_] * np.exp(-dt[ok] / tau) * (dt[ok] + c) ** (-(1.0 + om)) * spatial(zd, k, p_, lines))
        Cb = np.array([np.sum(prod[t < T - delay] * TI(c, om, tau, np.full(int((t < T - delay).sum()), float(delay)), T - t[t < T - delay]))
                       for T in bounds])
        return dict(trig=trig, Cb=Cb, prod=prod)
    assert delay == 0.0, "delays are implemented for plain mode only"
    n = np.zeros(N)
    lam_prev = np.zeros(N)
    C = 0.0
    Cb = np.zeros(bounds.size)
    order = np.argsort(bounds)
    bi = 0
    k = 0
    while k < N or bi < bounds.size:
        is_bound = bi < bounds.size and (k >= N or bounds[order[bi]] <= t[k])
        tt = bounds[order[bi]] if is_bound else t[k]
        if k:
            lam = prod[:k] * TI(c, om, tau, np.zeros(k), np.maximum(tt - t[:k], 0.0))
            C += np.sum((a0 + n[:k]) * np.log1p((lam - lam_prev[:k]) / (a0 + lam_prev[:k])))
            lam_prev[:k] = lam
        if is_bound:
            Cb[order[bi]] = C
            if on_bound is not None:
                on_bound(order[bi], k, n[:k], lam_prev[:k])
            bi += 1
            continue
        if k:
            dt = tt - t[:k]
            ok = dt > 0
            par = np.nonzero(ok)[0]
            if par.size:
                gij = zd["A"][par] * np.exp(-dt[par] / tau) * (dt[par] + c) ** (-(1.0 + om)) * spatial(zd, k, par, lines)
                contrib = gij * (a0 + n[par]) / (a0 + lam[par])
                trig[k] = contrib.sum()
                n[par] += contrib / (zd["mu_ev"][k] + trig[k])
        k += 1
    out = dict(trig=trig, Cb=Cb, prod=prod)
    if keep:
        out["n"] = n
        out["mult_end"] = (a0 + n) / (a0 + lam_prev)
    return out


def basic_rates(zd, bounds, delay=0.0):
    """Basic ETAS (time only): zone rate at every quake from earlier ones, and the cumulative expected count
    at each bound. The map spreads both over the zone. delay as in run_strong."""
    b = zd["basic"]
    t = zd["t"]
    rate = np.zeros(t.size)
    for k in range(1, t.size):
        dt = t[k] - t[:k]
        ok = dt > delay
        rate[k] = b["K"] * np.sum(b["w"][:k][ok] * (dt[ok] + b["c"]) ** (-b["p"]))
    F = lambda x: (b["c"] ** (1 - b["p"]) - (x + b["c"]) ** (1 - b["p"])) / (b["p"] - 1)
    Cb = np.array([b["K"] * np.sum(b["w"][t < T - delay] * (F(T - t[t < T - delay]) - F(delay))) for T in np.asarray(bounds, float)])
    return rate + b["mu"], Cb


def period_map(z, g, t_end):
    """The study's map built from quakes 2000-01-01 to t_end: density model and daily zone rate."""
    smap = g["smooth_map"](z, t_end)
    ev = g["zone_events"](z)
    n = int(((ev.t >= g["T0d"]) & (ev.t < t_end)).sum())
    return smap, n / (t_end - g["T0d"])
