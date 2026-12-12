"""Time-varying completeness for strong ETAS, mirroring the ETH etas package's mc = "var" mode
(Mizrahi, Nandan and Wiemer 2021, JGR, Sect. 3.1) on etasfast's C fit.

mc_current of an event: max(mc_z, max over earlier quakes k of M >= MMIN within WIN days of
M_k - G - H log10(t - t_k)), with t in days, rounded to the 0.1 grid. As in the package:
  - only events with magnitude >= mc_current are sources or targets;
  - each target counts for zeta_j = exp(beta (mc_j - m_ref)) events above m_ref (observation_factor);
  - each source's triggering in the total rate is scaled by xi_i = exp(-(a - beta - gamma rho)(mc_i - m_ref))
    (responsibility_factor), recomputed from the current parameters at every expectation step;
  - beta is estimated by Tinti's formula from target magnitudes minus their mc_current.
The forecast uses the full rate: mu + sum over kept parents of xi_i times their kernel.
"""
import numpy as np
import pandas as pd

import importlib

import etasfast as ef

eff = importlib.import_module("etasfast.fit")
from etasfast.core import C
from etas.inversion import round_half_up
from etas.mc_b_est import estimate_beta_tinti

MMIN, WIN = 6.0, 30.0


def mc_continuous(t, m, mc_z, G, H, mmin=MMIN, win=WIN, F=1.0):
    """Continuous completeness at each event (t in days, any order) from the earlier quakes of M >= mmin:
    max(mc_z, F M_k - G - H log10(t - t_k))."""
    t = np.asarray(t, float)
    m = np.asarray(m, float)
    out = np.full(t.size, float(mc_z))
    if G is None:
        return out
    o = np.argsort(t, kind="stable")
    ts, ms = t[o], m[o]
    big = np.nonzero(ms >= mmin - 0.05)[0]
    res = out[o].copy()
    for k in big:
        j0 = np.searchsorted(ts, ts[k], side="right")
        j1 = np.searchsorted(ts, ts[k] + win, side="right")
        if j1 <= j0:
            continue
        dt = np.maximum(ts[j0:j1] - ts[k], 1e-5)
        res[j0:j1] = np.maximum(res[j0:j1], F * ms[k] - G - H * np.log10(dt))
    out[o] = res
    return out


def to_grid(mc, delta_m=0.1):
    return round_half_up(np.asarray(mc, float) / delta_m) * delta_m


def mc_current(t, m, mc_z, G, H, mmin=MMIN, win=WIN, delta_m=0.1, F=1.0):
    return np.maximum(to_grid(mc_continuous(t, m, mc_z, G, H, mmin, win, F), delta_m), mc_z)


def zone_var(cat, coords, mc_ref, G, H, timewindow_end, timewindow_start="2000-01-01 00:00:00",
             auxiliary_start="1990-01-01 00:00:00", bw_sq=900.0, delta_m=0.1, mmin=MMIN, win=WIN, F=1.0, mcc_fn=None):
    """etasfast Zone of the events at or above their mc_current, with zeta (targets) and the sources'
    completeness above m_ref; beta re-estimated as the package does in var mode."""
    cat = cat.copy()
    cat["time"] = pd.to_datetime(cat["time"])
    cat = cat[(cat.time >= pd.Timestamp(auxiliary_start)) & (cat.time < pd.Timestamp(timewindow_end))].sort_values("time")
    cat["magnitude"] = round_half_up(cat["magnitude"] / delta_m) * delta_m
    tday = ((cat.time - pd.Timestamp("1990-01-01")) / pd.Timedelta(days=1)).to_numpy()
    if mcc_fn is None:
        cat["mc_current"] = mc_current(tday, cat.magnitude.to_numpy(), mc_ref, G, H, mmin, win, delta_m, F)
    else:                                   # any per-quake completeness (on the 0.1 grid, >= mc_ref)
        cat["mc_current"] = np.maximum(mcc_fn(tday, cat.magnitude.to_numpy()), mc_ref)
    keep = cat.magnitude.to_numpy() >= cat.mc_current.to_numpy() - 1e-9
    dropped = int((~keep & (cat.magnitude.to_numpy() >= mc_ref - 1e-9)).sum())
    cat = cat[keep]
    z = ef.Zone(cat, coords, mc=mc_ref, delta_m=delta_m, auxiliary_start=auxiliary_start, timewindow_start=timewindow_start,
                timewindow_end=timewindow_end, bw_sq=bw_sq)
    mcc = cat.mc_current.reindex(z.catalog.index).to_numpy()
    z.s_dmc = C(mcc - mc_ref)
    tgt = z.s_tgt >= 0
    z.t_dmc = C(mcc[tgt] - mc_ref)
    z.beta = float(estimate_beta_tinti(z.t_mag - mcc[tgt], mc=0, delta_m=delta_m))
    z.zeta = C(np.exp(z.beta * z.t_dmc))
    z.xi = np.ones(z.n_s)
    z.n_dropped = dropped
    return z


def set_xi(z, theta):
    a, gam, rho = theta[3], theta[8], theta[9]
    z.xi = C(np.exp(-(a - z.beta - gam * rho) * z.s_dmc))


def fit_var(z, theta0, max_iterations=500, tol=1e-3):
    """etasfast.fit's EM path (Newton maximization steps, the package's stopping rule) with xi recomputed
    from the current parameters before every expectation step."""
    theta = [theta0.get(k) for k in eff.PARAMS]
    pbg = np.full(z.n_t, 0.1)
    i, diff = 0, 100.0
    while diff >= tol and i < max_iterations:
        set_xi(z, theta)
        e = eff.estep(z, theta, pbg, True)
        pbg = e["P_background"]
        new, _ = eff._mstep(z, theta, e, "newton")
        diff = eff._conv_diff(theta, new, z.area * z.T)
        theta = new
        i += 1
    set_xi(z, theta)
    e = eff.estep(z, theta, pbg, True, moments=False)
    return dict(theta=dict(zip(eff.PARAMS, theta)), iterations=i, P_background=e["P_background"], n_hat=e["n_hat"],
                zeta=z.zeta.copy(), beta=z.beta, T=z.T, bw_sq=z.bw_sq, bg_la=np.degrees(z.t_lat), bg_lo=np.degrees(z.t_lon),
                n_dropped=z.n_dropped, n_t=z.n_t, n_s=z.n_s)


def xi_of(theta, beta, dmc):
    return np.exp(-(theta["a"] - beta - theta["gamma"] * theta["rho"]) * np.asarray(dmc, float))


def fit_zone(g, z, G, H, window_end="2010-01-01 00:00:00", mmin=MMIN, win=WIN, F=1.0):
    """Strong ETAS with time-varying completeness on 2000 to window_end, started from the study's full fit."""
    import json
    pj = json.load(open(f"{g['FITS']}/parameters_{g['safe'](z)}_freebg_full.json"))
    cat = pd.read_csv(pj["fn_catalog"], parse_dates=["time"])
    zz = zone_var(cat, g["zones"][z]["coords"], pj["mc"], G, H, window_end, bw_sq=pj["bw_sq"], delta_m=pj["delta_m"],
                  mmin=mmin, win=win, F=F)
    th0 = {k: v for k, v in pj["final_parameters"].items() if v is not None}
    r = fit_var(zz, th0)
    r.update(mc=pj["mc"], G=G, H=H, mmin=mmin, win=win, F=F)
    return r


def model_from_fit(g, z, f, main, sub=None, seed=0):
    """belib.ZoneM from a var-mode fit: parents at or above their mc_current with weights xi, background
    weights P_background * zeta / T at the fit's targets; optional smaller quakes as a set 'sub' (w = 1)."""
    import belib as bl
    from shapely.geometry import Polygon
    mc = f["mc"]
    par = bl.theta_tuple(f["theta"])
    poly = Polygon(g["zones"][z]["coords"])
    m = np.round(np.asarray(main["m"], float), 1)
    mcc = mc_current(main["t"], m, mc, f["G"], f["H"], f.get("mmin", MMIN), f.get("win", WIN), F=f.get("F", 1.0))
    keep = m >= mcc - 1e-9
    xi = xi_of(f["theta"], f["beta"], mcc[keep] - mc)
    ps = [bl.PSet("main", np.asarray(main["t"])[keep], np.asarray(main["la"])[keep], np.asarray(main["lo"])[keep], m[keep],
                  mc - 0.05, par, poly, g, w=xi, seed=seed)]
    if sub is not None:
        ps.append(bl.PSet("sub", sub["t"], sub["la"], sub["lo"], sub["m"], mc - 0.05, par, poly, g, seed=seed + 1))
    pbg = np.nan_to_num(np.asarray(f["P_background"], float))
    bm = bl.free_bm(f["bg_la"], f["bg_lo"], pbg * f["zeta"] / f["T"], f["bw_sq"])
    zm = bl.ZoneM(g, z, par, bm, mc, g["BETA"][z], ps)
    zm.n_dropped_parents = int((~keep).sum())
    return zm


def high_mc_grid(drv_t, drv_m, mc_z, G, H, T1, T2, n_per=48, mmin=MMIN, win=WIN, F=1.0):
    """Time points covering every stretch of [T1, T2) where mc_current > mc_z (zone-wide), with the
    excess dmc(t) = mc_current(t) - mc_z there (0 at the ends of each stretch)."""
    drv_t = np.asarray(drv_t, float)
    drv_m = np.round(np.asarray(drv_m, float), 1)
    k = (drv_m >= mmin - 0.05) & (drv_t >= T1 - win) & (drv_t < T2)
    pts = []
    for tk, Mk in zip(drv_t[k], drv_m[k]):
        dstar = 10 ** ((F * Mk - G - mc_z - 0.05) / H)      # mc_current falls to mc_z here
        dstar = min(dstar, win)
        if dstar <= 1e-5:
            continue
        u = np.r_[0.0, np.exp(np.linspace(np.log(1e-6), np.log(dstar * 1.0001), n_per))]
        pts.append(tk + u)
    if not pts:
        return np.zeros(0), np.zeros(0)
    tg = np.unique(np.concatenate(pts))
    tg = tg[(tg >= T1) & (tg < T2)]
    # completeness at each grid time from the drivers strictly before it
    allt = np.r_[drv_t, tg]
    allm = np.r_[drv_m, np.full(tg.size, -9.0)]
    mcc = mc_current(allt, allm, mc_z, G, H, mmin, win, F=F)[drv_t.size:]
    return tg, mcc - mc_z


def zone_rate_parts(zm, tg, delay=0.0):
    """Zone-integrated rate at times tg: background and each parent set (with its multipliers)."""
    k0, a, c, om, tau, d, gm, rh = zm.par
    out = {"bg": np.full(tg.size, zm.bg_day)}
    for name, p in zm.ps.items():
        r = np.zeros(tg.size)
        if len(p):
            coef = p.w * p.prod
            for i, t in enumerate(tg):
                s = p.t < t - delay
                if s.any():
                    dt = t - p.t[s]
                    r[i] = np.sum(coef[s] * np.exp(-dt / tau) * (dt + c) ** (-1.0 - p.om[s]))
        out[name] = r
    return out


def unobserved(zm, f, drv_t, drv_m, T1, T2, delay=0.0, beta=None):
    """Expected counts in [T1, T2) that the time-varying completeness hides: integral of
    (1 - exp(-beta dmc(t))) times the zone rate, per part (background and each parent set)."""
    beta = f["beta"] if beta is None else beta
    tg, dmc = high_mc_grid(drv_t, drv_m, f["mc"], f["G"], f["H"], T1, T2, mmin=f.get("mmin", MMIN), win=f.get("win", WIN),
                           F=f.get("F", 1.0))
    if tg.size < 2:
        return {k: 0.0 for k in ["bg", *zm.ps.keys()]}
    wgt = 1.0 - np.exp(-beta * dmc)
    parts = zone_rate_parts(zm, tg, delay)
    out = {}
    for k_, r in parts.items():
        y = wgt * r
        out[k_] = float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(tg)))
    return out
