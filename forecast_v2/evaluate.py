"""Pre-registered final evaluation of forecast v2 (results/forecast_v2_preregistration.md).

For a period (test 2020-2026 or rep 2005-2009), a reporting delay and a target size, every rung's score
against the period's map is split by week, so that 13-week blocks can be resampled:
  weekly   the study's strong ETAS, forecast once a week (st_lib.score_zone_final, re-run per period)
  plain    strong ETAS updated after every quake
  rupture  plus rupture-shaped aftershock zones for M6.5+ quakes
  blend    plus the linear pool with basic ETAS and the map
  ai       plus the weekly AI correction (frozen boosted trees), scored per cell and week
"""
import json

import numpy as np

import cells as cl
import engine as eng
import score as sc


def week_index(t, T1):
    return np.floor((t - T1) / 7.0).astype(int)


def weekly_strong(z, g, period, maps, Mts, use_map=True):
    """The study's weekly score of strong ETAS against the period's map, per week: {Mt: (score, n)}.
    use_map=False: the reference is a flat rate of 1 per km^2 per day and no expected count, so differences
    between models need no map (where the map gives a quake zero chance, its scores are infinite)."""
    T1, T2 = sc.WINDOWS[period]
    pj = json.load(open(f"{g['FITS']}/parameters_{g['safe'](z)}_freebg_full.json"))
    szn = g["StrongZone"](z, pj, g["FITS"])
    weeks = T1 + 7.0 * np.arange(int(round((T2 - T1) / 7.0)))
    CF, Cs = np.array([szn.week(s) for s in weeks]).T
    smap, cref = maps[period]
    ev = g["zone_events"](z)
    out = {}
    for Mt in Mts:
        tg = ev[(ev.magnitude >= Mt - 1e-9) & (ev.t >= T1) & (ev.t < T2)]
        wk = week_index(tg.t.to_numpy(), T1)
        lat, lon = tg.latitude.to_numpy(), tg.longitude.to_numpy()
        Pt = np.exp(-g["BETA"][z] * (Mt - g["ZMC"][z]))
        d = -Pt * (Cs - (cref * 7.0 if use_map else 0.0))
        n = np.zeros(weeks.size)
        if len(tg):
            trig = g["window"](weeks[wk], 7.0, lat, lon, szn.tj, szn.la, szn.lo, szn.mp, szn.par)
            Ls = (g["bg_density"](szn.bm, lat, lon) * 7.0 + trig) * CF[wk]
            Lr = cref * 7.0 * g["bg_density"](smap, lat, lon) if use_map else np.full(len(tg), 7.0)
            d = d + np.bincount(wk, weights=np.log(Ls / Lr), minlength=weeks.size)
            n = np.bincount(wk, minlength=weeks.size).astype(float)
        out[Mt] = (d, n)
    return out


def updated_terms(zd, zg, g, period, maps, delay, stretch, weights, G, Ngrid, Mts, use_map=True):
    """Per-week scores against the map of plain, rupture, blend and blend + AI, all updated after every quake
    with the given delay. G, Ngrid: the frozen AI correction and the grid's quake counts per cell and week of
    the period ({Mt: cells x weeks})."""
    T1, T2 = sc.WINDOWS[period]
    weeks = T1 + 7.0 * np.arange(int(round((T2 - T1) / 7.0)))
    t, m = zd["t"], zd["m"]
    plain = eng.run_strong(zd, sc.BOUNDS, delay=delay)
    rupt = eng.run_strong(zd, sc.BOUNDS, stretch=stretch, delay=delay)
    bas = eng.basic_rates(zd, sc.BOUNDS, delay=delay)
    smap, cref = maps[period]
    u = g["bg_density"](smap, zd["la"], zd["lo"])
    lam_m = cref * u
    lam = dict(plain=zd["mu_ev"] + plain["trig"], rupture=zd["mu_ev"] + rupt["trig"])
    ws, wb, wm = weights
    lam["blend"] = ws * lam["rupture"] + wb * bas[0] * u + wm * lam_m
    k0, a, c, om, tau, d, gm, rh = zd["par"]
    Wp = zd["bg_day"] * 7.0 + cl.weekly_integrals(t, weeks, zd["prod"], lambda lo, hi: eng.TI(c, om, tau, lo, hi), delay).sum(0)
    bcw, parts = cl.blend_cell_weeks(zd, zg, stretch, weights, maps, weeks, delay)
    W = dict(plain=Wp, rupture=parts["strong"].sum(0), blend=bcw.sum(0))
    Wm = cref * 7.0
    if not use_map:                                   # flat reference: 1 per km^2 per day, no expected count
        lam_m = np.ones_like(lam_m)
        Wm = 0.0
    out = {}
    for Mt in Mts:
        sel = (t >= T1) & (t < T2) & (m >= Mt - 1e-9)
        wk = week_index(t[sel], T1)
        Pt = np.exp(-zd["beta"] * (Mt - zd["mc"]))
        n = np.bincount(wk, minlength=weeks.size).astype(float)
        r = {}
        for key in ("plain", "rupture", "blend"):
            r[key] = np.bincount(wk, weights=np.log(lam[key][sel] / lam_m[sel]), minlength=weeks.size) - Pt * (W[key] - Wm)
        ai_part = (Ngrid[Mt] * np.log(G)).sum(0) - Pt * ((G - 1.0) * bcw).sum(0)
        r["ai"] = r["blend"] + ai_part
        out[Mt] = dict(r, n=n, n_grid=Ngrid[Mt].sum(0))
    return out


def block_ci(d, n, block=13, B=2000, seed=1):
    """Gain per quake exp(sum d / sum n) and its 95% interval from resampling blocks of weeks."""
    nb = int(np.ceil(d.size / block))
    D = np.array([d[i * block:(i + 1) * block].sum() for i in range(nb)])
    Nn = np.array([n[i * block:(i + 1) * block].sum() for i in range(nb)])
    idx = np.random.default_rng(seed).integers(0, nb, (B, nb))
    gb = np.exp(D[idx].sum(1) / Nn[idx].sum(1))
    return float(np.exp(d.sum() / n.sum())), [float(x) for x in np.percentile(gb, [2.5, 97.5])]
