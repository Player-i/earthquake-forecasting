"""Scoring of forecasts updated after every quake, against the map, by period.

Periods and the map each one uses (the study's map rebuilt from quakes 2000-01-01 to the period start):
  rep   2004-12-31 to 2010-01-01   map from 2000-2004   (replication years)
  fit   2010-01-01 to 2017-01-06   map from 2000-2009   (choosing settings)
  check 2017-01-06 to 2020-01-03   map from 2000-2009   (checking choices)
  test  2020-01-03 to 2026-12-04   map from 2000-2019   (final test, the study's weekly test weeks)
Score of a model against the map for quakes of M >= Mt in a window:
  sum over targets of ln(rate / map rate) - Pt (expected count - map expected count), Pt = e^{-beta (Mt - mc)};
gain per quake = exp(score / targets).
"""
import numpy as np

B_REP, B_FIT, B_CHECK, B_TEST, B_END = 5478.0, 7305.0, 9867.0, 10959.0, 13486.0
BOUNDS = np.array([B_REP, B_FIT, B_CHECK, B_TEST, B_END])
WINDOWS = {"rep": (B_REP, B_FIT), "fit": (B_FIT, B_CHECK), "check": (B_CHECK, B_TEST), "test": (B_TEST, B_END)}
MAP_END = {"rep": B_REP, "fit": B_FIT, "check": B_FIT, "test": 10957.0}


def zone_record(zd, g, eng, maps, strong, basic):
    """Per-zone record: rates at every quake for each model, and expected counts per window."""
    t = zd["t"]
    rec = dict(z=zd["z"], t=t, m=zd["m"], mc=zd["mc"], beta=zd["beta"], lam_s=zd["mu_ev"] + strong["trig"],
               rate_b=basic[0], win={})
    bi = {b: i for i, b in enumerate(BOUNDS)}
    for w, (T1, T2) in WINDOWS.items():
        smap, cref = maps[w]
        L = T2 - T1
        rec["win"][w] = dict(T1=T1, T2=T2, cref=cref, u=g["bg_density"](smap, zd["la"], zd["lo"]),
                             Ls=zd["bg_day"] * L + strong["Cb"][bi[T2]] - strong["Cb"][bi[T1]],
                             Lb=zd["basic"]["mu"] * L + basic[1][bi[T2]] - basic[1][bi[T1]], Lm=cref * L)
    return rec


def model_terms(rec, w, Mt, weights=(1.0, 0.0, 0.0), lam_s=None, Ls=None):
    """(sum of ln(rate / map rate) over targets, Pt x (expected - map expected), number of targets) for a
    linear pool of strong (optionally replaced), basic and map with the given weights."""
    W = rec["win"][w]
    sel = (rec["t"] >= W["T1"]) & (rec["t"] < W["T2"]) & (rec["m"] >= Mt - 1e-9)
    ls = rec["lam_s"] if lam_s is None else lam_s
    LS = W["Ls"] if Ls is None else Ls
    ws, wb, wm = weights
    lm = W["cref"] * W["u"][sel]
    lam = ws * ls[sel] + wb * rec["rate_b"][sel] * W["u"][sel] + wm * lm
    Pt = np.exp(-rec["beta"] * (Mt - rec["mc"]))
    Lam = ws * LS + wb * W["Lb"] + wm * W["Lm"]
    return float(np.sum(np.log(lam / lm))), float(Pt * (Lam - W["Lm"])), int(sel.sum())


def gain(recs, w, Mt, **kw):
    s = c = n = 0.0
    for r in recs:
        a, b, k = model_terms(r, w, Mt, **kw)
        s += a; c += b; n += k
    return float(np.exp((s - c) / n)), s - c, int(n)
