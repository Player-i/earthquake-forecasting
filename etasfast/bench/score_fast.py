"""Weekly forecasts and scores for the strong-ETAS study, with the per-week loops in C (etasfast.forecast).

Run inside the project kernel after exec'ing .cache/etas/st_lib.py (which defines StrongZone, BasicZone,
window, bg_density, smooth_map, SMOOTH, BETA, basic, sw, W, ...). The zone models are built by the same
steps as st_lib's StrongZone and BasicZone, with the same random draws, with two changes that leave every
number as it was: the region polygon is prepared once (shapely.prepare: the same point-in-polygon answers,
faster), and each cascade matrix comes from one vectorized call of the same time-integral function
instead of 406 separate calls. The week loops and the target densities run in C (same formulas).
"""
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Polygon

from etas.inversion import _time_integral
from etasfast import forecast as efc


def _cascade_matrix(tint, Eprod, NB, DELTA):
    """st_lib.cascade_matrix_fn with all (i, k) cells in one call: same lower/upper limits, same mean."""
    us = (np.arange(16) + 0.5) / 16 * DELTA
    I, K = np.nonzero(np.triu(np.ones((NB, NB), bool)))          # i <= k, as the double loop
    lo_ = np.maximum(K[:, None] * DELTA - (I[:, None] * DELTA + us[None, :]), 0.0)
    hi_ = (K[:, None] + 1) * DELTA - (I[:, None] * DELTA + us[None, :])
    vals = np.asarray(tint(lo_.ravel(), hi_.ravel()), float).reshape(lo_.shape)
    A = np.zeros((NB, NB))
    for r in range(len(I)):
        A[K[r], I[r]] = Eprod * np.mean(vals[r])
    return A


class _Strong:
    """st_lib.StrongZone, same attributes and numbers."""
    def __init__(self, z, pj, fit_dir, g):
        P, NB, DELTA = g["P"], g["NB"], g["DELTA"]
        self.z, self.pj = z, pj
        par = pj["final_parameters"]
        self.par = par
        mc_min = pj["m_ref"] - pj["delta_m"] / 2
        ev = g["zone_events"](z)
        self.poly = Polygon(g["zones"][z]["coords"])
        shapely.prepare(self.poly)
        self.tj, self.la, self.lo = ev.t.to_numpy(), ev.latitude.to_numpy(), ev.longitude.to_numpy()
        self.mp = ev.magnitude.to_numpy() - mc_min
        k0, a_, c_, om, tau, d_, gm, rh = P(par)
        self.tp = (c_, om, tau)
        D2 = d_ * np.exp(gm * self.mp)
        self.fin = g["fin_kernel"](self.la, self.lo, D2, rh, self.poly, K=128)
        self.prod = k0 * np.exp(a_ * self.mp) * np.pi * D2 ** (-rh) / rh * self.fin
        self.bm = g["background_model"](pj, fit_dir)
        self.bg_day = g["bg_integral"](self.bm, self.poly, pj["area"], 1.0)
        Eprod = k0 * g["EG"](pj["beta"], a_ - rh * gm, 9.5 - mc_min) * np.pi * d_ ** (-rh) / rh * np.mean(self.fin)
        self.IA = np.linalg.inv(np.eye(NB) - _cascade_matrix(lambda lo_, hi_: _time_integral(c_, om, tau, lo_, hi_), Eprod, NB, DELTA))


class _Basic:
    """st_lib.BasicZone, same attributes and numbers."""
    def __init__(self, z, b, g):
        NB, DELTA, ZMC, F_all = g["NB"], g["DELTA"], g["ZMC"], g["F_all"]
        ev = g["zone_events"](z)
        zi = g["ZN"].index(z)
        self.b = b
        self.tj = ev.t.to_numpy()
        self.w = np.exp(b["alpha"] * (ev.magnitude.to_numpy() - (ZMC[z] - 0.05)))
        self.mu = b["mu"][zi]
        self.tint = lambda lo_, hi_: F_all(hi_, b["c"], b["p"])[0] - F_all(lo_, b["c"], b["p"])[0]
        Eprod = b["K"] * g["EG"](g["BETA"][z], b["alpha"], 9.5 - (ZMC[z] - 0.05))
        self.IA = np.linalg.inv(np.eye(NB) - _cascade_matrix(self.tint, Eprod, NB, DELTA))


def _smooth_map(z, t_end_d, g, bw=30.0):
    """st_lib.smooth_map with a prepared polygon."""
    ev = g["zone_events"](z)
    trn = ev[(ev.t >= g["T0d"]) & (ev.t < t_end_d)]
    poly = Polygon(g["zones"][z]["coords"])
    shapely.prepare(poly)
    norm = np.sum(g["fin_gauss"](trn.latitude.to_numpy(), trn.longitude.to_numpy(), bw, poly))
    return dict(kind="free", la=trn.latitude.to_numpy(), lo=trn.longitude.to_numpy(), w=np.full(len(trn), 1.0 / max(norm, 1e-9)),
                bw_sq=bw ** 2)


def score_zone_fast(z, pj, fit_dir, g, Mts=(6.0, 7.0)):
    """Same output as st_lib.score_zone_final(z, pj, fit_dir). g: the st_lib globals (a dict)."""
    basic, sw, W, P = g["basic"], g["sw"], g["W"], g["P"]
    szn = _Strong(z, pj, fit_dir, g)
    bzn = _Basic(z, basic["full"], g)
    c_, om, tau = szn.tp
    Ds = efc.strong_weeks(sw, szn.tj, szn.prod, c_, om, tau, szn.bg_day, NB=g["NB"])
    CFs, Cs = efc.cascade(szn.IA, Ds)
    b = bzn.b
    Db = efc.basic_weeks(sw, bzn.tj, bzn.w, b["K"], b["c"], b["p"], bzn.mu, NB=g["NB"])
    CFb, Cb = efc.cascade(bzn.IA, Db)
    T0d, T2d_, S0w, D0 = g["T0d"], g["T2d_"], g["S0w"], g["D0"]
    C_ref = np.full(W, g["SMOOTH"][z]["n"] / (T2d_ - T0d) * 7)
    smap = _smooth_map(z, T2d_, g)
    ev = g["zone_events"](z)
    mp = szn.mp
    rows, det = [], []
    for Mt in Mts:
        tg = ev[(ev.magnitude >= Mt) & (ev.t >= S0w) & (ev.t < S0w + 7 * W)]
        wk = ((tg.t.to_numpy() - S0w) // 7).astype(int)
        if len(tg):
            trig = efc.window(sw[wk], 7.0, tg.latitude.to_numpy(), tg.longitude.to_numpy(), szn.tj, szn.la, szn.lo, mp, *P(szn.par),
                              R=g["REARTH"])
            L_s = (g["bg_density"](szn.bm, tg.latitude.to_numpy(), tg.longitude.to_numpy()) * 7 + trig) * CFs[wk]
            u = g["bg_density"](smap, tg.latitude.to_numpy(), tg.longitude.to_numpy())
            L_b, L_r = Cb[wk] * u, C_ref[wk] * u
        else:
            L_s = L_b = L_r = np.array([])
        Pt = np.exp(-g["BETA"][z] * (Mt - g["ZMC"][z]))
        for per, wsel in (("2010-2019", sw < T2d_), ("2020-2026", sw >= T2d_)):
            kk = wsel[wk] if len(tg) else np.array([], bool)
            rows.append(dict(zone=z, Mt=Mt, period=per, n=int(kk.sum()),
                             ll_strong=float(np.sum(np.log(L_s[kk] / L_r[kk])) - Pt * np.sum(Cs[wsel] - C_ref[wsel])),
                             ll_basic=float(np.sum(np.log(L_b[kk] / L_r[kk])) - Pt * np.sum(Cb[wsel] - C_ref[wsel])),
                             exp_strong=float(Pt * np.sum(Cs[wsel])), exp_basic=float(Pt * np.sum(Cb[wsel])),
                             exp_ref=float(Pt * np.sum(C_ref[wsel]))))
        L0 = g["zones"][z]["L0"]
        for i in range(len(tg)):
            det.append(dict(zone=z, Mt=Mt, id=tg.id.iloc[i], time=str(tg.time.iloc[i]), magnitude=float(tg.magnitude.iloc[i]),
                            latitude=float(tg.latitude.iloc[i]), longitude=float(((tg.longitude.iloc[i] + L0 + 180) % 360) - 180),
                            week_start=str((D0 + pd.Timedelta(days=float(sw[wk[i]]))).date()),
                            gain_strong=float(L_s[i] / L_r[i]), gain_basic=float(L_b[i] / L_r[i])))
    return rows, det
