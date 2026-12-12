"""Forecast v3, step 8: final models (2000-2019 fits) and the frozen tests. Functions are called from cells.

Per zone: B = strong ETAS (the study's full fit, parents from 1973); S = B + smaller quakes as triggers with
(s, kappa) refitted on 2000-2019; G_delay = learned correction trained on 2000-2019 with S as offset; final =
blend(S x G, basic ETAS, map) if the blend was kept in development, else S x G.
Scores against B per 13-week block of the test period; M6+ primary.
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")) if "__file__" in globals() else _os.getcwd())
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

for p in [REPO_ROOT + "/forecast_v3", REPO_ROOT + "/forecast_v2", REPO_ROOT + "/etasfast", REPO_ROOT + "/slowslip",
          REPO_ROOT + "/aicat"]:
    if p not in sys.path:
        sys.path.insert(0, p)
import ceiling as cg  # noqa: E402
import engine as eng  # noqa: E402
import final as fn  # noqa: E402
import learned as lr  # noqa: E402
import steps345 as s5  # noqa: E402

D0 = pd.Timestamp("1990-01-01")
td = lambda s: (pd.Timestamp(s) - D0) / pd.Timedelta(days=1)
PERIODS = {"1992-1999": (td("1992-01-01"), td("2000-01-01")), "2020-2026": (td("2020-01-03"), td("2026-12-04"))}
FIT_ALL = (td("2000-01-01"), td("2020-01-01"))


def block_bounds(T1, T2, weeks_per_block=13):
    n_weeks = int(round((T2 - T1) / 7.0))
    edges = T1 + 7.0 * np.arange(0, n_weeks + 1, weeks_per_block)
    if edges[-1] < T2 - 1e-9:
        edges = np.r_[edges, T2]
    else:
        edges[-1] = T2
    return edges


def fit_S(ZMF):
    """(s, kappa) on 2000-2019, instant likelihood of all M >= mc quakes."""
    T1, T2 = FIT_ALL
    P = []
    for z, zm in ZMF.items():
        k = (zm.t >= T1) & (zm.t < T2)
        qt, qla, qlo = zm.t[k], zm.la[k], zm.lo[k]
        P.append(dict(mu=zm.mu(qla, qlo), tm=zm.trig(qt, qla, qlo, 0.0), ts=zm.trig(qt, qla, qlo, 0.0, which="sub"),
                      bgL=zm.bg_day * (T2 - T1), cm=zm.comp_window(T1, T2, 0.0), cs=zm.comp_window(T1, T2, 0.0, which="sub")))
    return s5.fit_sub(P)


def stacked(zm, s, kappa, delay):
    def f(qt, qla, qlo):
        mu = zm.mu(qla, qlo)
        return mu, mu + kappa * (zm.trig(qt, qla, qlo, delay) + s * zm.trig(qt, qla, qlo, delay, which="sub"))
    return f


def zone_cats(A, z):
    a = A[z]
    mk = lambda c: dict(t=c.t.to_numpy(), la=c.latitude.to_numpy(), lo=c.longitude.to_numpy(), m=c.magnitude.to_numpy(),
                        dep=c.depth.to_numpy(dtype=float), id=c.id.to_numpy())
    return mk(a[a.magnitude >= 4.45]), mk(a[a.magnitude >= 3.95])


def build_rows(g, ZMF, A, S, T1, T2, delay, r, seed, slab, ga):
    parts = []
    for zi, (z, zm) in enumerate(ZMF.items()):
        c45, c40 = zone_cats(A, z)
        parts.append(lr.rows_for_zone(g, zi, zm, stacked(zm, S["s"], S["kappa"], delay), c45, c40, T1, T2, delay, r,
                                      np.random.default_rng(seed + zi), slab, ga))
    return pd.concat(parts, ignore_index=True)


def score_period(g, ZMF, ZD_basic, maps, S, D, f, alpha, blend, T1, T2, delay, Mt=6.0):
    """Per 13-week block: score of the final model against B, of S against B, and B against the map; and
    the number of targets. D: the period's rows (targets and controls) with f the correction's log-factor."""
    edges = block_bounds(T1, T2)
    nb = edges.size - 1
    out = {k: np.zeros(nb) for k in ("final", "S", "SG", "B_over_map")}
    n = np.zeros(nb)
    ws, wb, wm = blend
    for zi, (z, zm) in enumerate(ZMF.items()):
        Pt = np.exp(-zm.beta * (Mt - zm.mc))
        k = (zm.t >= T1) & (zm.t < T2) & (zm.m >= Mt - 0.05)
        qt, qla, qlo = zm.t[k], zm.la[k], zm.lo[k]
        bi = np.clip(np.searchsorted(edges, qt, side="right") - 1, 0, nb - 1)
        n += np.bincount(bi, minlength=nb)
        mu = zm.mu(qla, qlo)
        tm = zm.trig(qt, qla, qlo, delay); ts = zm.trig(qt, qla, qlo, delay, which="sub")
        lamB = mu + tm
        lamS = mu + S["kappa"] * (tm + S["s"] * ts)
        Dz = D[(D.zone == zi)]
        tz = Dz[Dz.is_target & (Dz.mag >= Mt - 0.05)]
        assert len(tz) == k.sum(), (z, len(tz), k.sum())
        ftz = f[tz.index.to_numpy()]
        lamSG = lamS * np.exp(ftz + alpha)
        # expected counts per block (M >= mc), exact for B and S, controls for S x G
        cbm = np.diff(zm.comp_bounds(edges, delay)); cbs = np.diff(zm.comp_bounds(edges, delay, which="sub"))
        bg = zm.bg_day * np.diff(edges)
        EB = bg + cbm
        ES = bg + S["kappa"] * (cbm + S["s"] * cbs)
        cz = Dz[~Dz.is_target]
        ci = np.clip(np.searchsorted(edges, cz.t.to_numpy(), side="right") - 1, 0, nb - 1)
        ESG = np.bincount(ci, weights=(cz.Lam_over_n * cz.ratio * np.exp(f[cz.index.to_numpy()] + alpha)).to_numpy(), minlength=nb)
        smap, cref = maps[z]
        u = g["bg_density"](smap, qla, qlo)
        lam_m = cref * u
        E_m = cref * np.diff(edges)
        if ws < 1.0:
            rate_b, Cb = ZD_basic[z]
            lam_b = rate_b(qt) * u
            E_b = Cb(edges)
            lamF = ws * lamSG + wb * lam_b + wm * lam_m
            EF = ws * ESG + wb * E_b + wm * E_m
        else:
            lamF, EF = lamSG, ESG
        out["final"] += np.bincount(bi, weights=np.log(lamF / lamB), minlength=nb) - Pt * (EF - EB)
        out["SG"] += np.bincount(bi, weights=np.log(lamSG / lamB), minlength=nb) - Pt * (ESG - EB)
        out["S"] += np.bincount(bi, weights=np.log(lamS / lamB), minlength=nb) - Pt * (ES - EB)
        out["B_over_map"] += np.bincount(bi, weights=np.log(lamB / lam_m), minlength=nb) - Pt * (EB - E_m)
    return out, n


def block_ci(d, n, B=2000, seed=1):
    idx = np.random.default_rng(seed).integers(0, d.size, (B, d.size))
    gb = np.exp(d[idx].sum(1) / n[idx].sum(1))
    return float(np.exp(d.sum() / n.sum())), [float(x) for x in np.percentile(gb, [2.5, 97.5])]
