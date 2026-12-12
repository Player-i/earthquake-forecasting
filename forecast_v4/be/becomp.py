"""Completeness history for the time-varying-completeness models (mc_current per quake), as the recipe for the
ETH etas package's mc = "var" mode: the larger of a long-term completeness for the zone and decade (switched off by
default, see LT_MODE) and the short-term aftershock incompleteness (STAI) after large quakes.

Long-term part: the zone's completeness mc_z (chosen by the study as complete over 2000-2019) raised before
2000 by how much the zone's maximum-curvature magnitude of the decade exceeds its 2000-2019 value
(forecast_v3 completeness tables, computed from the catalogue's magnitudes alone): 1973-1979, 1980-1989,
1990-1999. Zones without an estimate for a decade take the median shift of the other zones. On 2000 and
later the long-term part is mc_z.
STAI part: the USGS WORLD form of Page et al. (2016), mc(t) = 0.5 M - 0.25 - log10(t) (t in days), from every
earlier quake of M >= 6 within 30 days in the zone.
"""
import os

import numpy as np
import pandas as pd

import betvc as tv

W = os.environ["QUAKE_WORKDIR"]
V3 = f"{W}/.cache/forecast_v3"
WORLD = (0.5, 0.25, 1.0)
DEC = [(1973, -np.inf, -3652.0), (1980, -3652.0, 0.0), (1990, 0.0, 3652.0)]   # decade, start, end (days since 1990)
_SHIFT = None


def shifts():
    """{zone: {decade: shift}} on the 0.1 grid."""
    global _SHIFT
    if _SHIFT is None:
        c = pd.read_csv(f"{V3}/completeness_by_decade.csv")
        ref = pd.read_csv(f"{V3}/completeness_test_periods.csv")
        ref = ref[ref.period == "2000-2019"].set_index("zone").mc_maxc
        piv = c.pivot(index="zone", columns="decade", values="mc_maxc")
        out = {}
        for d, _, _ in DEC:
            dd = (piv[d] - ref.reindex(piv.index)).clip(lower=0.0)
            med = float(np.nanmedian(dd.to_numpy()))
            dd = dd.fillna(med)
            for z, v in dd.items():
                out.setdefault(z, {})[d] = float(np.round(v + 1e-9, 1))
        _SHIFT = out
    return _SHIFT


LT_MODE = "none"          # long-term shifts: "maxc" (max-curvature tables), "ratio" (Gutenberg-Richter ratio), "none".
                          # "none" is used: on development both kinds of 1990s shift lowered ETAS-STAI's gain over B
                          # (1.023 without, 1.000 maxc, 0.996 ratio) and left the global models unchanged.
_RATIO = None


def set_ratio_shifts(g, A):
    global _RATIO
    _RATIO = ratio_shifts(g, A)[0]


def mc_long_term(z, t, mc_z, mode=None):
    mode = LT_MODE if mode is None else mode
    t = np.asarray(t, float)
    out = np.full(t.size, float(mc_z))
    if mode == "none":
        return out
    sh = (shifts() if mode == "maxc" else _RATIO).get(z, {})
    for d, a, b in DEC:
        k = (t >= a) & (t < b)
        out[k] = mc_z + sh.get(d, 0.0)
    return out


def mc_current(z, t, m, mc_z, stai=WORLD, long_term=True, mode=None):
    """Per-quake completeness on the 0.1 grid (t in days since 1990-01-01, any order)."""
    F, G, H = stai if stai is not None else (1.0, None, None)
    mcc = tv.mc_current(t, m, mc_z, G, H, F=F)
    if long_term:
        mcc = np.maximum(mcc, tv.to_grid(mc_long_term(z, t, mc_z, mode)))
    return mcc


def ratio_shifts(g, A, dm=0.7, prior_n=30.0):
    """Alternative long-term shifts from the Gutenberg-Richter ratio N(>= mc) / N(>= mc + dm) of each decade
    against 2000-2019 (complete above mc there): shift = ln(ratio_ref / ratio_dec) / beta, per zone, with the
    decade's pooled ratio as a prior worth prior_n quakes above mc + dm. Returns {zone: {decade: shift}}
    (0.1 grid, >= 0) and the pooled shifts."""
    rows = []
    for z in g["ZN"]:
        a = A[z]
        m = np.round(a.magnitude.to_numpy(), 1)
        t = a.t.to_numpy()
        mc = float(g["ZMC"][z])
        for d, lo, hi in DEC + [("ref", 3652.0, 10957.0)]:
            k = (t >= lo) & (t < hi)
            rows.append(dict(zone=z, dec=d, n1=int((k & (m >= mc - 1e-9)).sum()), n2=int((k & (m >= mc + dm - 1e-9)).sum()),
                             beta=float(g["BETA"][z])))
    R = pd.DataFrame(rows)
    ref = R[R.dec == "ref"].set_index("zone")
    out, pooled = {}, {}
    for d, _, _ in DEC:
        Rd = R[R.dec == d].set_index("zone")
        rr = ref.n1.sum() / ref.n2.sum()
        rd = Rd.n1.sum() / max(Rd.n2.sum(), 1)
        bbar = float(R.beta.mean())
        pooled[d] = max(0.0, float(np.log(rr / rd) / bbar))
        for z in g["ZN"]:
            r_ref = (ref.n1[z] + prior_n * rr) / (ref.n2[z] + prior_n)
            r_d = (Rd.n1[z] + prior_n * rd) / (Rd.n2[z] + prior_n)
            s_ = max(0.0, float(np.log(r_ref / r_d) / ref.beta[z]))
            out.setdefault(z, {})[d] = float(np.round(s_ + 1e-9, 1))
    return out, pooled
