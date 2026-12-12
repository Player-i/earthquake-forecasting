"""Best-ETAS (BE) work, shared pieces: data loading, a generic zone model with per-parent multipliers and
Omori exponents, expected counts, and the development score against B on 2010-2019 (M6+, weekly terms,
13-week block bootstrap, as forecast_v3/steps345).

All rates are densities (per day per km^2) of quakes at or above the zone's completeness mc, like
forecast_v3.variants.ZoneModel's mu + trig.
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import ctypes
import json
import os
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd
from shapely.geometry import Polygon

for _p in [REPO_ROOT + "/forecast_v3", REPO_ROOT + "/forecast_v2", REPO_ROOT + "/etasfast"]:
    if _p not in sys.path:
        sys.path.insert(0, _p)
from etasfast.core import time_integral as TI  # noqa: E402

W = os.environ["QUAKE_WORKDIR"]
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = f"{W}/.cache/forecast_v4/be"
V3 = f"{W}/.cache/forecast_v3"
R_E = 6378.1
DL = 1.0 / 24.0
FIT1, FIT2 = 3652.0, 7305.0           # 2000-01-01, 2010-01-01 (days since 1990-01-01)
EV1, EV2 = 7305.0, 10959.0            # 2010-01-01, 2020-01-03 (the study's week grid)
ALL1, ALL2 = 3652.0, 10957.0          # 2000-01-01, 2020-01-01

_SO = f"{HERE}/libberate.so"
if not os.path.exists(_SO) or os.path.getmtime(_SO) < os.path.getmtime(f"{HERE}/berate.c"):
    subprocess.run(["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-o", _SO, f"{HERE}/berate.c", "-lm"],
                   check=True)
_lib = ctypes.CDLL(_SO)
_dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_ip = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
_lib.rate_var.argtypes = [ctypes.c_int, _dp, _dp, _dp, ctypes.c_int, _dp, _dp, _dp, _dp, _dp, _dp] + [ctypes.c_double] * 9 + [_dp]
C_ = lambda x: np.ascontiguousarray(x, dtype=np.float64)


def load_g():
    g = {}
    exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
    return g


def theta_tuple(th):
    return (10 ** th["log10_k0"], th["a"], 10 ** th["log10_c"], th["omega"], 10 ** th["log10_tau"], 10 ** th["log10_d"],
            th["gamma"], th["rho"])


# ----------------------------------------------------------------------------------------------- model
class PSet:
    """One set of parents: times, places, magnitudes above mc_min, per-parent multiplier w and Omori
    exponent om, and the in-zone productivity at w = 1 (prod)."""

    def __init__(self, name, t, la, lo, m, mc_min, par, poly, g, w=None, om=None, seed=0):
        o = np.argsort(np.asarray(t, float), kind="stable")
        self.name = name
        self.t, self.la, self.lo, self.m = (np.asarray(x, float)[o] for x in (t, la, lo, m))
        k0, a, c, om0, tau, d, gm, rh = par
        self.mp = self.m - mc_min
        self.D = d * np.exp(gm * self.mp)
        self.w = np.ones(self.t.size) if w is None else np.asarray(w, float)[o]
        self.om = np.full(self.t.size, om0) if om is None else np.asarray(om, float)[o]
        self.fin = g["fin_kernel"](self.la, self.lo, self.D, rh, poly, K=128, seed=seed) if self.t.size else np.zeros(0)
        self.prod = k0 * np.exp(a * self.mp) * np.pi * self.D ** (-rh) / rh * self.fin

    def __len__(self):
        return self.t.size


class ZoneM:
    """mu(x) + sum over parent sets of the strong-ETAS kernel with per-parent multiplier and exponent."""

    def __init__(self, g, z, par, bm, mc, beta, psets):
        self.g, self.z = g, z
        self.par = tuple(float(v) for v in par)
        self.mc, self.beta = float(mc), float(beta)
        self.mc_min = self.mc - 0.05
        self.poly = Polygon(g["zones"][z]["coords"])
        self.L0 = g["zones"][z]["L0"]
        self.bm = bm
        self.bg_day = float(np.sum(bm["w"] * g["fin_gauss"](bm["la"], bm["lo"], np.sqrt(bm["bw_sq"]), self.poly)))
        self.ps = {p.name: p for p in psets}

    def mu(self, la, lo):
        return self.g["bg_density"](self.bm, np.asarray(la, float), np.asarray(lo, float))

    def trig(self, qt, qla, qlo, delay, which=None, wmult=None):
        """Triggered density at query points from parents with t_j < qt - delay. which: a set name or None
        (all sets). wmult: {set name: extra factor} applied on top of the sets' own multipliers."""
        k0, a, c, om, tau, d, gm, rh = self.par
        out = np.zeros(len(qt))
        for name, p in self.ps.items():
            if (which is not None and name != which) or len(p) == 0:
                continue
            f = 1.0 if wmult is None else wmult.get(name, 1.0)
            if f == 0.0:
                continue
            o = np.empty(len(qt))
            _lib.rate_var(len(qt), C_(qt), C_(np.radians(qla)), C_(np.radians(qlo)), len(p), C_(p.t), C_(np.radians(p.la)),
                          C_(np.radians(p.lo)), C_(p.mp), C_(p.om), C_(p.w), k0, a, c, tau, d, gm, rh, float(delay), R_E, o)
            out += f * o
        return out

    def rate(self, qt, qla, qlo, delay, wmult=None):
        return self.mu(qla, qlo) + self.trig(qt, qla, qlo, delay, wmult=wmult)

    def comp_bounds(self, bounds, delay, which=None, wmult=None):
        """Cumulative expected triggered M >= mc count (in zone) from parents, counted from each parent's
        delay on, up to each bound (differences give any block between bounds). No background."""
        k0, a, c, om, tau, d, gm, rh = self.par
        bounds = np.asarray(bounds, float)
        out = np.zeros(bounds.size)
        for name, p in self.ps.items():
            if (which is not None and name != which) or len(p) == 0:
                continue
            f = 1.0 if wmult is None else wmult.get(name, 1.0)
            if f == 0.0:
                continue
            coef = p.w * p.prod
            oms = np.round(p.om, 10)
            for o_ in np.unique(oms):
                k = oms == o_
                t, cf = p.t[k], coef[k]
                for b, B in enumerate(bounds):
                    s = t < B - delay
                    if s.any():
                        out[b] += f * float(np.sum(cf[s] * TI(c, o_, tau, np.full(int(s.sum()), float(delay)), B - t[s])))
        return out

    def expected(self, bounds, delay, wmult=None):
        """Expected M >= mc count (background + triggered) in each interval between consecutive bounds."""
        bounds = np.asarray(bounds, float)
        return self.bg_day * np.diff(bounds) + np.diff(self.comp_bounds(bounds, delay, wmult=wmult))


# ----------------------------------------------------------------------------------------------- data
def load_data():
    g = load_g()
    A = pickle.load(open(f"{V3}/zone_m40.pkl", "rb"))
    FITS0 = pickle.load(open(f"{V3}/fits_2000_2009.pkl", "rb"))
    return g, A, FITS0


def dev_parents(g, A, z, mc):
    """Development parents as forecast_v3 steps 3-6: the study's zone catalogue (M >= mc, from 1990) and,
    as smaller quakes, ComCat M4.0 to mc from 1990 that are not in it."""
    ev = g["zone_events"](z)
    main = dict(t=ev.t.to_numpy(), la=ev.latitude.to_numpy(), lo=ev.longitude.to_numpy(), m=ev.magnitude.to_numpy(),
                id=ev.id.to_numpy())
    ids = set(ev.id)
    a = A[z]
    a = a[(a.magnitude < mc - 0.05) & (a.magnitude >= 3.95) & (a.t >= 0) & (~a.id.isin(ids))]
    sub = dict(t=a.t.to_numpy(), la=a.latitude.to_numpy(), lo=a.longitude.to_numpy(), m=a.magnitude.to_numpy(),
               id=a.id.to_numpy())
    return main, sub


def free_bm(la, lo, w, bw_sq):
    return dict(kind="free", la=np.asarray(la, float), lo=np.asarray(lo, float), w=np.asarray(w, float), bw_sq=float(bw_sq))


def model_B_dev(g, A, FITS0, z, with_sub=True):
    """B of development (strong ETAS refitted on 2000-2009) with the smaller quakes as a separate set (w = 1)."""
    f = FITS0[z]
    mc = f["mc"]
    par = theta_tuple(f["theta"])
    main, sub = dev_parents(g, A, z, mc)
    poly = Polygon(g["zones"][z]["coords"])
    ps = [PSet("main", main["t"], main["la"], main["lo"], main["m"], mc - 0.05, par, poly, g, seed=0)]
    if with_sub:
        ps.append(PSet("sub", sub["t"], sub["la"], sub["lo"], sub["m"], mc - 0.05, par, poly, g, seed=1))
    return ZoneM(g, z, par, free_bm(f["bg_la"], f["bg_lo"], f["pbg"] / f["T"], f["bw_sq"]), mc, g["BETA"][z], ps)


# ----------------------------------------------------------------------------------------------- scoring
def weeks(T1=EV1, T2=EV2):
    return T1 + 7.0 * np.arange(int(round((T2 - T1) / 7.0)))


def targets(g, z, T1=EV1, T2=EV2, mt=6.0):
    ev = g["zone_events"](z)
    k = (ev.t >= T1) & (ev.t < T2) & (ev.magnitude >= mt - 0.05)
    return ev.t[k].to_numpy(), ev.latitude[k].to_numpy(), ev.longitude[k].to_numpy(), ev.magnitude[k].to_numpy()


def zone_terms(g, z, lamX, lamY, EX, EY, qt, T1=EV1, T2=EV2, mt=6.0, beta=None, mc=None):
    """Weekly score terms of X against Y for one zone: sum of ln(lamX/lamY) over the week's targets minus
    Pt (EX - EY). EX, EY: expected M >= mc counts per week."""
    wk = weeks(T1, T2)
    beta = g["BETA"][z] if beta is None else beta
    mc = g["ZMC"][z] if mc is None else mc
    Pt = np.exp(-beta * (mt - mc))
    widx = np.floor((qt - T1) / 7.0).astype(int)
    d = np.bincount(widx, weights=np.log(lamX / lamY), minlength=wk.size) - Pt * (EX - EY)
    n = np.bincount(widx, minlength=wk.size).astype(float)
    return d, n


def block_ci(d, n, block=13, B=2000, seed=1):
    """Gain per quake exp(sum d / sum n) and its 95% interval from resampling 13-week blocks (as
    forecast_v2.evaluate.block_ci)."""
    nb = int(np.ceil(d.size / block))
    D = np.array([d[i * block:(i + 1) * block].sum() for i in range(nb)])
    Nn = np.array([n[i * block:(i + 1) * block].sum() for i in range(nb)])
    idx = np.random.default_rng(seed).integers(0, nb, (B, nb))
    gb = np.exp(D[idx].sum(1) / Nn[idx].sum(1))
    return float(np.exp(d.sum() / n.sum())), [float(x) for x in np.percentile(gb, [2.5, 97.5])]


def dev_score(g, models, DEV, delay=DL, ZN=None, return_terms=False):
    """Development score against B (2010-2019, M6+, weekly terms, 13-week blocks) of per-zone models with
    rate(qt, qla, qlo, delay) and expected(edges, delay). DEV: the cached B terms (dev_B_terms.pkl)."""
    ZN = list(models) if ZN is None else ZN
    wk = weeks()
    edges = np.r_[wk, wk[-1] + 7.0]
    D = np.zeros(wk.size)
    N = np.zeros(wk.size)
    per = {}
    for z in ZN:
        r = DEV[z]
        m = models[z]
        lam = m.rate(r["qt"], r["qla"], r["qlo"], delay)
        E = m.expected(edges, delay)
        d, n = zone_terms(g, z, lam, r["mu"] + r["tm"], E, r["bgw"] + r["cm"], r["qt"])
        D += d
        N += n
        per[z] = (float(d.sum()), int(n.sum()))
    gain, ci = block_ci(D, N)
    if return_terms:
        return gain, ci, D, N, per
    return gain, ci
