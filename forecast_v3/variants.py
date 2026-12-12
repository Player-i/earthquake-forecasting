"""Forecast v3, steps 3-5: strong ETAS refitted on 2000-2009 and three structural upgrades, each with
global parameters fitted on 2000-2009 (all M >= mc targets) and judged on 2010-2019 (M6+, 1-hour delay).

  step 3, smaller quakes: ComCat quakes below the zone's completeness add aftershocks with the ETAS kernel
          extrapolated below mc, times a weight s (rate = base + s * sub; expected count likewise);
  step 4, magnitude-dependent Omori: each parent's exponent omega_j = omega + w1 * (m_j - mc_min), with
          the triggering scaled by kappa (fitted with w1) so the expected count can follow;
  step 5, tectonic background: mu'(x) = mu(x) * exp(theta . z(x)) / mean over background draws of
          exp(theta . z), so each zone keeps its background total and only its spatial pattern changes.
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")) if "__file__" in globals() else _os.getcwd())
import ctypes
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from shapely.geometry import Polygon

sys.path.insert(0, REPO_ROOT + "/forecast_v2")
sys.path.insert(0, REPO_ROOT + "/etasfast")
import engine as eng  # noqa: E402
import cells as cl  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
_SO = f"{HERE}/libratevar.so"
if not os.path.exists(_SO) or os.path.getmtime(_SO) < os.path.getmtime(f"{HERE}/ratevar.c"):
    subprocess.run(["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-o", _SO, f"{HERE}/ratevar.c", "-lm"],
                   check=True)
_lib = ctypes.CDLL(_SO)
_dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_lib.rate_var.argtypes = [ctypes.c_int, _dp, _dp, _dp, ctypes.c_int, _dp, _dp, _dp, _dp, _dp, _dp] + [ctypes.c_double] * 9 + [_dp]
C_ = lambda x: np.ascontiguousarray(x, dtype=np.float64)
R_E = 6378.1


def theta_tuple(th):
    return (10 ** th["log10_k0"], th["a"], 10 ** th["log10_c"], th["omega"], 10 ** th["log10_tau"], 10 ** th["log10_d"],
            th["gamma"], th["rho"])


class ZoneModel:
    """One zone's strong ETAS from given parameters and free-background weights, with optional parents
    below completeness (sub-mc) kept apart so their weight can be varied."""

    def __init__(self, g, z, theta, bg_la, bg_lo, bg_w, bw_sq, mc, beta, sub=None, seed=0, parents=None):
        self.z, self.mc, self.beta = z, float(mc), float(beta)
        self.mc_min = self.mc - 0.05
        self.poly = Polygon(g["zones"][z]["coords"])
        self.L0 = g["zones"][z]["L0"]
        self.par = theta_tuple(theta)
        k0, a, c, om, tau, d, gm, rh = self.par
        if parents is None:
            ev = g["zone_events"](z)
            self.t, self.la, self.lo, self.m = ev.t.to_numpy(), ev.latitude.to_numpy(), ev.longitude.to_numpy(), ev.magnitude.to_numpy()
        else:
            o = np.argsort(parents["t"], kind="stable")
            self.t, self.la, self.lo, self.m = (np.asarray(parents[k])[o] for k in ("t", "la", "lo", "m"))
        self.mp = self.m - self.mc_min
        D2 = d * np.exp(gm * self.mp)
        self.D = D2
        self.fin = g["fin_kernel"](self.la, self.lo, D2, rh, self.poly, K=128, seed=seed)
        self.prod = k0 * np.exp(a * self.mp) * np.pi * D2 ** (-rh) / rh * self.fin
        self.bm = dict(kind="free", la=np.asarray(bg_la), lo=np.asarray(bg_lo), w=np.asarray(bg_w), bw_sq=float(bw_sq))
        self.bg_day = float(np.sum(self.bm["w"] * g["fin_gauss"](self.bm["la"], self.bm["lo"], np.sqrt(bw_sq), self.poly)))
        self.g = g
        self.sub = None
        if sub is not None and len(sub["t"]):
            s = dict(t=np.asarray(sub["t"]), la=np.asarray(sub["la"]), lo=np.asarray(sub["lo"]), m=np.asarray(sub["m"]))
            s["mp"] = s["m"] - self.mc_min
            D2s = d * np.exp(gm * s["mp"])
            s["fin"] = g["fin_kernel"](s["la"], s["lo"], D2s, rh, self.poly, K=128, seed=seed + 1)
            s["prod"] = k0 * np.exp(a * s["mp"]) * np.pi * D2s ** (-rh) / rh * s["fin"]
            self.sub = s

    def as_zd(self):
        """The fields ceiling.sample_controls and ceiling.trig_at need."""
        return dict(par=self.par, t=self.t, prod=self.prod, D=self.D, la=self.la, lo=self.lo, mp=self.mp, L0=self.L0,
                    beta=self.beta, mc=self.mc)

    def as_ex(self):
        return dict(poly=self.poly, bm=self.bm)

    # --- rates -------------------------------------------------------------------------------------
    def mu(self, la, lo):
        return self.g["bg_density"](self.bm, la, lo)

    def trig(self, qt, qla, qlo, delay, w1=0.0, which="main"):
        k0, a, c, om, tau, d, gm, rh = self.par
        src = self.sub if which == "sub" else dict(t=self.t, la=self.la, lo=self.lo, mp=self.mp)
        if src is None:
            return np.zeros(len(qt))
        omj = om + w1 * src["mp"]
        out = np.empty(len(qt))
        _lib.rate_var(len(qt), C_(qt), C_(np.radians(qla)), C_(np.radians(qlo)), len(src["t"]), C_(src["t"]),
                      C_(np.radians(src["la"])), C_(np.radians(src["lo"])), C_(src["mp"]), C_(omj), C_(np.ones(len(src["t"]))),
                      k0, a, c, tau, d, gm, rh, float(delay), R_E, out)
        return out

    # --- expected counts ---------------------------------------------------------------------------
    def comp_weeks(self, weeks, delay, w1=0.0, which="main"):
        """Expected triggered M >= mc count in each week [s, s + 7) (aftershocks counted after the delay)."""
        k0, a, c, om, tau, d, gm, rh = self.par
        src = self.sub if which == "sub" else dict(t=self.t, mp=self.mp, prod=self.prod)
        if src is None:
            return np.zeros(len(weeks))
        omj = np.round(om + w1 * src["mp"], 10)
        out = np.zeros(len(weeks))
        for o in np.unique(omj):
            k = omj == o
            out += cl.weekly_integrals(src["t"][k], weeks, src["prod"][k], lambda lo_, hi_, o=o: eng.TI(c, o, tau, lo_, hi_), delay).sum(0)
        return out

    def comp_bounds(self, bounds, delay, w1=0.0, which="main"):
        """Cumulative expected triggered M >= mc count up to each bound (aftershocks counted after the delay),
        so that differences give the count of any block between bounds."""
        k0, a, c, om, tau, d, gm, rh = self.par
        src = self.sub if which == "sub" else dict(t=self.t, mp=self.mp, prod=self.prod)
        out = np.zeros(len(bounds))
        if src is None:
            return out
        omj = np.round(om + w1 * src["mp"], 10)
        for o in np.unique(omj):
            k = omj == o
            t, pr = src["t"][k], src["prod"][k]
            for b, B in enumerate(bounds):
                s = t < B - delay
                if s.any():
                    out[b] += float(np.sum(pr[s] * eng.TI(c, o, tau, np.full(int(s.sum()), float(delay)), B - t[s])))
        return out

    def comp_window(self, T1, T2, delay, w1=0.0, which="main"):
        k0, a, c, om, tau, d, gm, rh = self.par
        src = self.sub if which == "sub" else dict(t=self.t, mp=self.mp, prod=self.prod)
        if src is None:
            return 0.0
        sel = src["t"] < T2 - delay
        lo = np.maximum(T1 - src["t"][sel], delay)
        hi = T2 - src["t"][sel]
        ok = hi > lo
        omj = np.round(om + w1 * src["mp"][sel][ok], 10)
        tot = 0.0
        for o in np.unique(omj):
            k = omj == o
            tot += float(np.sum(src["prod"][sel][ok][k] * eng.TI(c, o, tau, lo[ok][k], hi[ok][k])))
        return tot


def fit_2000_2009(g, ef, z):
    """Strong ETAS refitted on 2000-2009 with etasfast (the study's settings), started from the full fit."""
    pj = json.load(open(f"{g['FITS']}/parameters_{g['safe'](z)}_freebg_full.json"))
    cat = pd.read_csv(pj["fn_catalog"], parse_dates=["time"])
    zone = ef.Zone(cat, g["zones"][z]["coords"], mc=pj["mc"], delta_m=pj["delta_m"], timewindow_end="2010-01-01 00:00:00",
                   bw_sq=pj["bw_sq"])
    th0 = {k: v for k, v in pj["final_parameters"].items() if v is not None}
    res = ef.fit(zone, th0)
    return dict(theta=res["theta"], pbg=np.asarray(res["P_background"]), bg_la=np.degrees(zone.t_lat),
                bg_lo=np.degrees(zone.t_lon), T=zone.T, bw_sq=zone.bw_sq, mc=pj["mc"], beta=zone.beta, n_iter=res.get("iterations"))
