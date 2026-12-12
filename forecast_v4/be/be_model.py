"""Best ETAS (BE) and the two named ETAS-family challengers for forecast_v4, fitted on the catalog alone.

    build_be(g, z, A, window)          BE: the best ETAS-family combination found on development
    build_etas_stai(g, z, A, window)   ETAS-STAI: strong ETAS with time-varying completeness
    build_nandan(g, z, A, window)      Nandan-style global ETAS
    window: "2000_2009" (development fit) or "2000_2019" (final fit); parents="final" (default: every ComCat
    quake from 1973 in A, as forecast_v3.final.full_model) or "dev" (the study's zone catalogue from 1990 plus
    ComCat M4.0 to completeness from 1990, as forecast_v3 development).

Completeness (all three): mc_current per quake = max(zone completeness, short-term aftershock incompleteness
from the USGS WORLD form of Page et al. 2016, mc(t) = 0.5 M - 0.25 - log10 t after every earlier M6+ within 30
days), see becomp.py (a long-term, per-decade part is available there but off: it lowered ETAS-STAI on
development); fitted as the ETH etas package's mc = "var" mode (sources and targets at or above their
mc_current, targets weighted by zeta = exp(beta dmc), observed sources' triggering scaled by
xi = exp(-(a - beta - gamma rho) dmc)). Forecasts use the full rate (M6+ targets are always seen).

ETAS-STAI: per-zone strong ETAS (the study's kernel, free background), fitted with etasfast's copy of the
  package's EM (betvc.fit_var; checked against the package on one zone).
Nandan-style global ETAS: one kernel for all 57 zones (fetas), magnitude-dependent Omori (c and omega linear
  in magnitude), M4.0+ auxiliary sources (sources only), each zone's free background.
BE: the Nandan-style global ETAS with, for each reporting delay, three scale factors (background, quakes at or
  above completeness, auxiliary quakes) fitted by maximum likelihood of the window's quakes at or above
  completeness forecast with that delay (fitted at 0, 10 min, 1 h and 1 day; other delays interpolate the log
  factors in log10(delay + 1 min)).

Model interface (all three):
    mu(qla, qlo, delay=1/24)                background density
    rate(qt, qla, qlo, delay)               full forecast rate density (M >= zone mc, per day per km^2), the same
                                            units as forecast_v3.variants.ZoneModel's mu + trig
    trig(qt, qla, qlo, delay)               triggered part
    comp_bounds(edges, delay)               cumulative expected count of M >= mc quakes in the zone from edges[0]
                                            to each edge, background included (np.diff gives each block)
    comp_trig_bounds(edges, delay)          triggered part only, cumulative from each parent's time (as
                                            ZoneModel.comp_bounds, for code that adds bg_day * dt itself)
    bg_day_at(delay)                        expected background M >= mc count per day in the zone
    parents(delay=1/24)                     parent sets (times, places, magnitudes, per-parent log prefactor A
                                            with every multiplier included, Omori c and omega, distance scale D,
                                            in-zone share fin and expected in-zone count per unit time integral
                                            prod) with tau, rho, the background model and its scale
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import json
import os
import pickle
import sys
import types

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in [REPO_ROOT + "/forecast_v3", REPO_ROOT + "/forecast_v2", REPO_ROOT + "/etasfast", HERE]:
    if _p not in sys.path:
        sys.path.insert(0, _p)
import belib as bl  # noqa: E402
import betvc as tv  # noqa: E402
import becal as bc  # noqa: E402
import becomp as cp  # noqa: E402
import fetas as fe  # noqa: E402
import final as fn  # noqa: E402

CACHE = bl.CACHE
WINDOWS = {"2000_2009": (3652.0, 7305.0, "2010-01-01 00:00:00"), "2000_2019": (3652.0, 10957.0, "2020-01-01 00:00:00")}
AUX0 = 0.0                                   # sources from 1990-01-01 in the fits (the study's auxiliary start)
DELAYS = (0.0, 10.0 / 1440.0, 1.0 / 24.0, 1.0)
M0 = 4.65


# ----------------------------------------------------------------------------------------------- catalogs
def catalogs(g, A, z, parents="final"):
    """main (with mc_current) and auxiliary quakes of the zone."""
    mc = float(g["ZMC"][z])
    if parents == "dev":
        main, sub = bl.dev_parents(g, A, z, mc)
    else:
        main = fn.parents_from(A, z, mc)
        sub = fn.parents_from(A, z, mc, lo_mag=4.0)
    o = np.argsort(np.asarray(main["t"], float), kind="stable")
    M = dict(t=np.asarray(main["t"], float)[o], la=np.asarray(main["la"], float)[o], lo=np.asarray(main["lo"], float)[o],
             m=np.round(np.asarray(main["m"], float)[o], 1))
    M["mcc"] = cp.mc_current(z, M["t"], M["m"], mc)
    X = dict(t=np.asarray(sub["t"], float), la=np.asarray(sub["la"], float), lo=np.asarray(sub["lo"], float),
             m=np.round(np.asarray(sub["m"], float), 1))
    return M, X, mc


def var_beta(M, tw0, tw1):
    from etas.mc_b_est import estimate_beta_tinti
    k = (M["t"] > tw0) & (M["t"] < tw1) & (M["m"] >= M["mcc"] - 1e-9)
    return float(estimate_beta_tinti(M["m"][k] - M["mcc"][k], mc=0, delta_m=0.1))


# ----------------------------------------------------------------------------------------------- fitting
def fit_stai(g, A, window):
    """Per-zone strong ETAS with time-varying completeness (etasfast's copy of the package's var mode)."""
    tw0, tw1, end = WINDOWS[window]
    out = {}
    for z in g["ZN"]:
        pj = json.load(open(f"{g['FITS']}/parameters_{g['safe'](z)}_freebg_full.json"))
        a = A[z]
        cat = pd.DataFrame(dict(id=a.id.to_numpy(), latitude=a.latitude.to_numpy(), longitude=a.longitude.to_numpy(),
                                time=pd.Timestamp("1990-01-01") + pd.to_timedelta(a.t.to_numpy(), unit="D"),
                                magnitude=a.magnitude.to_numpy()))
        mc = float(pj["mc"])
        zz = tv.zone_var(cat, g["zones"][z]["coords"], mc, None, None, end, bw_sq=pj["bw_sq"], delta_m=pj["delta_m"],
                         mcc_fn=lambda t, m, z=z, mc=mc: cp.mc_current(z, t, np.round(m, 1), mc))
        th0 = {k: v for k, v in pj["final_parameters"].items() if v is not None}
        r = tv.fit_var(zz, th0)
        th = r["theta"]
        out[z] = dict(theta=dict(log10_k0=th["log10_k0"], a=th["a"], c0=th["log10_c"], c1=0.0, om0=th["omega"], om1=0.0,
                                 log10_tau=th["log10_tau"], log10_d=th["log10_d"], gamma=th["gamma"], rho=th["rho"]),
                      theta_package=th, pbg=np.asarray(r["P_background"]), zeta=np.asarray(r["zeta"]), beta=r["beta"], T=r["T"],
                      bw_sq=r["bw_sq"], bg_la=np.asarray(r["bg_la"]), bg_lo=np.asarray(r["bg_lo"]), mc=mc, M0=mc - 0.05, lw=0.0,
                      iterations=r["iterations"], n_t=r["n_t"])
    return dict(family="stai", window=window, zones=out)


def global_zones(g, A, window, parents="final"):
    tw0, tw1, _ = WINDOWS[window]
    zones, cats = [], {}
    for z in g["ZN"]:
        M, X, mc = catalogs(g, A, z, parents)
        beta = var_beta(M, tw0, tw1)
        lw = -beta * (mc - 0.05 - M0)
        zones.append(fe.FZone(z, M, X, mc, beta, tw0, tw1, aux0=AUX0, M0=M0, lw_zone=lw))
        cats[z] = (M, X)
    return zones, cats


def fit_nandan(g, A, window, theta0=None):
    """Nandan-style global ETAS: standard kernel first, then the magnitude-dependent Omori kernel from there."""
    import nandan as nd
    zones, cats = global_zones(g, A, window, "final")
    th0 = nd.start_theta(g, g["ZN"]) if theta0 is None else theta0
    std = np.array([n not in ("c1", "om1") for n in fe.NAMES])
    r0 = fe.fit(zones, th0, free=std, groups=[list(range(len(zones)))])
    r = fe.fit(zones, r0["theta"][0], free=np.ones(10, bool), groups=[list(range(len(zones)))])
    th = r["theta"][0]
    out = {fz.z: dict(theta=th, pbg=fz.pbg.copy(), zeta=fz.zeta.copy(), beta=fz.beta, T=fz.T, bw_sq=fz.bw_sq, bg_la=fz.t_la.copy(),
                      bg_lo=fz.t_lo.copy(), mc=fz.mc, M0=fz.M0, lw=float(fz.lw0[0]) if fz.ns else 0.0, n_t=fz.nt) for fz in zones}
    return dict(family="nandan", window=window, zones=out, theta=th, iterations=(r0["iterations"], r["iterations"]))


def calibrate(g, A, fit, delays=DELAYS):
    """BE's scale factors per delay on the fit's own window (quakes at or above completeness)."""
    tw0, tw1, _ = WINDOWS[fit["window"]]
    scales = {}
    mods = {z: _fmodel(g, z, A, fit, "final") for z in g["ZN"]}
    cats = {z: catalogs(g, A, z, "final")[0] for z in g["ZN"]}
    for d in delays:
        T = [bc.terms(mods[z], cats[z], cp.WORLD, fit["zones"][z]["beta"], tw0, tw1, d) for z in g["ZN"]]
        k, dll = bc.fit_scales(T, ["bg", "main", "aux"])
        scales[float(d)] = dict(k, dll=dll)
    return scales


def fit_all(g, A, window):
    """Fit and cache the three families for a window."""
    st = fit_stai(g, A, window)
    pickle.dump(st, open(f"{CACHE}/fit_stai_{window}.pkl", "wb"))
    nd_ = fit_nandan(g, A, window)
    pickle.dump(nd_, open(f"{CACHE}/fit_nandan_{window}.pkl", "wb"))
    be = dict(nd_, family="be", scales=calibrate(g, A, nd_))
    pickle.dump(be, open(f"{CACHE}/fit_be_{window}.pkl", "wb"))
    return st, nd_, be


_FITS = {}


def load_fit(family, window):
    key = (family, window)
    if key not in _FITS:
        _FITS[key] = pickle.load(open(f"{CACHE}/fit_{family}_{window}.pkl", "rb"))
    return _FITS[key]


# ----------------------------------------------------------------------------------------------- models
def _fmodel(g, z, A, fit, parents):
    f = fit["zones"][z]
    M, X, mc = catalogs(g, A, z, parents)
    fz = types.SimpleNamespace(z=z, mc=f["mc"], M0=f["M0"], beta=f["beta"], pbg=f["pbg"], zeta=f["zeta"], T=f["T"], bw_sq=f["bw_sq"],
                               t_la=f["bg_la"], t_lo=f["bg_lo"], log_s=0.0)
    aux = X if fit["family"] in ("nandan", "be") else None
    return fe.model_from_fit(g, fz, f["theta"], M, aux, log_s=0.0, lw_zone=f["lw"], name=fit["family"])


def _interp_scales(scales, delay):
    ds = np.array(sorted(scales))
    x = np.log10(ds + 1.0 / 1440.0)
    x0 = np.log10(float(delay) + 1.0 / 1440.0)
    out = {}
    for p in ("bg", "main", "aux"):
        y = np.log([scales[d][p] for d in ds])
        out[p] = float(np.exp(np.interp(x0, x, y)))
    return out


class BEModel:
    """A fitted model for one zone (see the module docstring for the interface)."""

    def __init__(self, fm, scales=None, name=""):
        self.fm, self.scales, self.name = fm, scales, name
        self.z, self.mc, self.beta, self.tau, self.rho = fm.z, fm.mc, fm.beta, fm.tau, fm.rho
        self.poly, self.L0, self.bm, self.bg_day = fm.poly, fm.L0, fm.bm, fm.bg_day

    def scale_at(self, delay):
        return {} if self.scales is None else _interp_scales(self.scales, delay)

    def _with(self, delay):
        self.fm.scale = self.scale_at(delay)
        return self.fm

    def mu(self, qla, qlo, delay=1.0 / 24.0):
        return self._with(delay).mu(qla, qlo)

    def trig(self, qt, qla, qlo, delay):
        return self._with(delay).trig(qt, qla, qlo, delay)

    def rate(self, qt, qla, qlo, delay):
        return self._with(delay).rate(qt, qla, qlo, delay)

    def bg_day_at(self, delay):
        return self.scale_at(delay).get("bg", 1.0) * self.fm.bg_day

    def comp_trig_bounds(self, edges, delay):
        return self._with(delay).comp_bounds(np.asarray(edges, float), delay)

    def comp_bounds(self, edges, delay):
        e = np.asarray(edges, float)
        c = self.comp_trig_bounds(e, delay)
        return self.bg_day_at(delay) * (e - e[0]) + (c - c[0])

    def expected(self, edges, delay):
        return np.diff(self.comp_bounds(edges, delay))

    def parents(self, delay=1.0 / 24.0):
        p = self.fm.parents()
        sc = self.scale_at(delay)
        for name, s in p["sets"].items():
            f = sc.get(name, 1.0)
            s["A"] = s["A"] + np.log(f)
            s["prod"] = s["prod"] * f
        p["bg_scale"] = sc.get("bg", 1.0)
        p["bg_day"] = self.bg_day_at(delay)
        p["delay"] = float(delay)
        return p


def build_etas_stai(g, z, A, window, parents="final"):
    return BEModel(_fmodel(g, z, A, load_fit("stai", window), parents), None, "ETAS-STAI")


def build_nandan(g, z, A, window, parents="final"):
    return BEModel(_fmodel(g, z, A, load_fit("nandan", window), parents), None, "Nandan-style global ETAS")


def build_be(g, z, A, window, parents="final"):
    fit = load_fit("be", window)
    return BEModel(_fmodel(g, z, A, fit, parents), fit["scales"], "BE")
