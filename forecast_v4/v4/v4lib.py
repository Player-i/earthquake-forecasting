"""Forecast v4, contender v4: shared pieces for development (v4/dev_*.py) and the frozen model (v4_final.py).

Bases in the corr protocol (forecast_v4/corr/corr.py):
  BEBase     a forecast_v4/be BEModel (BE, Nandan-style global ETAS or ETAS-STAI) for one reporting delay.
             BE's Omori c and omega depend on the parent's magnitude; corr's sampler wants scalar c and omega
             per parent set, so each set is split by (c, omega) (magnitudes are rounded to 0.1, so a few dozen
             subsets). The set multipliers are BE's per-delay scale factors (already inside BEModel's prod), the
             background weights carry BE's background factor. beta is the study's per-zone BETA (the harness's),
             so Pt = exp(-BETA (Mt - mc)) everywhere.
  S, B       corr.ETASBase (forecast_v3 variants.ZoneModel), as corr's development.
Harness models (forecast_v4/h2h/h2h.py): BEH (rates and exact expected counts of any BEModel), RowsCorrected
(base x G from corr rows of one period: ln rate at the targets from the rows, expected counts = the base's exact
count + a control-variate Monte Carlo term with its variance), BasicDev and MapDev (development basic ETAS and
smoothed map), and the softmax blend fit of forecast_v3 step 7.
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import ctypes
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

for _p in [REPO_ROOT + "/forecast_v4/corr", REPO_ROOT + "/forecast_v4/be", REPO_ROOT + "/forecast_v4/h2h",
           REPO_ROOT + "/forecast_v3", REPO_ROOT + "/forecast_v2", REPO_ROOT + "/etasfast"]:
    if _p not in sys.path:
        sys.path.insert(0, _p)
import corr as cr  # noqa: E402
import h2h  # noqa: E402

W = os.environ["QUAKE_WORKDIR"]
V3 = f"{W}/.cache/forecast_v3"
OUT = f"{W}/.cache/forecast_v4/v4"
DL = 1.0 / 24.0
FIT1, FIT2 = 3652.0, 7305.0            # 2000-01-01, 2010-01-01 (days since 1990-01-01)
EV1, EV2 = 7305.0, 10959.0             # 2010-01-01, 2020-01-03 (development scoring)
B_CHECK = 9867.0                       # 2017-01-06: blend fitted on [EV1, B_CHECK), checked on [B_CHECK, EV2)
ALL1, ALL2 = 3652.0, 10957.0           # 2000-01-01, 2020-01-01 (final fits)
DELAYS = {"1h": 1.0 / 24.0, "instant": 0.0, "10min": 10.0 / 1440.0, "1d": 1.0}


# ----------------------------------------------------------------------------------------------- common data
def load_common():
    """g (shared library), A (zone_m40: ComCat M4.0+ from 1973 per zone), CATS (corr feature catalogues),
    SLAB, GA (global activity), ZN, BETA and MC arrays in zone order."""
    import ceiling as cg
    g = {}
    exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
    A = pickle.load(open(f"{V3}/zone_m40.pkl", "rb"))
    ZN = list(g["ZN"])
    CATS = {z: cr.zone_cats(A, z) for z in ZN}
    SLAB = cg.Slab(f"{W}/.cache/global/slab2/x/Slab2Distribute_Mar2018/Slab2_TXT")
    GA = cg.GlobalActivity([CATS[z][0] for z in ZN])
    BETA = np.array([g["BETA"][z] for z in ZN])
    MC = np.array([g["ZMC"][z] for z in ZN])
    return dict(g=g, A=A, ZN=ZN, CATS=CATS, SLAB=SLAB, GA=GA, BETA=BETA, MC=MC)


def targets_A(A, z, mc):
    """The zone's ComCat quakes at or above completeness (zone_m40, from 1973), time-sorted, as corr target
    catalogues dict(t, la, lo, m) (raw magnitudes, so M >= Mt - 0.05 selects exactly the harness's targets)."""
    a = A[z]
    a = a[a.magnitude >= mc - 0.05].sort_values("t", kind="stable")
    return dict(t=a.t.to_numpy(float), la=a.latitude.to_numpy(float), lo=a.longitude.to_numpy(float),
                m=a.magnitude.to_numpy(float))


# ----------------------------------------------------------------------------------------------- BE as a base
class BEBase:
    """A forecast_v4/be BEModel as a corr base for one reporting delay (see the module docstring)."""

    def __init__(self, bem, delay, beta, name=None):
        self.bem, self.fm, self.delay = bem, bem.fm, float(delay)
        self.z, self.mc, self.poly, self.L0 = bem.z, float(bem.mc), bem.poly, bem.L0
        self.beta = float(beta)
        self.g = self.fm.g
        self.name = name or bem.name
        self.sc = bem.scale_at(self.delay)
        self._sets, self._bg = None, None

    def _check(self, delay):
        if abs(float(delay) - self.delay) > 1e-12:
            raise ValueError(f"BEBase built for delay {self.delay}, asked for {delay}")

    def mu(self, qla, qlo):
        return self.bem.mu(np.asarray(qla, float), np.asarray(qlo, float), self.delay)

    def parts(self, qt, qla, qlo, delay):
        self._check(delay)
        qt, qla, qlo = (np.atleast_1d(np.asarray(x, float)) for x in (qt, qla, qlo))
        mu = self.mu(qla, qlo)
        return mu, mu + self.bem.trig(qt, qla, qlo, delay)

    def rate(self, qt, qla, qlo, delay):
        return self.parts(qt, qla, qlo, delay)[1]

    def comp_bounds(self, edges, delay):
        self._check(delay)
        return self.bem.comp_bounds(np.asarray(edges, float), delay)

    def parents(self):
        if self._sets is None:
            out = []
            for name, s in self.fm.ps.items():
                f = float(self.sc.get(name, 1.0))
                if len(s) == 0 or f == 0.0:
                    continue
                key = np.round(s.c, 12) + 1j * np.round(s.om, 12)
                for kk in np.unique(key):
                    k = np.nonzero(key == kk)[0]
                    out.append(dict(name=f"{name}:{kk.real:.4g}:{kk.imag:.4g}", t=s.t[k], la=s.la[k], lo=s.lo[k], m=s.m[k],
                                    D=s.D[k], prod=s.prod[k], mult=f, c=float(s.c[k[0]]), omega=float(s.om[k[0]]),
                                    tau=float(self.fm.tau), rho=float(self.fm.rho), kernel=None))
            self._sets = out
        return self._sets

    def background(self):
        if self._bg is None:
            bm = self.fm.bm
            fin = self.g["fin_gauss"](bm["la"], bm["lo"], np.sqrt(bm["bw_sq"]), self.poly)   # as FModel.bg_day
            self._bg = dict(la=np.asarray(bm["la"], float), lo=np.asarray(bm["lo"], float),
                            w=float(self.sc.get("bg", 1.0)) * np.asarray(bm["w"], float), bw_sq=float(bm["bw_sq"]), fin=fin)
        return self._bg


def be_models(g, A, family, window, zones=None, parents="final"):
    """{zone: BEModel} of a forecast_v4/be family ('be', 'nandan', 'stai') fitted on window '2000_2009' or
    '2000_2019'."""
    import be_model as bm
    build = dict(be=bm.build_be, nandan=bm.build_nandan, stai=bm.build_etas_stai)[family]
    return {z: build(g, z, A, window, parents=parents) for z in (zones or g["ZN"])}


def dev_S_B(g, A, zones=None):
    """Development S and B (corr.dev_bases: 2000-2009 strong-ETAS refits, the study's catalogue as parents,
    ComCat M4.0 to mc from 1990 as smaller quakes; (s, kappa) of forecast_v3 step 6)."""
    FITS0 = pickle.load(open(f"{V3}/fits_2000_2009.pkl", "rb"))
    SS = json.load(open(f"{V3}/step6_S_settings.json"))
    bases = cr.dev_bases(g, A, FITS0, SS["s"], SS["kappa"], zones=zones)
    return {z: v[0] for z, v in bases.items()}, {z: v[1] for z, v in bases.items()}, SS


# ----------------------------------------------------------------------------------------------- stacking
STACK_REF = "B"


def log_rates_at(D, models, zones, delay):
    """ln rate density (M >= mc, per day per km^2) of each model at every row of corr rows D.
    models: {name: {zone: object with rate(qt, qla, qlo, delay)}}."""
    out = {nm: np.full(len(D), np.nan) for nm in models}
    zi = D.zone.to_numpy()
    t, la, lo = D.t.to_numpy(float), D.la.to_numpy(float), D.lo.to_numpy(float)
    for k, z in enumerate(zones):
        s = np.nonzero(zi == k)[0]
        if s.size == 0:
            continue
        for nm, M in models.items():
            out[nm][s] = np.log(M[z].rate(t[s], la[s], lo[s], delay))
    return pd.DataFrame(out, index=D.index)


def add_stack(D, LR, names, ref=STACK_REF):
    """Rows with the stacking features stk_<name> = ln(rate_name / rate_ref) for each name."""
    cols = {f"stk_{nm}": (LR[nm] - LR[ref]).to_numpy() for nm in names}
    return pd.concat([D.drop(columns=[c for c in cols if c in D.columns]), pd.DataFrame(cols, index=D.index)], axis=1)


def g_cols(D, stack=False):
    """corr's baseline feature set, with or without the stacking features."""
    return [c for c in cr.feature_cols(D) if stack or not c.startswith("stk_")]


# ----------------------------------------------------------------------------------------------- harness models
class BEH:
    """Harness model of {zone: BEModel}: ln rate at targets and exact expected counts per block."""

    def __init__(self, name, models):
        self.name, self.models = name, models

    def log_rate(self, z, t, la, lo, delay):
        return np.log(self.models[z].rate(np.asarray(t, float), np.asarray(la, float), np.asarray(lo, float), delay))

    def expected(self, z, edges, delay):
        return self.models[z].expected(np.asarray(edges, float), delay)


class BaseH:
    """Harness model of {zone: corr base} (rate, comp_bounds)."""

    def __init__(self, name, bases):
        self.name, self.bases = name, bases

    def log_rate(self, z, t, la, lo, delay):
        return np.log(self.bases[z].rate(np.asarray(t, float), np.asarray(la, float), np.asarray(lo, float), delay))

    def expected(self, z, edges, delay):
        return np.diff(self.bases[z].comp_bounds(np.asarray(edges, float), delay))


class RowsCorrected:
    """base x exp(f + alpha) on one period from corr rows (targets and controls drawn from the base itself).
    D: corr rows (zone index into `zones`, t, la, lo, is_target, mag, L, lam_base); f aligned with D.
    log_rate at a target: ln(lam_base) + f + alpha of the row with the same zone and time (exact base rate);
    expected per block: the base's exact count + sum over the block's controls of L (e^{f + alpha} - 1), with
    Monte Carlo variance the sum of the squared terms."""

    def __init__(self, name, bases, D, f, alpha, zones, delay):
        self.name, self.bases, self.alpha, self.delay = name, bases, float(alpha), float(delay)
        f = np.asarray(f, float)
        zi = D.zone.to_numpy()
        ist = D.is_target.to_numpy(bool)
        t, la, lo = D.t.to_numpy(float), D.la.to_numpy(float), D.lo.to_numpy(float)
        lam, L = D.lam_base.to_numpy(float), D.L.to_numpy(float)
        self.tz, self.cz = {}, {}
        for k, z in enumerate(zones):
            s = np.nonzero((zi == k) & ist)[0]
            s = s[np.argsort(t[s], kind="stable")]
            self.tz[z] = (t[s], la[s], lo[s], np.log(lam[s]) + f[s] + self.alpha)
            c = np.nonzero((zi == k) & ~ist)[0]
            self.cz[z] = (t[c], L[c], np.exp(f[c] + self.alpha))

    def log_rate(self, z, t, la, lo, delay):
        if abs(float(delay) - self.delay) > 1e-12:
            raise ValueError("rows built for another delay")
        tt, tla, tlo, lr = self.tz[z]
        t = np.asarray(t, float)
        j = np.clip(np.searchsorted(tt, t - 1e-7), 0, max(tt.size - 1, 0))
        ok = tt.size > 0 and np.allclose(tt[j], t, rtol=0, atol=1e-6) and np.allclose(tla[j], la, atol=1e-6) \
            and np.allclose(tlo[j], lo, atol=1e-6)
        if not ok:
            raise ValueError(f"{self.name}: targets of {z} missing from the rows")
        return lr[j]

    def expected(self, z, edges, delay):
        edges = np.asarray(edges, float)
        Eb = np.diff(self.bases[z].comp_bounds(edges, delay))
        ct, L, e = self.cz[z]
        k = (ct >= edges[0]) & (ct < edges[-1])
        bi = h2h.blocks_of(ct[k], edges)
        term = L[k] * (e[k] - 1.0)
        nb = edges.size - 1
        return Eb + np.bincount(bi, weights=term, minlength=nb), np.bincount(bi, weights=term ** 2, minlength=nb)


# ----------------------------------------------------------------------------------------------- basic ETAS
_SUMS = None


def _etas_sums(g):
    global _SUMS
    if _SUMS is None:
        lib = g["lib"]
        dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        lib.etas_sums.argtypes = [ctypes.c_int, ctypes.c_int, dp, dp, dp, ctypes.c_double, ctypes.c_double, dp, dp, dp, dp]
        _SUMS = lib.etas_sums
    return _SUMS


class _Region:
    """One zone's temporal ETAS likelihood on [T0, T1) (copied from the study's basic-ETAS fit, notebook cell 107)."""

    def __init__(self, g, t, m, T0, T1):
        o = np.argsort(t, kind="stable")
        t, m = np.asarray(t, float)[o], np.asarray(m, float)[o]
        k = t < T1
        C_ = lambda x: np.ascontiguousarray(x, dtype=np.float64)
        self.g, self.t, self.m, self.T0, self.T1, self.n = g, C_(t[k]), C_(m[k]), T0, T1, int(k.sum())
        self.i0 = int(np.searchsorted(self.t, T0))
        self.A, self.B = T1 - self.t, np.maximum(T0 - self.t, 0.0)

    def nll(self, mu, K, alpha, c, p):
        F_all = self.g["F_all"]
        w = np.ascontiguousarray(np.exp(alpha * self.m))
        ne = self.n - self.i0
        S = [np.empty(ne) for _ in range(4)]
        _etas_sums(self.g)(self.n, self.i0, self.t, self.m, w, c, p, *S)
        lam = mu + K * S[0]
        FA, FcA, FpA = F_all(self.A, c, p)
        FB, FcB, FpB = F_all(self.B, c, p)
        dF = FA - FB
        I = K * np.sum(w * dF) + mu * (self.T1 - self.T0)
        LL = np.sum(np.log(lam)) - I
        gr = np.array([np.sum(1 / lam) - (self.T1 - self.T0), np.sum(S[0] / lam) - np.sum(w * dF),
                       np.sum(K * S[1] / lam) - K * np.sum(self.m * w * dF), np.sum(-p * K * S[2] / lam) - K * np.sum(w * (FcA - FcB)),
                       np.sum(-K * S[3] / lam) - K * np.sum(w * (FpA - FpB))])
        return -LL, -gr, ne


def fit_basic(g, T0, T1, x0_shared=(np.log(0.02), 1.5, np.log(0.01), 1.1)):
    """The study's joint basic (temporal) ETAS fit (shared K, alpha, c, p; one mu per zone) on [T0, T1), on the
    study's zone catalogues (M >= mc), as notebook cell 107 did for 2000-2014 ('val') and 2000-2019 ('full')."""
    from scipy.optimize import minimize
    ZN = list(g["ZN"])
    regs = []
    for z in ZN:
        ev = g["zone_events"](z)
        regs.append(_Region(g, ev.t.to_numpy(), ev.magnitude.to_numpy() - (g["ZMC"][z] - 0.05), T0, T1))
    R = len(regs)
    x0 = np.r_[x0_shared, [np.log(max(rg.n - rg.i0, 1) / (rg.T1 - rg.T0) * 0.5) for rg in regs]]

    def f(th):
        K, a, c, p = np.exp(th[0]), th[1], np.exp(th[2]), th[3]
        tot, gg = 0.0, np.zeros_like(th)
        for r_, rg in enumerate(regs):
            mu = np.exp(th[4 + r_])
            v, gr_, _ = rg.nll(mu, K, a, c, p)
            tot += v
            gg[0] += gr_[1] * K; gg[1] += gr_[2]; gg[2] += gr_[3] * c; gg[3] += gr_[4]; gg[4 + r_] = gr_[0] * mu
        return tot, gg

    res = minimize(f, x0, jac=True, method="L-BFGS-B",
                   bounds=[(-12, 3), (0.05, 4.0), (np.log(1e-5), np.log(5.0)), (0.8, 2.5)] + [(-16, 4)] * R,
                   options=dict(maxiter=3000, maxfun=6000, ftol=1e-12, gtol=1e-6))
    th = res.x
    return dict(K=float(np.exp(th[0])), alpha=float(th[1]), c=float(np.exp(th[2])), p=float(th[3]), mu=np.exp(th[4:]),
                nll=float(res.fun), msg=str(res.message)[:60], T0=float(T0), T1=float(T1))


class BasicDev:
    """Development basic ETAS (temporal; parameters `b` from fit_basic on 2000-2009; parents = the study's zone
    catalogue) spread over the zone by the development map's density (forecast_v3 step 7's construction)."""

    def __init__(self, name, g, b, maps):
        self.name, self.g, self.b, self.maps = name, g, b, maps
        self.ZN = list(g["ZN"])

    def _par(self, z):
        ev = self.g["zone_events"](z)
        w = np.exp(self.b["alpha"] * (ev.magnitude.to_numpy() - (self.g["ZMC"][z] - 0.05)))
        return float(self.b["mu"][self.ZN.index(z)]), self.b["K"], self.b["c"], self.b["p"], w, ev.t.to_numpy(float)

    def log_rate(self, z, t, la, lo, delay):
        mu, K, c, p, w, tj = self._par(z)
        out = np.full(len(t), mu)
        for i, q in enumerate(t):
            s_ = tj < q - delay
            out[i] += K * np.sum(w[s_] * (q - tj[s_] + c) ** (-p))
        smap = self.maps[z][0]
        return np.log(out * self.g["bg_density"](smap, np.asarray(la, float), np.asarray(lo, float)))

    def expected(self, z, edges, delay):
        mu, K, c, p, w, tj = self._par(z)
        F = lambda x: (c ** (1 - p) - (x + c) ** (1 - p)) / (p - 1)
        out = np.zeros(len(edges) - 1)
        for i in range(len(edges) - 1):
            a_, b_ = edges[i], edges[i + 1]
            s_ = tj < b_ - delay
            out[i] = mu * (b_ - a_) + K * np.sum(w[s_] * (F(b_ - tj[s_]) - F(np.maximum(a_ - tj[s_], delay))))
        return out


class MapDev:
    """Development smoothed map (forecast_v2 zones_prepared MAPS[z]['fit']: 30 km smoothing of 2000-2009 M >= mc
    quakes, with their rate)."""

    def __init__(self, name, g, maps):
        self.name, self.g, self.maps = name, g, maps

    def log_rate(self, z, t, la, lo, delay):
        smap, cref = self.maps[z]
        return np.log(cref * self.g["bg_density"](smap, np.asarray(la, float), np.asarray(lo, float)))

    def expected(self, z, edges, delay):
        return self.maps[z][1] * np.diff(np.asarray(edges, float))


# ----------------------------------------------------------------------------------------------- blend
def totals(inp, name, Mt=6.0):
    """Per-target ln rates (M >= Mt) and the model's whole-period expected M >= Mt count."""
    sel = inp.targets.mag.to_numpy() >= Mt - 0.05
    Pt = np.exp(-inp.beta * (Mt - inp.mc))
    m = inp.models[name]
    return m["logr"][sel], float((Pt[:, None] * m["E"]).sum())


def fit_blend(inp, names, Mt=6.0, x0=None):
    """Softmax weights over `names` (first weight's logit fixed at 0) maximising the period's score, by
    Nelder-Mead from logits -3 (forecast_v3 step 7)."""
    from scipy.optimize import minimize
    L = np.array([totals(inp, n, Mt)[0] for n in names])
    C = np.array([totals(inp, n, Mt)[1] for n in names])

    def nll(x):
        e = np.exp(np.r_[0.0, x])
        w = e / e.sum()
        mx = L.max(0)
        return -(np.sum(mx + np.log(np.exp(L - mx[None, :]).T @ w)) - w @ C)

    x0 = np.full(len(names) - 1, -3.0) if x0 is None else np.asarray(x0, float)
    r = minimize(nll, x0, method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-6, maxiter=20000))
    e = np.exp(np.r_[0.0, r.x])
    return e / e.sum(), r


def subset_inputs(inp, drop_zones=(), names=None):
    """A copy of harness inputs without some zones (their targets removed, expected counts set to zero) and
    optionally only some models."""
    keep_z = np.array([z not in set(drop_zones) for z in inp.zones])
    zi = inp.targets.zone.to_numpy().astype(int)
    tsel = keep_z[zi]
    out = h2h.H2HInputs(inp.period + ("_minus_" + "_".join(drop_zones) if drop_zones else ""), inp.T1, inp.T2, inp.delay,
                        inp.zones, inp.beta, inp.mc, inp.edges, inp.targets[tsel].reset_index(drop=True))
    for nm, m in inp.models.items():
        if names is not None and nm not in names:
            continue
        E = m["E"] * keep_z[:, None]
        V = None if m["V"] is None else m["V"] * keep_z[:, None]
        out.add(nm, m["logr"][tsel], E, V)
    return out
