"""Forecast v4, corr: the learned correction G = exp(f + alpha) on top of any ETAS-family base.

Controls are drawn from the base's own intensity: its background plus every parent set, each with its own
productivity multiplier (for S: main parents x kappa, quakes below completeness x kappa * s). Every control of
a zone then stands for the same expected count L = Lam / n of the base (Lam: the base's expected M >= mc count
in the zone and window), so the score of base x G against the base for targets of M >= Mt,

    sum over targets of (f + alpha)  -  sum over controls of Pt * L * (e^{f + alpha} - 1),   Pt = e^{-beta (Mt - mc)},

needs no ratio weights, and no control's term can exceed Pt * L * e^{max f + alpha}.
Training (the logistic route of Baddeley et al. 2010): M5+ targets against controls weighted Pt5 * L / K; the
weighted log-odds are f + ln K.

Base protocol (one object per zone; ETASBase below adapts forecast_v3's ZoneModel to it):
  z, mc, beta, poly (shapely Polygon in zone-local degrees), L0 (zone longitude offset, degrees)
  mu(qla, qlo)                background density, M >= mc per day per km^2
  rate(qt, qla, qlo, delay)   total density from parents reported by then (t_j < qt - delay)
  comp_bounds(edges, delay)   cumulative expected M >= mc count at each edge (np.diff gives each block's count)
  parents()                   list of parent sets, dict(name, t, la, lo, m, D, prod, mult, c, omega, tau, rho,
                              kernel=dict(k0, a, d, gamma, m_ref)): a parent's expected in-zone aftershocks
                              between lo and hi days after it are mult * prod * TI(c, omega, tau, lo, hi), and
                              they fall at distance r with density (r^2 + D)^(-1-rho). mult and omega may be
                              scalars or per-parent arrays; t sorted.
  background()                Gaussian mixture of mu: dict(la, lo, w (per day), bw_sq (km^2), fin (in-zone share
                              of each component; computed here if absent))
  parts(qt, qla, qlo, delay)  optional: (mu, rate) in one pass
  detect(t)                   optional: zone-wide probability that a quake at time t is recorded, when the base's
                              rate and expected counts are of recorded quakes only (time-varying completeness);
                              the sampler then thins its controls

Adapters: ETASBase (forecast_v3 variants.ZoneModel, any (s, kappa); B is kappa = 1, s = 0), ZoneMBase
(forecast_v4/be belib.ZoneM, per-parent multipliers and Omori exponents, extra factor per parent set);
as_base(obj) picks one. Pipeline: train_correction -> correction_rows -> score_correction (block terms, target
counts, Monte Carlo variance) -> block_ci; Corrected(G, base, ...) is base x G as a model (rate at any points,
expected counts per block from controls). exact_terms scores one base against another exactly.

Development (2000-2009 fits and rows, 2010-2019 scores at 1 hour, M6+, 888 quakes; dev_build.py, dev_fit.py,
dev_checks.py; results in .cache/forecast_v4/corr/dev_results.csv and dev_summary.csv): kept the tiny trees on
the baseline features (forecast_v3 step 6's set); S x G over B 1.193 (1.083 to 1.318), G over S 1.098 (0.995
to 1.233), Monte Carlo SE 0.0023 nats per quake, no control above 2.4% of its block's expected count. No tried
change (short windows, sequence productivity, catalogue-relative counts, other sizes, M5.5+ training, twice the
controls) raised the gain beyond control-seed noise; the lean feature set costs 2.4% per quake.
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import ctypes
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import shapely

for _p in (REPO_ROOT + "/forecast_v3", REPO_ROOT + "/forecast_v2", REPO_ROOT + "/etasfast"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import ceiling as cg  # noqa: E402  catalog_features, tidy, Slab, GlobalActivity
import engine as eng  # noqa: E402  TI (etasfast time integral), hav_km

HERE = os.path.dirname(os.path.abspath(__file__))
_SO = f"{HERE}/libcorrfeat.so"
if not os.path.exists(_SO) or os.path.getmtime(_SO) < os.path.getmtime(f"{HERE}/corrfeat.c"):
    subprocess.run(["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-o", _SO, f"{HERE}/corrfeat.c", "-lm"],
                   check=True)
_lib = ctypes.CDLL(_SO)
_dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_lib.win_counts.argtypes = [ctypes.c_int, _dp, _dp, _dp, ctypes.c_double, ctypes.c_int, _dp, _dp, _dp,
                            ctypes.c_int, _dp, ctypes.c_int, _dp, _dp]
C_ = lambda x: np.ascontiguousarray(x, dtype=np.float64)
TI = eng.TI
KM_DEG = 111.195
D0 = pd.Timestamp("1990-01-01")
td = lambda s: (pd.Timestamp(s) - D0) / pd.Timedelta(days=1)

# development windows (days since 1990-01-01), as in forecast_v3/steps345.py
FIT1, FIT2 = 3652.0, 7305.0
EV1, EV2 = 7305.0, 10959.0
TINY = dict(learning_rate=0.05, max_iter=100, max_leaf_nodes=7, min_samples_leaf=300, l2_regularization=1.0)
META = ["t", "la", "lo", "is_target", "mag", "beta", "mc", "Pt5", "Pt6", "L", "src", "lam_base", "mu_base", "zone_name"]
NEW_GROUPS = {"fine": "fine_", "seq": "seq", "rel": "rel_"}


# ---------------------------------------------------------------------------------------------------------
# adapter: forecast_v3 ZoneModel -> base protocol
# ---------------------------------------------------------------------------------------------------------
class ETASBase:
    """S or B from a forecast_v3 variants.ZoneModel: rate = mu + kappa * (trig_main + s * trig_sub).
    B: kappa = 1, s = 0 (main parents only). S: the development or final (s, kappa)."""

    def __init__(self, zm, kappa=1.0, s=0.0, g=None, name=None):
        self.zm, self.kappa, self.s = zm, float(kappa), float(s)
        self.z, self.mc, self.beta, self.poly, self.L0 = zm.z, zm.mc, zm.beta, zm.poly, zm.L0
        self.g = g if g is not None else zm.g
        self.name = name or ("B" if (self.s == 0 and self.kappa == 1.0) else "S")
        self._fin_bg = None

    def _sub(self):
        return self.s > 0 and self.zm.sub is not None

    def mu(self, qla, qlo):
        return self.zm.mu(np.asarray(qla, float), np.asarray(qlo, float))

    def trig(self, qt, qla, qlo, delay):
        tr = self.zm.trig(qt, qla, qlo, delay)
        if self._sub():
            tr = tr + self.s * self.zm.trig(qt, qla, qlo, delay, which="sub")
        return self.kappa * tr

    def parts(self, qt, qla, qlo, delay):
        mu = self.mu(qla, qlo)
        return mu, mu + self.trig(qt, qla, qlo, delay)

    def rate(self, qt, qla, qlo, delay):
        return self.parts(qt, qla, qlo, delay)[1]

    def comp_bounds(self, edges, delay):
        edges = np.asarray(edges, float)
        cm = self.zm.comp_bounds(edges, delay)
        if self._sub():
            cm = cm + self.s * self.zm.comp_bounds(edges, delay, which="sub")
        return self.zm.bg_day * (edges - edges[0]) + self.kappa * cm

    def parents(self):
        k0, a, c, om, tau, d, gm, rh = self.zm.par
        ker = dict(k0=k0, a=a, d=d, gamma=gm, m_ref=self.zm.mc_min)
        zm = self.zm
        out = [dict(name="main", t=zm.t, la=zm.la, lo=zm.lo, m=zm.m, D=zm.D, prod=zm.prod, mult=self.kappa,
                    c=c, omega=om, tau=tau, rho=rh, kernel=ker)]
        if self._sub():
            sb = zm.sub
            out.append(dict(name="sub", t=sb["t"], la=sb["la"], lo=sb["lo"], m=sb["m"], D=d * np.exp(gm * sb["mp"]),
                            prod=sb["prod"], mult=self.kappa * self.s, c=c, omega=om, tau=tau, rho=rh, kernel=ker))
        return out

    def background(self):
        bm = self.zm.bm
        if self._fin_bg is None:      # the same in-zone shares as ZoneModel.bg_day
            self._fin_bg = self.g["fin_gauss"](bm["la"], bm["lo"], np.sqrt(bm["bw_sq"]), self.poly)
        return dict(la=bm["la"], lo=bm["lo"], w=bm["w"], bw_sq=bm["bw_sq"], fin=self._fin_bg)


class ZoneMBase:
    """Adapter for forecast_v4/be's belib.ZoneM (parent sets `ps` with per-parent multipliers w and Omori
    exponents om, background bm, comp_bounds without background). wmult: extra factor per set name."""

    def __init__(self, zm, wmult=None, name="BE"):
        self.zm, self.wmult = zm, dict(wmult or {})
        self.z, self.mc, self.beta, self.poly, self.L0 = zm.z, zm.mc, zm.beta, zm.poly, zm.L0
        self.g, self.name = zm.g, name
        self._fin_bg = None

    def mu(self, qla, qlo):
        return self.zm.mu(np.asarray(qla, float), np.asarray(qlo, float))

    def parts(self, qt, qla, qlo, delay):
        mu = self.mu(qla, qlo)
        return mu, mu + self.zm.trig(qt, qla, qlo, delay, wmult=self.wmult or None)

    def rate(self, qt, qla, qlo, delay):
        return self.parts(qt, qla, qlo, delay)[1]

    def comp_bounds(self, edges, delay):
        edges = np.asarray(edges, float)
        return self.zm.bg_day * (edges - edges[0]) + self.zm.comp_bounds(edges, delay, wmult=self.wmult or None)

    def parents(self):
        k0, a, c, om, tau, d, gm, rh = self.zm.par
        ker = dict(k0=k0, a=a, d=d, gamma=gm, m_ref=self.zm.mc_min)
        out = []
        for name, p in self.zm.ps.items():
            f = self.wmult.get(name, 1.0)
            if f == 0.0 or len(p) == 0:
                continue
            out.append(dict(name=name, t=p.t, la=p.la, lo=p.lo, m=p.m, D=p.D, prod=p.prod, mult=f * np.asarray(p.w, float),
                            c=c, omega=np.asarray(p.om, float), tau=tau, rho=rh, kernel=ker))
        return out

    def background(self):
        bm = self.zm.bm
        if self._fin_bg is None:
            self._fin_bg = self.g["fin_gauss"](bm["la"], bm["lo"], np.sqrt(bm["bw_sq"]), self.poly)
        return dict(la=bm["la"], lo=bm["lo"], w=bm["w"], bw_sq=bm["bw_sq"], fin=self._fin_bg)


PROTOCOL = ("mu", "rate", "comp_bounds", "parents", "background")


def as_base(obj, **kw):
    """Any supported zone model as a base: objects that already speak the protocol pass through; a
    forecast_v3 ZoneModel becomes ETASBase(obj, **kw) (kappa, s); a forecast_v4/be ZoneM becomes ZoneMBase."""
    if all(hasattr(obj, k) for k in PROTOCOL) and hasattr(obj, "poly"):
        return obj
    if hasattr(obj, "ps") and hasattr(obj, "par"):
        return ZoneMBase(obj, **kw)
    if hasattr(obj, "as_zd") and hasattr(obj, "par"):
        return ETASBase(obj, **kw)
    raise TypeError(f"no base adapter for {type(obj).__name__}: it needs {PROTOCOL}")


def dev_bases(g, A, fits, s, kappa, zones=None):
    """(S, B) per zone from the 2000-2009 strong-ETAS refits (fits_2000_2009.pkl), as forecast_v3 step 6 built
    them: main parents = the study's zone catalogue (M >= mc), smaller quakes = ComCat M4.0 to mc from 1990 that
    the study's catalogue lacks."""
    import variants as vr
    out = {}
    for z in (zones or g["ZN"]):
        f = fits[z]
        mc = f["mc"]
        ids = set(g["zone_events"](z).id)
        a = A[z]
        a = a[(a.magnitude < mc - 0.05) & (a.magnitude >= 3.95) & (a.t >= 0) & (~a.id.isin(ids))].sort_values("t", kind="stable")
        sub = dict(t=a.t.to_numpy(), la=a.latitude.to_numpy(), lo=a.longitude.to_numpy(), m=a.magnitude.to_numpy())
        zm = vr.ZoneModel(g, z, f["theta"], f["bg_la"], f["bg_lo"], f["pbg"] / f["T"], f["bw_sq"], mc, g["BETA"][z], sub=sub)
        out[z] = (ETASBase(zm, kappa, s, g, "S"), ETASBase(zm, 1.0, 0.0, g, "B"))
    return out


def zone_cats(A, z):
    """The zone's ComCat quakes from 1973 as feature catalogues: M4.5+ and M4.0+ (time-sorted dicts)."""
    a = A[z].sort_values("t", kind="stable")
    mk = lambda c: dict(t=c.t.to_numpy(), la=c.latitude.to_numpy(), lo=c.longitude.to_numpy(), m=c.magnitude.to_numpy(),
                        dep=c.depth.to_numpy(dtype=float), id=c.id.to_numpy())
    return mk(a[a.magnitude >= 4.45]), mk(a[a.magnitude >= 3.95])


# ---------------------------------------------------------------------------------------------------------
# sampler
# ---------------------------------------------------------------------------------------------------------
def _inside(poly, la, lo):
    ok = np.isfinite(la) & np.isfinite(lo) & (np.abs(la) < 89.9)
    out = np.zeros(la.size, bool)
    if ok.any():
        out[ok] = shapely.contains_xy(poly, la[ok], lo[ok])
    return out


def _groups(v, idx):
    """(value, positions in idx) for a scalar or per-parent array v."""
    if np.ndim(v) == 0:
        return [(float(v), np.arange(idx.size))]
    vv = np.round(np.asarray(v, float)[idx], 10)
    return [(float(o), np.nonzero(vv == o)[0]) for o in np.unique(vv)]


def _at(v, idx):
    return v if np.ndim(v) == 0 else np.asarray(v, float)[idx]


def window_expected(P, T1, T2, delay):
    """Each parent's expected in-zone count inside [T1, T2), counting only after the delay."""
    t = np.asarray(P["t"], float)
    E = np.zeros(t.size)
    lo = np.maximum(T1 - t, delay)
    hi = T2 - t
    idx = np.nonzero(hi > lo)[0]
    if idx.size:
        val = np.zeros(idx.size)
        for o, k in _groups(P["omega"], idx):
            val[k] = TI(P["c"], o, P["tau"], lo[idx][k], hi[idx][k])
        E[idx] = _at(P["mult"], idx) * np.asarray(P["prod"], float)[idx] * val
    return E


def background_fin(bg, poly, K=64, seed=1):
    rng = np.random.default_rng(seed)
    n = len(bg["la"])
    sd = np.sqrt(bg["bw_sq"])
    pla = bg["la"][:, None] + rng.normal(0, sd, (n, K)) / KM_DEG
    plo = bg["lo"][:, None] + rng.normal(0, sd, (n, K)) / (KM_DEG * np.cos(np.radians(bg["la"][:, None])))
    return _inside(poly, pla.ravel(), plo.ravel()).reshape(n, K).mean(1)


def expected_parts(base, T1, T2, delay):
    """The base's expected M >= mc count in [T1, T2): background total, in-zone component weights, and each
    parent set's per-parent counts."""
    bg = base.background()
    fin = bg.get("fin")
    if fin is None:
        fin = background_fin(bg, base.poly)
    wb = np.asarray(bg["w"], float) * np.asarray(fin, float)
    sets = base.parents()
    Es = [window_expected(P, T1, T2, delay) for P in sets]
    return dict(bg=bg, wb=wb, Lbg=float(wb.sum()) * (T2 - T1), sets=sets, Es=Es,
                Ltr=float(sum(E.sum() for E in Es)))


def sample_controls(base, T1, T2, delay, r, rng, K=256, max_tries=500):
    """Control points from the base's intensity over [T1, T2) (parents count after the delay), about r per unit
    expected count. Background: a component by its in-zone weight, a Gaussian offset redrawn for the same
    component until it falls in the zone, a uniform time. Triggered: a parent by its expected count in the
    window, a time from its tapered Omori law restricted to the window (inverse CDF on a grid in log(dt + c)),
    a place from its distance law redrawn for the same parent until it falls in the zone.
    Returns dict(t, la, lo, src, Lam, n_req, L, Lbg, Ltr): src = -1 for background, else the parent set's index;
    L = Lam / (controls returned), the expected count each control stands for."""
    ep = expected_parts(base, T1, T2, delay)
    poly = base.poly
    Lbg, Ltr = ep["Lbg"], ep["Ltr"]
    Lam = Lbg + Ltr
    n = int(round(r * Lam))
    nb = int(rng.binomial(n, Lbg / Lam)) if Lam > 0 else 0
    nt = n - nb
    T, LA, LO, SRC = [], [], [], []
    if nb > 0:
        bg, wb = ep["bg"], ep["wb"]
        bla, blo = np.asarray(bg["la"], float), np.asarray(bg["lo"], float)
        sd = np.sqrt(bg["bw_sq"])
        j = rng.choice(wb.size, size=nb, p=wb / wb.sum())
        la = np.full(nb, np.nan)
        lo = np.full(nb, np.nan)
        todo = np.arange(nb)
        tries = 0
        while todo.size and tries < max_tries:
            jj = j[todo]
            cla = bla[jj] + rng.normal(0, sd, todo.size) / KM_DEG
            clo = blo[jj] + rng.normal(0, sd, todo.size) / (KM_DEG * np.cos(np.radians(bla[jj])))
            keep = _inside(poly, cla, clo)
            la[todo[keep]] = cla[keep]
            lo[todo[keep]] = clo[keep]
            todo = todo[~keep]
            tries += 1
        ok = np.isfinite(la)
        T.append(rng.uniform(T1, T2, nb)[ok]); LA.append(la[ok]); LO.append(lo[ok]); SRC.append(np.full(int(ok.sum()), -1))
    if nt > 0 and Ltr > 0:
        Etr = np.concatenate(ep["Es"])
        counts = rng.multinomial(nt, Etr / Etr.sum())
        offs = np.cumsum([0] + [E.size for E in ep["Es"]])
        xs = np.linspace(0.0, 1.0, K)
        for si, P in enumerate(ep["sets"]):
            cnt = counts[offs[si]:offs[si + 1]]
            par = np.nonzero(cnt)[0]
            if par.size == 0:
                continue
            rep = np.repeat(np.arange(par.size), cnt[par])
            tp = np.asarray(P["t"], float)[par]
            lo_ = np.maximum(T1 - tp, delay)
            hi_ = T2 - tp
            c, tau = float(P["c"]), float(P["tau"])
            s = np.empty(rep.size)
            for o, k in _groups(P["omega"], par):
                x0 = np.log(lo_[k] + c)
                x1 = np.log(hi_[k] + c)
                xg = x0[:, None] + xs[None, :] * (x1 - x0)[:, None]
                tgr = np.exp(xg) - c
                tgr[:, 0] = lo_[k]
                tgr[:, -1] = hi_[k]
                cum = TI(c, o, tau, np.repeat(lo_[k], K), tgr.ravel()).reshape(k.size, K)
                cum[:, 0] = 0.0
                cum = np.maximum.accumulate(cum / cum[:, -1:], axis=1)
                inv = -np.ones(par.size, int)
                inv[k] = np.arange(k.size)
                dsel = np.nonzero(inv[rep] >= 0)[0]
                row = inv[rep[dsel]]
                u = rng.random(dsel.size)
                flat = (cum + 2.0 * np.arange(k.size)[:, None]).ravel()
                col = np.clip(np.searchsorted(flat, u + 2.0 * row, side="right") - 1 - row * K, 0, K - 2)
                c0, c1 = cum[row, col], cum[row, col + 1]
                fr = np.clip((u - c0) / np.maximum(c1 - c0, 1e-300), 0.0, 1.0)
                x = xg[row, col] + fr * (xg[row, col + 1] - xg[row, col])
                s[dsel] = np.clip(np.exp(x) - c, lo_[k][row], hi_[k][row])
            ts = tp[rep] + s
            D2 = np.asarray(P["D"], float)[par][rep]
            rho = _at(P["rho"], par)
            rho = rho[rep] if np.ndim(rho) else rho
            la0 = np.asarray(P["la"], float)[par][rep]
            lo0 = np.asarray(P["lo"], float)[par][rep]
            la = np.full(rep.size, np.nan)
            lo = np.full(rep.size, np.nan)
            todo = np.arange(rep.size)
            tries = 0
            with np.errstate(over="ignore", invalid="ignore"):
                while todo.size and tries < max_tries:
                    u = rng.random(todo.size)
                    th = rng.random(todo.size) * 2 * np.pi
                    rh = rho[todo] if np.ndim(rho) else rho
                    rr = np.sqrt(D2[todo] * ((1.0 - u) ** (-1.0 / rh) - 1.0))
                    cla = la0[todo] + rr * np.cos(th) / KM_DEG
                    clo = lo0[todo] + rr * np.sin(th) / (KM_DEG * np.cos(np.radians(la0[todo])))
                    keep = _inside(poly, cla, clo)
                    la[todo[keep]] = cla[keep]
                    lo[todo[keep]] = clo[keep]
                    todo = todo[~keep]
                    tries += 1
            ok = np.isfinite(la)
            T.append(ts[ok]); LA.append(la[ok]); LO.append(lo[ok]); SRC.append(np.full(int(ok.sum()), si))
    cat = lambda v: np.concatenate(v) if v else np.zeros(0)
    t_, la_, lo_, src = cat(T), cat(LA), cat(LO), cat(SRC).astype(int)
    L = Lam / max(t_.size, 1)
    det = getattr(base, "detect", None)
    if det is not None and t_.size:
        # optional time-varying detection (e.g. completeness raised after big quakes): the base's observed
        # intensity is detect(t) times the full one, so controls are thinned; each kept one still stands for L
        k = rng.random(t_.size) < np.clip(np.asarray(det(t_), float), 0.0, 1.0)
        t_, la_, lo_, src = t_[k], la_[k], lo_[k], src[k]
    o = np.argsort(t_, kind="stable")
    return dict(t=t_[o], la=la_[o], lo=lo_[o], src=src[o], Lam=Lam, n_req=n, L=L, Lbg=Lbg, Ltr=Ltr)


# ---------------------------------------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------------------------------------
FINE_R = (25.0, 75.0, 200.0)
FINE_T = (0.125, 0.25, 0.5)          # 3, 6 and 12 hours back from the moment forecast


def fine_counts(qt, qla, qlo, delay, cat, prefix, R=FINE_R, T=FINE_T):
    out = np.empty((len(qt), len(R) * len(T)))
    _lib.win_counts(len(qt), C_(qt), C_(np.radians(qla)), C_(np.radians(qlo)), float(delay), len(cat["t"]), C_(cat["t"]),
                    C_(np.radians(cat["la"])), C_(np.radians(cat["lo"])), len(R), C_(R), len(T), C_(T), out)
    names = [f"{prefix}log1p_n_r{int(r_)}_h{int(round(t_ * 24))}" for r_ in R for t_ in T]
    return pd.DataFrame(np.log1p(out), columns=names)


SEQ_SPECS = {"seqA": dict(mbig=5.95, rsearch=300.0, raft=100.0, lookback=3650.0),
             "seqB": dict(mbig=5.45, rsearch=100.0, raft=50.0, lookback=730.0)}


def seq_features(base, qt, qla, qlo, delay, cat, tag, mbig, rsearch, raft, lookback, chunk=4000):
    """Sequence productivity: for the latest quake of M >= mbig within rsearch km reported by the query time
    (within lookback days), its magnitude, log10 elapsed days and distance, and ln((n_obs + 0.5) / (E + 0.5)):
    n_obs = quakes of M >= mc within raft km of it, after it and reported by the query time; E = the base's
    expected direct aftershocks of it in that disk and time (its main parent set's kernel and multiplier)."""
    nq = len(qt)
    o = {f"{tag}_m": np.full(nq, np.nan), f"{tag}_log10_dt": np.full(nq, np.log10(lookback)),
         f"{tag}_log10_dist": np.full(nq, np.nan), f"{tag}_lratio": np.full(nq, np.nan), f"{tag}_log10_E": np.full(nq, np.nan),
         f"{tag}_log10_nobs": np.full(nq, np.nan)}
    P = base.parents()[0]
    ker = P.get("kernel")
    big = np.nonzero(cat["m"] >= mbig - 0.05)[0]
    if ker is None or big.size == 0 or nq == 0:
        return o
    tb, lab, lob, mb = cat["t"][big], cat["la"][big], cat["lo"][big], cat["m"][big]
    sc = cat["m"] >= base.mc - 0.05
    ct, cla, clo = cat["t"][sc], cat["la"][sc], cat["lo"][sc]
    aft = []
    for i in range(big.size):
        a0 = np.searchsorted(ct, tb[i], side="right")
        a1 = np.searchsorted(ct, tb[i] + lookback, side="right")
        d = eng.hav_km(lab[i], lob[i], cla[a0:a1], clo[a0:a1])
        aft.append(ct[a0:a1][d <= raft])
    jbest = np.full(nq, -1)
    dbest = np.full(nq, np.nan)
    for s0 in range(0, nq, chunk):
        q = slice(s0, min(nq, s0 + chunk))
        dm = eng.hav_km(qla[q, None], qlo[q, None], lab[None, :], lob[None, :])
        el = qt[q, None] - tb[None, :]
        ok = (el > delay) & (el <= lookback) & (dm <= rsearch)
        sco = np.where(ok, tb[None, :], -np.inf)
        j = np.argmax(sco, axis=1)
        has = ok[np.arange(j.size), j]
        jbest[q] = np.where(has, j, -1)
        dbest[q] = np.where(has, dm[np.arange(j.size), j], np.nan)
    hq = np.nonzero(jbest >= 0)[0]
    if hq.size == 0:
        return o
    j = jbest[hq]
    nobs = np.zeros(hq.size)
    for u in np.unique(j):
        k = j == u
        nobs[k] = np.searchsorted(aft[u], qt[hq][k] - delay, side="left")
    mp = mb[j] - ker["m_ref"]
    Dj = ker["d"] * np.exp(ker["gamma"] * mp)
    rho = float(np.mean(P["rho"]))
    om = float(np.mean(P["omega"]))
    mult = float(np.mean(P["mult"]))
    space = np.pi * Dj ** (-rho) / rho * (1.0 - (1.0 + raft ** 2 / Dj) ** (-rho))
    elap = qt[hq] - delay - tb[j]
    E = mult * ker["k0"] * np.exp(ker["a"] * mp) * space * TI(P["c"], om, P["tau"], np.zeros(hq.size), elap)
    o[f"{tag}_m"][hq] = mb[j]
    o[f"{tag}_log10_dt"][hq] = np.log10(qt[hq] - tb[j])
    o[f"{tag}_log10_dist"][hq] = np.log10(np.maximum(dbest[hq], 0.1))
    o[f"{tag}_lratio"][hq] = np.log((nobs + 0.5) / (E + 0.5))
    o[f"{tag}_log10_E"][hq] = np.log10(E + 1e-6)
    o[f"{tag}_log10_nobs"][hq] = np.log10(nobs + 1.0)
    return o


REL_R = (25, 75, 200)
REL_T = (365, 3650)


def rel_features(F, qt, delay, cat45, cat40):
    """Local 1- and 10-year counts relative to the whole zone's count in the same window,
    ln((n_local + 0.5) / (n_zone + 0.5)): a catalogue-wide change of detection cancels."""
    out = {}
    for pre, cat in (("", cat45), ("m40_", cat40)):
        t = cat["t"]
        for T in REL_T:
            N = np.searchsorted(t, qt - delay, side="left") - np.searchsorted(t, qt - T, side="left")
            N = np.maximum(N, 0)
            for R in REL_R:
                n = np.expm1(F[f"{pre}log1p_n_r{R}_t{T}"].to_numpy())
                out[f"rel_{pre}n_r{R}_t{T}"] = np.log((n + 0.5) / (N + 0.5))
    return out


def add_rel(D, cats, zones, delay):
    """Append the rel_ features to rows built without them (zones: names in zone-index order)."""
    cols = {}
    parts = []
    for zi, z in enumerate(zones):
        k = np.nonzero(D.zone.to_numpy() == zi)[0]
        if k.size == 0:
            continue
        r = rel_features(D.iloc[k], D.t.to_numpy()[k], delay, *cats[z])
        parts.append((k, r))
    names = list(parts[0][1].keys())
    for nm in names:
        v = np.full(len(D), np.nan)
        for k, r in parts:
            v[k] = r[nm]
        cols[nm] = v
    return pd.concat([D.drop(columns=[c for c in names if c in D.columns]), pd.DataFrame(cols, index=D.index)], axis=1)


def features_at(base, zi, qt, qla, qlo, delay, cat45, cat40, slab, ga, groups=("fine", "seq", "rel")):
    """Every feature of the correction at query points of one zone. Only quakes reported by the query time
    (t_j < qt - delay) enter."""
    qt, qla, qlo = (np.asarray(x, float) for x in (qt, qla, qlo))
    F = cg.tidy(cg.catalog_features(qt, qla, qlo, delay, cat45))
    F40 = cg.tidy(cg.catalog_features(qt, qla, qlo, delay, cat40))
    X = {}
    for c_ in F40.columns:
        if c_.startswith(("log1p_n_", "log10_days_last", "log10_dist_")):
            X["m40_" + c_] = F40[c_].to_numpy()
    mu, lam = base.parts(qt, qla, qlo, delay) if hasattr(base, "parts") else (base.mu(qla, qlo), base.rate(qt, qla, qlo, delay))
    X["log10_lam_base"] = np.log10(lam)
    X["bshare_base"] = mu / lam
    X["log10_mu_base"] = np.log10(np.maximum(mu, 1e-14))
    lon_real = ((qlo + base.L0 + 180) % 360) - 180
    X["slab_depth"], X["slab_dip"], X["dist_trench"] = slab(qla, lon_real)
    X.update(ga(qt, delay))
    X["zone"] = np.full(qt.size, zi)
    if "fine" in groups:
        for pre, cat in (("fine_", cat45), ("fine_m40_", cat40)):
            Fc = fine_counts(qt, qla, qlo, delay, cat, pre)
            X.update({c_: Fc[c_].to_numpy() for c_ in Fc.columns})
    if "seq" in groups:
        for tag, spec in SEQ_SPECS.items():
            X.update(seq_features(base, qt, qla, qlo, delay, cat45, tag, **spec))
    if "rel" in groups:
        X.update(rel_features(F.assign(**{k: v for k, v in X.items() if k.startswith("m40_")}), qt, delay, cat45, cat40))
    F = pd.concat([F, pd.DataFrame(X, index=F.index)], axis=1)
    return F, mu, lam


def rows_for_zone(base, zi, tg, T1, T2, delay, r, rng, cat45, cat40, slab, ga, groups=("fine", "seq", "rel"), mmin=5.0):
    """Targets (M >= mmin quakes of tg in [T1, T2)) and controls drawn from the base, with every feature.
    tg: the zone's target catalogue, dict(t, la, lo, m)."""
    C = sample_controls(base, T1, T2, delay, r, rng)
    sel = (tg["t"] >= T1) & (tg["t"] < T2) & (tg["m"] >= mmin - 0.05)
    qt = np.r_[tg["t"][sel], C["t"]]
    qla = np.r_[tg["la"][sel], C["la"]]
    qlo = np.r_[tg["lo"][sel], C["lo"]]
    F, mu, lam = features_at(base, zi, qt, qla, qlo, delay, cat45, cat40, slab, ga, groups)
    nt, nc = int(sel.sum()), C["t"].size
    M = dict(t=qt, la=qla, lo=qlo, is_target=np.r_[np.ones(nt, bool), np.zeros(nc, bool)],
             mag=np.r_[tg["m"][sel], np.full(nc, np.nan)], beta=np.full(qt.size, base.beta), mc=np.full(qt.size, base.mc),
             Pt5=np.full(qt.size, np.exp(-base.beta * (5.0 - base.mc))), Pt6=np.full(qt.size, np.exp(-base.beta * (6.0 - base.mc))),
             L=np.full(qt.size, C["L"]), src=np.r_[np.full(nt, -9), C["src"]], lam_base=lam, mu_base=mu,
             zone_name=np.full(qt.size, base.z, dtype=object))
    F = pd.concat([F, pd.DataFrame(M, index=F.index)], axis=1)
    return F, C


def build_rows(bases, tgs, T1, T2, delay, r, seed, cats, slab, ga, groups=("fine", "seq", "rel"), zones=None, log=None):
    """Rows of every zone (zone index zi in the order of `zones`, seed + zi for its controls)."""
    zones = zones or list(bases)
    parts, ctl = [], {}
    for zi, z in enumerate(zones):
        F, C = rows_for_zone(bases[z], zi, tgs[z], T1, T2, delay, r, np.random.default_rng(seed + zi), *cats[z], slab, ga, groups)
        parts.append(F)
        ctl[z] = dict(Lam=C["Lam"], n_req=C["n_req"], n=C["t"].size, Lbg=C["Lbg"], Ltr=C["Ltr"])
        if log:
            log(zi, z, len(F))
    return pd.concat(parts, ignore_index=True), ctl


# ---------------------------------------------------------------------------------------------------------
# fit and score
# ---------------------------------------------------------------------------------------------------------
# the coordinator's lean set: no 1- and 10-year counts, mean magnitude above 4.45, mean depth, moment sums or
# worldwide activity (the catalog features that move most as the catalogue gets older and poorer);
# lean_strict also drops the 1- to 10-year largest magnitudes and the times since the last M6+ and M7+.
def _drop_lean(c):
    return ((c.endswith(("_t365", "_t3650")) and "log1p_n_" in c) or c in ("mean_exc_r150", "mean_dep_r75")
            or c.startswith(("log10_mom_", "log1p_global_")))


def _drop_lean_strict(c):
    return _drop_lean(c) or c in ("mmax_r75_t365", "mmax_r75_t3650", "mmax_r200_t365", "mmax_r200_t3650", "mmax_r500_t730",
                                  "log10_days_m6_r75", "log10_days_m6_r200", "log10_days_m7_r500")


def _drop_counts(c):
    return c.endswith(("_t365", "_t3650")) and "log1p_n_" in c


def _drop_rest(c):
    return c in ("mean_exc_r150", "mean_dep_r75") or c.startswith(("log10_mom_", "log1p_global_"))


DROPS = {"lean": _drop_lean, "lean_strict": _drop_lean_strict, "lean_counts": _drop_counts, "lean_rest": _drop_rest}


def feature_cols(D, groups=(), drop=None):
    """Model features: the baseline set (forecast_v3 step 6's, with the base's rate in place of S's), plus the
    named new groups ('fine', 'seq'), minus a named drop set ('lean', 'lean_strict')."""
    new = tuple(NEW_GROUPS.values())
    cols = [c for c in D.columns if c not in META and not c.startswith(new)]
    for gname in groups:
        pre = NEW_GROUPS[gname]
        cols += [c for c in D.columns if c.startswith(pre) and c not in cols]
    if drop:
        cols = [c for c in cols if not DROPS[drop](c)]
    return cols


def Pt_of(D, Mt):
    return np.exp(-D["beta"].to_numpy() * (Mt - D["mc"].to_numpy()))


def fit(D, params, cols, mt_train=5.0, seed=0):
    """Boosted trees telling targets of M >= mt_train from controls weighted Pt(mt_train) * L / K."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    keep = (~D.is_target) | (D.mag >= mt_train - 0.05)
    D = D[keep]
    cols = [c for c in cols if c == "zone" or D[c].nunique(dropna=True) >= 2]
    y = D.is_target.to_numpy().astype(int)
    cw = Pt_of(D, mt_train) * D.L.to_numpy()
    K = cw[y == 0].mean()
    w = np.where(y == 1, 1.0, cw / K)
    m = HistGradientBoostingClassifier(loss="log_loss", early_stopping=False, categorical_features=[cols.index("zone")],
                                       random_state=seed, **params)
    m.fit(D[cols], y, sample_weight=w)
    m.cols_, m.K_ = cols, float(K)
    return m


def f_of(m, D):
    p = np.clip(m.predict_proba(D[m.cols_])[:, 1], 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p)) - np.log(m.K_)


def alpha_for(f, D, Mt=6.0):
    """Constant making the expected M >= Mt count of base x G equal the M >= Mt count on these rows."""
    t6 = (D.is_target & (D.mag >= Mt - 0.05)).to_numpy()
    c = (~D.is_target).to_numpy()
    w = Pt_of(D, Mt) * D.L.to_numpy()
    return float(np.log(t6.sum() / np.sum(w[c] * np.exp(f[c]))))


def block_bounds(T1, T2, weeks_per_block=13):
    n_weeks = int(round((T2 - T1) / 7.0))
    edges = T1 + 7.0 * np.arange(0, n_weeks + 1, weeks_per_block)
    if edges[-1] < T2 - 1e-9:
        edges = np.r_[edges, T2]
    else:
        edges[-1] = T2
    return edges


def block_ci(d, n, B=2000, seed=1):
    idx = np.random.default_rng(seed).integers(0, d.size, (B, d.size))
    gb = np.exp(d[idx].sum(1) / n[idx].sum(1))
    return float(np.exp(d.sum() / n.sum())), [float(x) for x in np.percentile(gb, [2.5, 97.5])]


def _blocks(t, edges):
    return np.clip(np.searchsorted(edges, t, side="right") - 1, 0, edges.size - 2)


def correction_terms(f, alpha, D, edges, Mt=6.0):
    """Per block, base x G against the base: sum over M >= Mt targets of (f + alpha) minus the controls'
    Pt * L * (e^{f + alpha} - 1); the target count; and the Monte Carlo variance of the control sum."""
    nb = edges.size - 1
    bi = _blocks(D.t.to_numpy(), edges)
    t6 = (D.is_target & (D.mag >= Mt - 0.05)).to_numpy()
    c = (~D.is_target).to_numpy()
    w = Pt_of(D, Mt) * D.L.to_numpy()
    ex = w[c] * (np.exp(f[c] + alpha) - 1.0)
    d = np.bincount(bi[t6], weights=f[t6] + alpha, minlength=nb) - np.bincount(bi[c], weights=ex, minlength=nb)
    n = np.bincount(bi[t6], minlength=nb).astype(float)
    v = np.bincount(bi[c], weights=ex ** 2, minlength=nb)
    return d, n, v


def expected_corrected(f, alpha, D, edges, Mt=6.0):
    """Per block, the expected M >= Mt count of base x G (controls) and its Monte Carlo variance."""
    nb = edges.size - 1
    c = (~D.is_target).to_numpy()
    bi = _blocks(D.t.to_numpy()[c], edges)
    e = (Pt_of(D, Mt) * D.L.to_numpy())[c] * np.exp(f[c] + alpha)
    return np.bincount(bi, weights=e, minlength=nb), np.bincount(bi, weights=e ** 2, minlength=nb)


def exact_terms(X, Y, tg, edges, delay, Mt=6.0):
    """Per block, base X against base Y (same zone): sum over M >= Mt targets of ln(rate_X / rate_Y) minus
    Pt * (E_X - E_Y), exact; and the target count."""
    nb = edges.size - 1
    k = (tg["t"] >= edges[0]) & (tg["t"] < edges[-1]) & (tg["m"] >= Mt - 0.05)
    qt, qla, qlo = tg["t"][k], tg["la"][k], tg["lo"][k]
    bi = _blocks(qt, edges)
    Pt = np.exp(-X.beta * (Mt - X.mc))
    lx, ly = X.rate(qt, qla, qlo, delay), Y.rate(qt, qla, qlo, delay)
    EX, EY = np.diff(X.comp_bounds(edges, delay)), np.diff(Y.comp_bounds(edges, delay))
    d = np.bincount(bi, weights=np.log(lx / ly), minlength=nb) - Pt * (EX - EY)
    return d, np.bincount(bi, minlength=nb).astype(float)


def summarize(name, d, n, v=None):
    gq, ci = block_ci(d, n)
    row = dict(name=name, gain=gq, lo=ci[0], hi=ci[1], n=int(n.sum()), score=float(d.sum()))
    if v is not None:
        row["mc_se_per_quake"] = float(np.sqrt(v.sum()) / n.sum())
    return row


# ---------------------------------------------------------------------------------------------------------
# the pipeline on any base
# ---------------------------------------------------------------------------------------------------------
def train_correction(bases, tgs, cats, slab, ga, T1, T2, delay, r=4.8, seed=7000, params=None, groups=(), drop=None,
                     mt_train=5.0, zones=None, log=None):
    """Train G on [T1, T2) on top of the given bases (zone -> base object), controls from each base's own
    intensity. tgs: zone -> target catalogue dict(t, la, lo, m); cats: zone -> (M4.5+, M4.0+) catalogues
    (zone_cats); slab: ceiling.Slab; ga: ceiling.GlobalActivity. Returns (G, rows) with
    G = dict(model, alpha, zones, groups, drop, delay, params, mt_train)."""
    zones = list(zones or bases)
    params = params or TINY
    D, _ = build_rows(bases, tgs, T1, T2, delay, r, seed, cats, slab, ga, groups=tuple(groups), zones=zones, log=log)
    m = fit(D, params, feature_cols(D, groups, drop), mt_train=mt_train)
    alpha = alpha_for(f_of(m, D), D)
    return dict(model=m, alpha=alpha, zones=zones, groups=tuple(groups), drop=drop, delay=delay, params=params,
                mt_train=mt_train), D


def correction_rows(G, bases, tgs, cats, slab, ga, T1, T2, r=4.8, seed=0, log=None):
    """Targets and controls of [T1, T2) on top of the bases, and G's log-factor f at each row."""
    D, ctl = build_rows(bases, tgs, T1, T2, G["delay"], r, seed, cats, slab, ga, groups=G["groups"], zones=G["zones"], log=log)
    return D, f_of(G["model"], D), ctl


def score_correction(G, D, f, edges, Mt=6.0):
    """base x G against the base per block: score terms, target counts, Monte Carlo variance."""
    return correction_terms(f, G["alpha"], D, edges, Mt)


class Corrected:
    """base x G for one zone: the rate at any points (features computed there) and expected counts per block
    from controls drawn from the base, so it can be scored like any other model."""

    def __init__(self, G, base, cats, slab, ga):
        self.G, self.base = G, base
        self.zi = G["zones"].index(base.z)
        self.cats, self.slab, self.ga = cats, slab, ga
        self.z, self.mc, self.beta, self.poly, self.L0 = base.z, base.mc, base.beta, base.poly, base.L0

    def factor(self, qt, qla, qlo, delay):
        if abs(delay - self.G["delay"]) > 1e-12:
            raise ValueError("G was trained for another delay")
        qt, qla, qlo = (np.atleast_1d(np.asarray(x, float)) for x in (qt, qla, qlo))
        F, mu, lam = features_at(self.base, self.zi, qt, qla, qlo, delay, *self.cats, self.slab, self.ga, self.G["groups"])
        return np.exp(f_of(self.G["model"], F) + self.G["alpha"]), lam

    def rate(self, qt, qla, qlo, delay):
        e, lam = self.factor(qt, qla, qlo, delay)
        return lam * e

    def expected(self, edges, delay, r=20.0, seed=0):
        """Expected M >= mc count of base x G in each block between edges, and its Monte Carlo variance."""
        edges = np.asarray(edges, float)
        C = sample_controls(self.base, edges[0], edges[-1], delay, r, np.random.default_rng(seed))
        nb = edges.size - 1
        if C["t"].size == 0:
            return np.zeros(nb), np.zeros(nb)
        e, _ = self.factor(C["t"], C["la"], C["lo"], delay)
        w = C["L"] * e
        bi = _blocks(C["t"], edges)
        return np.bincount(bi, weights=w, minlength=nb), np.bincount(bi, weights=w ** 2, minlength=nb)

    def comp_bounds(self, edges, delay, r=20.0, seed=0):
        return np.r_[0.0, np.cumsum(self.expected(edges, delay, r, seed)[0])]
