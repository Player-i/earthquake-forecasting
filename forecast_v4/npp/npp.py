"""EarthquakeNPP benchmark (Stockman, Lawson and Werner, TMLR 2026): the v3 forecasting method on the benchmark's
own splits and metric.

Base: the benchmark's fitted ETAS (parameters_0.json, ETH etas package; uniform background mu, ETH kernel with
m_ref = mc as in etas.evaluation). Scoring exactly as etas.evaluation.ETASLikelihoodCalculation: per test event
LL_i = ln lambda(t_i, x_i) - int_{t_{i-1}}^{t_i} int lambda, TLL_i with the space-integrated rate, SLL = LL - TLL,
averaged over the test events; their code integrates the triggering over the whole plane ("plane" convention).
For our models every integral is over the region R ("region" convention, the definition in their docstring);
ETAS is reported both ways.

v3 method: rate = w1 * base x G + w2 * base + w3 * map, G = exp(f + alpha), f from boosted trees telling target
quakes (all M >= mc) from controls drawn from the base's own intensity (each control stands for L expected
quakes), so the expected count of base x G is the bounded Monte Carlo sum L * sum exp(f + alpha).
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import ctypes
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
_SO = f"{HERE}/libnpp.so"
if not os.path.exists(_SO) or os.path.getmtime(_SO) < os.path.getmtime(f"{HERE}/npp.c"):
    subprocess.run(["gcc", "-O3", "-march=native", "-mprefer-vector-width=512", "-ffast-math", "-fopenmp", "-shared",
                    "-fPIC", "-o", _SO, f"{HERE}/npp.c", "-lm"], check=True)
_lib = ctypes.CDLL(_SO)
_dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_i8 = np.ctypeslib.ndpointer(dtype=np.int8, flags="C_CONTIGUOUS")
ci, cd = ctypes.c_int, ctypes.c_double
_lib.etas_events.argtypes = [ci, _dp, _dp, _dp, _dp, _dp, _dp, _dp, _dp, _dp, _dp, ci, ci, cd, cd, cd, cd, cd, cd, cd, ci,
                             _dp, _dp, _dp, _dp, _dp, _dp, _dp]
_lib.rate_at.argtypes = [ci, _dp, _dp, _dp, ci, _dp, _dp, _dp, _dp, _dp, _dp, _dp, _dp, _dp, cd, cd, cd, cd, cd, _dp, _dp]
_lib.cum_at.argtypes = [ci, _dp, ci, _dp, _dp, _dp, cd, cd, cd, ci, _dp, _dp, _dp, _dp]
_lib.pip.argtypes = [ci, _dp, _dp, ci, _dp, _dp, _i8]
_lib.fin_kernel.argtypes = [ci, _dp, _dp, _dp, cd, ci, ci, ctypes.c_uint64, cd, ci, _dp, _dp, _dp]
_lib.feat_size.restype = ci
_lib.feat_size.argtypes = [ci, ci]
_lib.feats.argtypes = [ci, _dp, _dp, _dp, ci, _dp, _dp, _dp, _dp, cd, ci, _dp, ci, _dp, cd, _dp]
_lib.kde_at.argtypes = [ci, _dp, _dp, ci, _dp, _dp, _dp, cd, cd, cd, _dp]
_lib.fin_gauss.argtypes = [ci, _dp, _dp, cd, ci, ci, ctypes.c_uint64, cd, ci, _dp, _dp, _dp]
C_ = lambda x: np.ascontiguousarray(x, dtype=np.float64)

RE = 6.3781e3                      # etas.evaluation's earth radius (km)
KM_DEG = RE * np.pi / 180.0
REPO_REL = ".cache/forecast_v4/npp_bench/repo"
# validation starts (paper Table 1; Datasets/*/README.md); the rest comes from Experiments/ETAS/config/<name>.json
VAL_START = {"ComCat_25": "1998-01-01", "SCEDC_20": "2005-01-01", "SCEDC_25": "2005-01-01", "SCEDC_30": "2005-01-01",
             "WHITE_06": "2014-01-01", "SanJac_10": "2014-01-01", "SaltonSea_10": "2014-01-01"}
DATASETS = ["ComCat_25", "SCEDC_20", "SCEDC_25", "SCEDC_30", "WHITE_06", "SanJac_10", "SaltonSea_10"]


# ---------------------------------------------------------------------------------------------------------
# data, exactly as etas.evaluation filters it
# ---------------------------------------------------------------------------------------------------------
def pip(poly_xy, x, y):
    x, y = C_(x), C_(y)
    out = np.zeros(x.size, np.int8)
    _lib.pip(x.size, x, y, len(poly_xy), C_(poly_xy[:, 0]), C_(poly_xy[:, 1]), out)
    return out.astype(bool)


def load(W, name):
    """Catalog filtered as ETASLikelihoodCalculation.filter_catalog does (time window, region, rounded magnitudes,
    M >= mc), time-sorted, times in days since auxiliary_start; windows; parameters; region."""
    import shapely
    from shapely.geometry import Polygon
    repo = f"{W}/{REPO_REL}"
    cfg = json.load(open(f"{repo}/Experiments/ETAS/config/{name}.json"))
    par = json.load(open(f"{repo}/Experiments/ETAS/output_data_{name}/parameters_0.json"))
    sc = json.load(open(f"{repo}/Experiments/ETAS/output_data_{name}/ll_scores.json"))
    cat = pd.read_csv(os.path.normpath(f"{repo}/Experiments/ETAS/{cfg['fn_catalog']}"))
    cat["time"] = pd.to_datetime(cat["time"])
    aux, tw_end, test_end = (pd.Timestamp(cfg[k]) for k in ("auxiliary_start", "timewindow_end", "testwindow_end"))
    cat = cat[(cat.time >= aux) & (cat.time < test_end)]
    coords = np.load(os.path.normpath(f"{repo}/Experiments/ETAS/{cfg['shape_coords']}"), allow_pickle=False)
    poly = Polygon(coords)
    keep = shapely.intersects_xy(poly, cat.latitude.to_numpy(), cat.longitude.to_numpy())
    cat = cat[keep].sort_values(by="time")
    dm, mc = float(cfg["delta_m"]), float(cfg["mc"])
    cat["magnitude"] = np.floor(cat["magnitude"] / dm * 1 + 0.5) / 1 * dm
    cat = cat[cat["magnitude"] >= mc]
    cat = cat.sort_values(by="time")
    d = lambda ts: (ts - aux) / pd.Timedelta(days=1)
    t = ((cat.time - aux) / pd.Timedelta(days=1)).to_numpy()
    out = dict(name=name, cfg=cfg, par=par, scores=sc, mc=mc, area=float(par["area"]), poly=poly,
               poly_xy=np.asarray(coords, float), t=t, la=cat.latitude.to_numpy(float), lo=cat.longitude.to_numpy(float),
               m=cat.magnitude.to_numpy(float), time=cat.time.to_numpy(), aux=aux,
               T_train=d(pd.Timestamp(cfg["timewindow_start"])), T_val=d(pd.Timestamp(VAL_START[name])),
               T_test=d(tw_end), T_end=d(test_end), beta=float(par["beta"]))
    # test events as in prepare(): time >= timewindow_end and <= testwindow_end
    out["test_idx"] = np.nonzero((cat.time >= tw_end).to_numpy() & (cat.time <= test_end).to_numpy())[0]
    return out


# ---------------------------------------------------------------------------------------------------------
# the base: the benchmark's ETAS
# ---------------------------------------------------------------------------------------------------------
class Base:
    """ETAS base. Default: the benchmark's fitted ETAS (uniform background, kernel reference magnitude mc, as
    etas.evaluation uses). params / m_ref / bg give another fit: bg = dict(la, lo, w, bw_sq) is a free background,
    mu(x) = sum_i w_i N(r_i; bw) per km^2 per day (w_i = background probability / fitting-window days)."""

    def __init__(self, dat, nt=60001, xmax=1e5, fin_kr=64, fin_kth=16, seed=11, params=None, m_ref=None, bg=None,
                 bg_kr=32, bg_kth=16):
        sys.path.insert(0, REPO_ROOT + "/etasfast")
        from etasfast.core import time_integral
        fp = params if params is not None else dat["par"]["final_parameters"]
        self.dat = dat
        self.mu = 10 ** fp["log10_mu"]
        self.k0 = 10 ** fp["log10_k0"]
        self.a, self.omega, self.gamma, self.rho = fp["a"], fp["omega"], fp["gamma"], fp["rho"]
        self.c, self.tau, self.d = 10 ** fp["log10_c"], 10 ** fp["log10_tau"], 10 ** fp["log10_d"]
        self.mc, self.area = dat["mc"], dat["area"]
        self.m_ref = self.mc if m_ref is None else float(m_ref)
        t, la, lo, m = dat["t"], dat["la"], dat["lo"], dat["m"]
        self.t, self.la, self.lo, self.m = C_(t), C_(la), C_(lo), C_(m)
        lar, lor = np.radians(la), np.radians(lo)
        self.geo = tuple(C_(v) for v in (np.sin(0.5 * lar), np.cos(0.5 * lar), np.sin(0.5 * lor), np.cos(0.5 * lor), np.cos(lar)))
        self.A = C_(self.k0 * np.exp(self.a * (m - self.m_ref)))
        self.lnA = C_(np.log(self.A))
        self.D = C_(self.d * np.exp(self.gamma * (m - self.m_ref)))
        self.AS = C_(self.A * np.pi / (self.rho * self.D ** self.rho))
        fin = np.empty(t.size)
        pxy = dat["poly_xy"]
        _lib.fin_kernel(t.size, self.la, self.lo, self.D, self.rho, fin_kr, fin_kth, seed, KM_DEG, len(pxy),
                        C_(pxy[:, 0]), C_(pxy[:, 1]), fin)
        self.fin = fin
        self.ASR = C_(self.AS * fin)
        # time-integral table on v = ln(x + c): values and derivatives in v
        v = np.linspace(np.log(self.c), np.log(xmax + self.c), nt)
        x = self.c * np.expm1(v - np.log(self.c))
        x[0] = 0.0
        self.v0, self.dv, self.nt = float(v[0]), float(v[1] - v[0]), nt
        tI = np.zeros(nt)
        tI[1:] = time_integral(self.c, self.omega, self.tau, np.zeros(nt - 1), x[1:])
        self.tI = C_(tI)
        self.tM = C_(self.dv * (x + self.c) * self.h(x))
        self.poly_xy = pxy
        self.bbox = (pxy[:, 0].min(), pxy[:, 0].max(), pxy[:, 1].min(), pxy[:, 1].max())
        # background
        self.bg = None
        if bg is None:
            self.bg_day_R = self.mu * self.area          # expected background quakes per day in R
            self.bg_day_P = self.mu * self.area
        else:
            o = np.argsort(np.asarray(bg["la"], float), kind="stable")
            b = dict(la=C_(np.asarray(bg["la"], float)[o]), lo=C_(np.asarray(bg["lo"], float)[o]),
                     w=C_(np.asarray(bg["w"], float)[o]), bw_sq=float(bg["bw_sq"]))
            fg = np.empty(b["la"].size)
            _lib.fin_gauss(fg.size, b["la"], b["lo"], float(np.sqrt(b["bw_sq"])), bg_kr, bg_kth, seed + 1, KM_DEG, len(pxy),
                           C_(pxy[:, 0]), C_(pxy[:, 1]), fg)
            b["fin"] = fg
            b["wR"] = b["w"] * fg
            self.bg = b
            self.bg_day_R = float(b["wR"].sum())
            self.bg_day_P = float(b["w"].sum())

    def mu_at(self, qla, qlo):
        """Background density (per km^2 per day) at points (degrees)."""
        qla, qlo = C_(np.atleast_1d(qla)), C_(np.atleast_1d(qlo))
        if self.bg is None:
            return np.full(qla.size, self.mu)
        out = np.empty(qla.size)
        b = self.bg
        _lib.kde_at(qla.size, qla, qlo, b["la"].size, b["la"], b["lo"], b["w"], b["bw_sq"], RE, 6.0, out)
        return out

    def bg_points(self, n, rng, max_tries=100000):
        """n background points in R: uniform (uniform background) or a component by its in-region weight and a
        Gaussian offset redrawn for the same component until it falls in R."""
        if self.bg is None:
            return self.uniform_in_region(n, rng)
        b = self.bg
        j = rng.choice(b["la"].size, size=n, p=b["wR"] / b["wR"].sum())
        sd = np.sqrt(b["bw_sq"])
        la = np.full(n, np.nan)
        lo = np.full(n, np.nan)
        todo = np.arange(n)
        tries = 0
        while todo.size and tries < max_tries:
            if tries and tries % 50 == 0:      # a component that keeps missing R: draw a new component
                j[todo] = rng.choice(b["la"].size, size=todo.size, p=b["wR"] / b["wR"].sum())
            jj = j[todo]
            cla = b["la"][jj] + rng.normal(0, sd, todo.size) / KM_DEG
            clo = b["lo"][jj] + rng.normal(0, sd, todo.size) / (KM_DEG * np.cos(np.radians(b["la"][jj])))
            ok = pip(self.poly_xy, cla, clo)
            la[todo[ok]] = cla[ok]
            lo[todo[ok]] = clo[ok]
            todo = todo[~ok]
            tries += 1
        k = np.isfinite(la)
        return la[k], lo[k]

    def h(self, s):
        return np.exp(-s / self.tau) * (s + self.c) ** (-1 - self.omega)

    def I(self, x):
        """Time integral of h from 0 to x (the C table, vectorized)."""
        x = np.asarray(x, float)
        v = np.log(np.maximum(x, 0.0) + self.c)
        s = np.clip((v - self.v0) / self.dv, 0.0, self.nt - 1.000001)
        k = s.astype(int)
        f = s - k
        f2, f3 = f * f, f * f * f
        v = ((2 * f3 - 3 * f2 + 1) * self.tI[k] + (f3 - 2 * f2 + f) * self.tM[k] + (-2 * f3 + 3 * f2) * self.tI[k + 1]
             + (f3 - f2) * self.tM[k + 1])
        return np.where(x > 0, v, 0.0)

    def I_inv(self, y):
        """x with I(x) = y (linear in ln(x + c) between table nodes)."""
        y = np.asarray(y, float)
        k = np.clip(np.searchsorted(self.tI, y) - 1, 0, self.nt - 2)
        fr = np.clip((y - self.tI[k]) / np.maximum(self.tI[k + 1] - self.tI[k], 1e-300), 0, 1)
        return np.maximum(np.exp(self.v0 + (k + fr) * self.dv) - self.c, 0.0)

    # --- exact terms at the catalog's own events -------------------------------------------------------------
    def event_terms(self, i0, i1):
        n = i1 - i0
        o = [np.empty(n) for _ in range(5)]
        _lib.etas_events(self.t.size, self.t, *self.geo, self.lnA, self.D, self.AS, self.ASR, int(i0), int(i1),
                         self.c, self.omega, self.tau, self.rho, RE, self.v0, self.dv, self.nt, self.tI, self.tM, *o)
        lam, gP, gR, LP, LR = o
        mu = self.mu_at(self.la[i0:i1], self.lo[i0:i1])
        return dict(lam=mu + lam, gP=self.bg_day_P + gP, gR=self.bg_day_R + gR, LP=LP, LR=LR, mu=mu)

    def rate(self, qt, qla, qlo):
        """(rate, ground rate in R) of the base at query points (degrees), from quakes with t_j < qt."""
        qt, qla, qlo = C_(qt), C_(qla), C_(qlo)
        out, og = np.empty(qt.size), np.empty(qt.size)
        _lib.rate_at(qt.size, qt, C_(np.radians(qla)), C_(np.radians(qlo)), self.t.size, self.t, *self.geo,
                     self.lnA, self.D, self.ASR, self.c, self.omega, self.tau, self.rho, RE, out, og)
        return self.mu_at(qla, qlo) + out, self.bg_day_R + og

    def cum(self, Tq):
        """Cumulative triggered compensators (plane, region) at times Tq (quakes with t_j < Tq), no background."""
        Tq = C_(np.atleast_1d(Tq))
        o1, o2 = np.empty(Tq.size), np.empty(Tq.size)
        _lib.cum_at(Tq.size, Tq, self.t.size, self.t, self.AS, self.ASR, self.c, self.v0, self.dv, self.nt, self.tI, self.tM,
                    o1, o2)
        return o1, o2

    def expected_region(self, edges):
        """Expected count in R between consecutive edges (background + triggering, region convention)."""
        edges = np.asarray(edges, float)
        _, cr = self.cum(edges)
        return np.diff(cr) + self.bg_day_R * np.diff(edges)

    # --- sampling ------------------------------------------------------------------------------------------
    def uniform_in_region(self, n, rng):
        if n == 0:
            return np.empty(0), np.empty(0)
        la0, la1, lo0, lo1 = self.bbox
        z0, z1 = np.sin(np.radians(la0)), np.sin(np.radians(la1))
        out_la, out_lo, need = [], [], n
        while need > 0:
            k = int(need * 1.5) + 64
            la = np.degrees(np.arcsin(rng.uniform(z0, z1, k)))
            lo = rng.uniform(lo0, lo1, k)
            ok = pip(self.poly_xy, la, lo)
            out_la.append(la[ok][:need]); out_lo.append(lo[ok][:need])
            need -= int(min(ok.sum(), need))
        return np.concatenate(out_la), np.concatenate(out_lo)

    def kernel_points(self, par, rng, max_tries=1000):
        """One point per entry of par (source indices) from the source's spatial kernel, redrawn until in R."""
        n = par.size
        la = np.full(n, np.nan)
        lo = np.full(n, np.nan)
        todo = np.arange(n)
        tries = 0
        while todo.size and tries < max_tries:
            j = par[todo]
            u = rng.random(todo.size)
            th = rng.random(todo.size) * 2 * np.pi
            r = np.sqrt(self.D[j] * ((1.0 - u) ** (-1.0 / self.rho) - 1.0))
            cla = self.la[j] + r * np.cos(th) / KM_DEG
            clo = self.lo[j] + r * np.sin(th) / (KM_DEG * np.cos(np.radians(self.la[j])))
            ok = np.isfinite(cla) & np.isfinite(clo) & (np.abs(cla) < 89)
            ok[ok] = pip(self.poly_xy, cla[ok], clo[ok])
            la[todo[ok]] = cla[ok]
            lo[todo[ok]] = clo[ok]
            todo = todo[~ok]
            tries += 1
        return la, lo

    def sample_controls(self, T1, T2, r, rng):
        """Controls from the base's intensity in R over [T1, T2), about r per expected quake.
        Returns dict(t, la, lo, L, Lam): each control stands for L = Lam / n expected quakes."""
        Lbg = self.bg_day_R * (T2 - T1)
        sel = np.nonzero(self.t < T2)[0]
        lo_ = np.maximum(T1 - self.t[sel], 0.0)
        hi_ = T2 - self.t[sel]
        Ilo, Ihi = self.I(lo_), self.I(hi_)
        E = self.ASR[sel] * (Ihi - Ilo)
        Ltr = float(E.sum())
        Lam = Lbg + Ltr
        n = int(round(r * Lam))
        nb = int(rng.binomial(n, Lbg / Lam))
        nt_ = n - nb
        bla, blo = self.bg_points(nb, rng)
        bt = rng.uniform(T1, T2, bla.size)
        cnt = rng.multinomial(nt_, E / Ltr) if nt_ else np.zeros(sel.size, dtype=int)
        par = np.repeat(sel, cnt)
        rep = np.repeat(np.arange(sel.size), cnt)
        v = Ilo[rep] + rng.random(rep.size) * (Ihi[rep] - Ilo[rep])
        s = np.clip(self.I_inv(v), lo_[rep], hi_[rep])
        tt = self.t[par] + s
        tla, tlo = self.kernel_points(par, rng)
        ok = np.isfinite(tla)
        t_ = np.r_[bt, tt[ok]]
        la_ = np.r_[bla, tla[ok]]
        lo_c = np.r_[blo, tlo[ok]]
        o = np.argsort(t_, kind="stable")
        return dict(t=t_[o], la=la_[o], lo=lo_c[o], L=Lam / max(t_.size, 1), Lam=Lam, n=t_.size)

    def space_points(self, i, K, rng):
        """K points from the base's spatial density in R at the time of event i (sources j < i)."""
        w = np.r_[self.bg_day_R, self.ASR[:i] * self.h(self.t[i] - self.t[:i])]
        cs = np.cumsum(w)
        comp = np.searchsorted(cs, rng.random(K) * cs[-1], side="right")
        comp = np.minimum(comp, w.size - 1)
        la = np.empty(K)
        lo = np.empty(K)
        b = comp == 0
        if b.any():
            la[b], lo[b] = self.bg_points(int(b.sum()), rng)
        if (~b).any():
            la[~b], lo[~b] = self.kernel_points(comp[~b] - 1, rng)
        return la, lo


# ---------------------------------------------------------------------------------------------------------
# benchmark scores of the base (validation of scoring)
# ---------------------------------------------------------------------------------------------------------
def etas_scores(B, ev, i_first):
    """Per test event (positions i_first.. of the catalog): LL, TLL, SLL exactly as etas.evaluation (plane
    convention, first event's integral = background only from timewindow_end), plus the region convention over
    [T_test, t_i] blocks. ev = event_terms(i_first - 1, N) (one event before the first test event)."""
    dat = B.dat
    idx = dat["test_idx"]
    assert idx[0] == i_first and np.all(np.diff(idx) == 1)
    t = B.t
    off = i_first - 1
    k = idx - off
    LamP = B.mu * B.area * t[idx] + ev["LP"][k]
    intP = np.diff(LamP, prepend=np.nan)
    intP[0] = B.mu * B.area * (t[idx[0]] - dat["T_test"])
    LL = np.log(ev["lam"][k]) - intP
    TLL = np.log(ev["gP"][k]) - intP
    return dict(LL=LL, TLL=TLL, SLL=LL - TLL, intP=intP, lam=ev["lam"][k], gP=ev["gP"][k], gR=ev["gR"][k])


# ---------------------------------------------------------------------------------------------------------
# catalog features
# ---------------------------------------------------------------------------------------------------------
FR = (1.0, 2.0, 5.0, 10.0, 25.0, 75.0)
FT = (1.0 / 24, 0.25, 1.0, 7.0, 30.0, 365.0, 3650.0)


def _tag(T):
    return f"{int(round(T * 24))}h" if T < 1 else f"{int(T)}d"


def features(B, qt, qla, qlo, groups=("cat", "base")):
    """Feature table at query points (only quakes with t_j < qt enter)."""
    qt, qla, qlo = C_(qt), C_(qla), C_(qlo)
    nr, nw = len(FR), len(FT)
    NF = _lib.feat_size(nr, nw)
    raw = np.empty((qt.size, NF))
    _lib.feats(qt.size, qt, qla, qlo, B.t.size, B.t, B.la, B.lo, B.m, B.mc, nr, C_(FR), nw, C_(FT), KM_DEG, raw)
    X = {}
    p = 0
    cnt = raw[:, p:p + nr * nw].reshape(-1, nr, nw); p += nr * nw
    mmax = raw[:, p:p + nr * nw].reshape(-1, nr, nw); p += nr * nw
    last = raw[:, p:p + nr]; p += nr
    near = raw[:, p:p + nw]; p += nw
    mom = raw[:, p:p + nr * nw].reshape(-1, nr, nw); p += nr * nw
    avail = np.maximum(qt - 0.0, 1.0)           # days of catalogue before the query (t counted from auxiliary_start)
    if "cat" in groups:
        for a, R in enumerate(FR):
            for b, T in enumerate(FT):
                if T >= 365:
                    X[f"lrate_r{R:g}_{_tag(T)}"] = np.log((cnt[:, a, b] + 0.5) / np.minimum(T, avail) * 365.0)
                else:
                    X[f"log1p_n_r{R:g}_{_tag(T)}"] = np.log1p(cnt[:, a, b])
        for a, R in enumerate(FR):
            if R not in (5.0, 25.0, 75.0):
                continue
            for b, T in enumerate(FT):
                if T in (1.0, 30.0, 365.0):
                    v = mmax[:, a, b]
                    X[f"mmax_r{R:g}_{_tag(T)}"] = np.where(v > -8, v - B.mc, np.nan)
        for a, R in enumerate(FR):
            X[f"log10_last_r{R:g}"] = np.log10(np.maximum(last[:, a], 1e-4))
        for b, T in enumerate(FT):
            if T in (1.0 / 24, 1.0, 7.0, 30.0):
                X[f"log10_near_{_tag(T)}"] = np.log10(np.maximum(near[:, b], 0.05))
        for a, R in enumerate(FR):
            if R not in (10.0, 25.0, 75.0):
                continue
            for b, T in enumerate(FT):
                if T in (1.0, 30.0, 365.0):
                    X[f"log10_mom_r{R:g}_{_tag(T)}"] = np.log10(mom[:, a, b] + 1e-3)
        for T in (1.0 / 24, 1.0, 7.0, 30.0):
            n_all = np.searchsorted(B.t, qt, side="left") - np.searchsorted(B.t, qt - T, side="left")
            X[f"log1p_nreg_{_tag(T)}"] = np.log1p(n_all)
    if "base" in groups:
        lam, g = B.rate(qt, qla, qlo)
        X["log10_lam_base"] = np.log10(lam)
        X["bshare_base"] = B.mu_at(qla, qlo) / lam
        X["log10_ground_base"] = np.log10(g)
    if "loc" in groups:
        X["lat"] = qla
        X["lon"] = qlo
    return pd.DataFrame(X)


# ---------------------------------------------------------------------------------------------------------
# rows, fit, correction terms
# ---------------------------------------------------------------------------------------------------------
def rows(B, T1, T2, r, seed, groups=("cat", "base", "loc")):
    """Targets (catalog quakes in [T1, T2)) and controls from the base (r per expected quake), with features."""
    rng = np.random.default_rng(seed)
    C = B.sample_controls(T1, T2, r, rng)
    ti = np.nonzero((B.t >= T1) & (B.t < T2))[0]
    qt = np.r_[B.t[ti], C["t"]]
    qla = np.r_[B.la[ti], C["la"]]
    qlo = np.r_[B.lo[ti], C["lo"]]
    F = features(B, qt, qla, qlo, groups)
    F["is_target"] = np.r_[np.ones(ti.size, bool), np.zeros(C["t"].size, bool)]
    F["t"] = qt
    F["la"] = qla
    F["lo"] = qlo
    F["L"] = C["L"]
    F["ev"] = np.r_[ti, np.full(C["t"].size, -1)]
    return F, C


META = ("is_target", "t", "la", "lo", "L", "ev")


def feat_cols(F, groups):
    cols = [c for c in F.columns if c not in META]
    if "loc" not in groups:
        cols = [c for c in cols if c not in ("lat", "lon")]
    return cols


def fit(F, cols, params, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    y = F.is_target.to_numpy().astype(int)
    m = HistGradientBoostingClassifier(loss="log_loss", early_stopping=False, random_state=seed, **params)
    m.fit(F[cols].to_numpy(np.float32), y)
    m.cols_ = list(cols)
    L = float(F.L.to_numpy()[~F.is_target.to_numpy()].mean())
    f = f_of(m, F, L)
    tg = F.is_target.to_numpy()
    m.alpha_ = float(np.log(tg.sum() / np.sum(L * np.exp(f[~tg]))))
    m.L_ = L
    return m


def f_of(m, F, L=None):
    """ln G without alpha: logit - ln L_train."""
    L = m.L_ if L is None else L
    p = np.clip(m.predict_proba(F[m.cols_].to_numpy(np.float32))[:, 1], 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p)) - np.log(L)


def gain_terms(F, lnG):
    """base x G against the base on these rows: per-target ln G and per-control L (G - 1)."""
    tg = F.is_target.to_numpy()
    L = F.L.to_numpy()
    return lnG[tg], L[~tg] * (np.exp(lnG[~tg]) - 1.0)


# ---------------------------------------------------------------------------------------------------------
# smoothed-seismicity map
# ---------------------------------------------------------------------------------------------------------
class Map:
    """Gaussian-smoothed density of quakes in [0, T_ref) on a lat/lon grid, mixed with a uniform floor eps,
    normalized over R (cell areas by cos(lat)); lambda_map(x) = C * u(x), C = quakes per day in the reference window."""

    def __init__(self, B, T0, T1, bw_km, C, eps=0.02, cell_deg=None):
        from scipy.ndimage import gaussian_filter
        la0, la1, lo0, lo1 = B.bbox
        ext = max(la1 - la0, lo1 - lo0)
        cd = cell_deg or min(0.01, ext / 400.0)
        pad = 4 * bw_km / KM_DEG + cd
        self.la0, self.lo0, self.cd = la0 - pad, lo0 - pad, cd
        nla = int(np.ceil((la1 - la0 + 2 * pad) / cd)) + 1
        nlo = int(np.ceil((lo1 - lo0 + 2 * pad) / cd)) + 1
        k = (B.t >= T0) & (B.t < T1)
        ia = np.clip(((B.la[k] - self.la0) / cd).astype(int), 0, nla - 1)
        io = np.clip(((B.lo[k] - self.lo0) / cd).astype(int), 0, nlo - 1)
        H = np.zeros((nla, nlo))
        np.add.at(H, (ia, io), 1.0)
        latc = 0.5 * (la0 + la1)
        sig = (bw_km / (KM_DEG * cd), bw_km / (KM_DEG * cd * np.cos(np.radians(latc))))
        S = gaussian_filter(H, sig, mode="constant")
        gla = self.la0 + (np.arange(nla) + 0.5) * cd
        glo = self.lo0 + (np.arange(nlo) + 0.5) * cd
        LA, LO = np.meshgrid(gla, glo, indexing="ij")
        inside = pip(B.poly_xy, LA.ravel(), LO.ravel()).reshape(nla, nlo)
        carea = (KM_DEG * cd) ** 2 * np.cos(np.radians(LA))
        Z = np.sum(np.where(inside, S, 0.0) * carea)
        ZU = np.sum(np.where(inside, 1.0, 0.0) * carea)
        # per km^2; integrates to 1 over the cells whose centres are in R (also defined in boundary cells)
        self.u = (1 - eps) * S / Z + eps / ZU
        self.C = C
        self.shape = (nla, nlo)

    def density(self, qla, qlo):
        ia = np.clip(((np.asarray(qla) - self.la0) / self.cd).astype(int), 0, self.shape[0] - 1)
        io = np.clip(((np.asarray(qlo) - self.lo0) / self.cd).astype(int), 0, self.shape[1] - 1)
        return self.u[ia, io]

    def rate(self, qla, qlo):
        return self.C * self.density(qla, qlo)


# ---------------------------------------------------------------------------------------------------------
# blends and bootstrap
# ---------------------------------------------------------------------------------------------------------
def fit_blend(lamG, lamB, lamM, LamG, LamB, LamM, use_map=True):
    """Weights on the simplex maximizing sum ln(w1 lamG + w2 lamB + w3 lamM) - (w1 LamG + w2 LamB + w3 LamM)."""
    from scipy.optimize import minimize
    comps = [lamG, lamB] + ([lamM] if use_map else [])
    Ls = [LamG, LamB] + ([LamM] if use_map else [])
    X = np.vstack(comps)
    Lv = np.array(Ls)

    def nll(z):
        w = np.exp(z - z.max())
        w /= w.sum()
        return -(np.sum(np.log(w @ X)) - w @ Lv)
    best = None
    for z0 in ([2.0, 0.0, 0.0][:len(comps)], [0.0] * len(comps), [3.0, 1.0, 0.0][:len(comps)]):
        r = minimize(nll, np.array(z0, float), method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-8, maxiter=4000))
        if best is None or r.fun < best.fun:
            best = r
    w = np.exp(best.x - best.x.max())
    w /= w.sum()
    return w, -best.fun


def corrected_integrals(base_by_block, block, L, multiplier):
    """Estimate only the increment over the known base integral in each block."""
    return base_by_block + np.bincount(block, weights=L * (multiplier - 1.0),
                                       minlength=len(base_by_block))


def fixed_count_se(contribution, n_events):
    """Monte Carlo SE of the sum per event for an iid sample of fixed size."""
    n = len(contribution)
    if n < 2 or n_events == 0:
        return float("nan")
    return float(np.sqrt(n) * np.std(contribution, ddof=1) / n_events)


def block_boot(d, n, B=2000, seed=1):
    """Gain per event (sum d / sum n) with a percentile interval from resampling blocks."""
    idx = np.random.default_rng(seed).integers(0, d.size, (B, d.size))
    g = d[idx].sum(1) / n[idx].sum(1)
    return float(d.sum() / n.sum()), [float(x) for x in np.percentile(g, [2.5, 97.5])]
