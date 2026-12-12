"""Flexible ETAS for BE (forecast_v4/be): an EM fit with per-source kernels, so that one code fits

  - strong ETAS with time-varying completeness (the ETH etas package's mc = "var": targets weighted by
    zeta = exp(beta dmc), observed sources' triggering scaled by xi = exp(-(a - beta - gamma rho) dmc));
  - smaller quakes (M4.0 to completeness) as sources only, never targets (Nandan et al. 2021 auxiliary
    sources), optionally with a free productivity factor s per zone;
  - the magnitude-dependent Omori kernel (MDOK, Nandan et al. 2021): c(m) = 10^(c0 + c1 m'),
    omega(m) = omega0 + omega1 m', m' = m - M0;
  - parameters per zone or shared by all zones (global), with each zone's own free background
    (the package's Gaussian-kernel background from the background probabilities, bandwidth^2 = 900 km^2).

Kernel (rate density of quakes at or above the zone's completeness mc_z):
  g_i(dt, r) = e^{lw_i} k0 e^{a m'_i} e^{-dt/tau} (dt + c_i)^{-1-omega_i} (r^2 + D_i)^{-1-rho},  D_i = d e^{gamma m'_i}.
lw_i holds fixed offsets: in a global fit -beta_z (mc_z - 0.05 - M0) (so k0 e^{a m'} counts quakes above a
common M0 + 0.05 and the zone's share above its own mc follows Gutenberg-Richter), plus log s_z for the
smaller quakes when their factor is free.

Expectation step as the package (P_ij = g_ij / total, total = mu_j + sum_i xi_i g_ij; l_hat with zeta);
maximization step = the package's objective (Poisson term of l_hat against G_i on each source's window,
plus the space-time density term with the time kernel normalised on [0, inf)), maximised by L-BFGS-B on
the pair weights binned by source magnitude x log10 lag (30 bins per decade) and x log10 squared distance,
each bin carrying its weighted mean lag or squared distance. Stopping rule: the package's (sum of
parameter changes below 1e-3).
"""
import ctypes
import os
import subprocess

import numpy as np
from scipy.optimize import minimize
from shapely.geometry import Polygon

import importlib

from etasfast.core import lib as eflib, time_integral as TI

_effit = importlib.import_module("etasfast.fit")

HERE = os.path.dirname(os.path.abspath(__file__))
_SO = f"{HERE}/libfetas.so"
if not os.path.exists(_SO) or os.path.getmtime(_SO) < os.path.getmtime(f"{HERE}/fetas.c"):
    subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", _SO, f"{HERE}/fetas.c", "-lm"], check=True)
_lib = ctypes.CDLL(_SO)
_vp, ci, cd = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
_lib.fe_tail.argtypes = [ci, _vp, _vp, cd, _vp, _vp, _vp, _vp, _vp]
_lib.fe_tint.argtypes = [ci, _vp, _vp, cd, _vp, _vp, _vp]
_lib.fe_estep.restype = cd
_lib.fe_estep.argtypes = ([ci, _vp, _vp, _vp, _vp, _vp, _vp, _vp, ci, ci, ci, _vp, _vp, _vp, _vp, _vp, cd, cd,
                           _vp, ci, _vp, _vp, _vp, ci, cd, cd, cd, _vp, _vp, _vp, _vp, _vp, _vp, _vp, _vp, _vp])
_lib.fe_rate.argtypes = [ci, _vp, _vp, _vp, ci, _vp, _vp, _vp, _vp, _vp, _vp, _vp, cd, cd, cd, cd, _vp]
LN10 = np.log(10.0)
R_E = 6378.1
C = lambda x, dt=np.float64: np.ascontiguousarray(x, dtype=dt)
P = lambda a: a.ctypes.data

M_LO, NBIN = 3.85, 60            # magnitude bins of 0.1 from 3.9 (index = round((m - 3.9) / 0.1))
KD_LO, KD_PER, NKD = -8.0, 30, 400      # log10 lag (days) bins
KS_LO, KS_PER, NKS = -3.0, 30, 380      # log10 squared distance (km^2) bins
NAMES = ("log10_k0", "a", "c0", "c1", "om0", "om1", "log10_tau", "log10_d", "gamma", "rho")
BOUNDS = {"log10_k0": (-20, 10), "a": (0.01, 20), "c0": (-8, 0), "c1": (-1.5, 1.5), "om0": (-0.99, 1), "om1": (-0.5, 0.5),
          "log10_tau": (0.01, 12.26), "log10_d": (-4, 3), "gamma": (-1, 5), "rho": (0.01, 5)}


def tail(c, om, tau, x):
    """Tail integral F(x) = int_x^inf e^{-t/tau} (t + c)^{-1-omega} dt and its derivatives by c, omega, tau."""
    c, om, x = C(c), C(om), C(x)
    n = x.size
    F, Fc, Fw, Ft = (np.empty(n) for _ in range(4))
    _lib.fe_tail(n, P(c), P(om), float(tau), P(x), P(F), P(Fc), P(Fw), P(Ft))
    return F, Fc, Fw, Ft


def tint(c, om, tau, lo, hi):
    c, om, lo, hi = C(c), C(om), C(lo), C(hi)
    out = np.empty(lo.size)
    _lib.fe_tint(lo.size, P(c), P(om), float(tau), P(lo), P(hi), P(out))
    return out


# ----------------------------------------------------------------------------------------------- zone data
class FZone:
    """Sources (observed quakes at or above their mc_current, plus optional auxiliary smaller quakes that are
    sources only), targets (observed quakes after the window start) and their pairs, for one zone."""

    def __init__(self, z, main, aux, mc_z, beta, tw0, tw1, aux0=0.0, M0=None, lw_zone=0.0, bw_sq=900.0, coppersmith=100.0):
        self.z, self.mc, self.beta = z, float(mc_z), float(beta)
        self.M0 = self.mc - 0.05 if M0 is None else float(M0)
        self.tw0, self.tw1, self.T = float(tw0), float(tw1), float(tw1 - tw0)
        self.bw_sq = float(bw_sq)
        km = (main["t"] >= aux0) & (main["t"] < tw1) & (main["m"] >= main["mcc"] - 1e-9)
        t = np.r_[main["t"][km], aux["t"][(aux["t"] >= aux0) & (aux["t"] < tw1)]] if aux is not None else main["t"][km]
        ka = ((aux["t"] >= aux0) & (aux["t"] < tw1)) if aux is not None else None
        cat = lambda k: np.r_[main[k][km], aux[k][ka]] if aux is not None else main[k][km]
        la, lo, m = cat("la"), cat("lo"), np.round(cat("m"), 1)
        is_aux = np.r_[np.zeros(int(km.sum()), bool), np.ones(int(ka.sum()), bool)] if aux is not None else np.zeros(int(km.sum()), bool)
        mcc = np.r_[main["mcc"][km], np.full(int(ka.sum()), self.mc)] if aux is not None else main["mcc"][km]
        o = np.lexsort((is_aux, t))                         # by time; a main quake before an aux one at equal times
        self.t, self.la, self.lo, self.m, self.is_aux, self.mcc = t[o], la[o], lo[o], m[o], is_aux[o], mcc[o]
        self.ns = self.t.size
        self.mp = self.m - self.M0
        self.dmc = np.where(self.is_aux, 0.0, self.mcc - self.mc)
        self.lw0 = np.full(self.ns, float(lw_zone))
        self.bin = C(np.clip(np.round((self.m - 3.9) / 0.1), 0, NBIN - 1), np.int32)
        tgt = (~self.is_aux) & (self.t > self.tw0)
        self.s_tgt = C(np.where(tgt, np.cumsum(tgt) - 1, -1), np.int32)
        self.nt = int(tgt.sum())
        self.t_t, self.t_la, self.t_lo, self.t_m = self.t[tgt], self.la[tgt], self.lo[tgt], self.m[tgt]
        self.zeta = C(np.exp(self.beta * (self.mcc[tgt] - self.mc)))
        self.start = np.maximum(self.tw0 - self.t, 0.0)
        self.end = self.tw1 - self.t
        # pairs (etasfast's builder: targets strictly later and within coppersmith x the rupture length)
        s_ns = C(np.round(self.t * 86400e9), np.int64)
        t_ns = s_ns[tgt].copy()
        rs = C(np.square(10 ** (0.59 * self.m - 2.44) * coppersmith))
        sla, slo = C(np.radians(self.la)), C(np.radians(self.lo))
        tla, tlo = C(sla[tgt]), C(slo[tgt])
        offs = np.zeros(self.ns + 1, np.int64)
        eflib.ef_build_pairs(0, self.ns, s_ns, sla, slo, rs, self.nt, t_ns, tla, tlo, R_E, offs, None, None, None)
        self.offs = C(np.cumsum(offs), np.int64)
        npair = int(self.offs[-1])
        self.p_tgt, self.p_s2, self.p_dt = np.empty(npair, np.int32), np.empty(npair), np.empty(npair)
        eflib.ef_build_pairs(1, self.ns, s_ns, sla, slo, rs, self.nt, t_ns, tla, tlo, R_E, self.offs, self.p_tgt.ctypes.data,
                             self.p_s2.ctypes.data, self.p_dt.ctypes.data)
        self.npair = npair
        self.kdt = C(np.clip(np.floor((np.log10(np.maximum(self.p_dt, 1e-12)) - KD_LO) * KD_PER), 0, NKD - 1), np.int16)
        self.ks2 = C(np.clip(np.floor((np.log10(np.maximum(self.p_s2, 1e-12)) - KS_LO) * KS_PER), 0, NKS - 1), np.int16)
        self.has = C(np.bincount(self.p_tgt, minlength=self.nt) > 0, np.int8)
        self.g = np.empty(npair)
        self.pbg = np.full(self.nt, 0.1)
        self.log_s = 0.0                                   # productivity factor of the auxiliary sources (log)

    def kernel_arrays(self, th):
        k0, tau, d = 10 ** th["log10_k0"], 10 ** th["log10_tau"], 10 ** th["log10_d"]
        mp = self.mp
        A = self.lw0 + np.log(k0) + th["a"] * mp + np.where(self.is_aux, self.log_s, 0.0)
        c = 10 ** (th["c0"] + th["c1"] * mp)
        om = th["om0"] + th["om1"] * mp
        D = d * np.exp(th["gamma"] * mp)
        xi = np.where(self.is_aux, 1.0, np.exp(-(th["a"] - self.beta - th["gamma"] * th["rho"]) * self.dmc))
        return A, c, om, D, xi, tau

    def estep(self, th):
        A, c, om, D, xi, tau = self.kernel_arrays(th)
        A, c, op, D, xi = C(A), C(c), C(1.0 + om), C(D), C(xi)
        self.lhat = np.empty(self.ns)
        mu, pbg, ptr = np.empty(self.nt), np.empty(self.nt), np.empty(self.nt)
        self.TW, self.TWd = np.zeros((NBIN, NKD)), np.zeros((NBIN, NKD))
        self.SW, self.SWs = np.zeros((NBIN, NKS)), np.zeros((NBIN, NKS))
        pb = C(self.pbg)
        n_hat = _lib.fe_estep(self.ns, P(self.offs), P(self.p_tgt), P(self.p_s2), P(self.p_dt), P(self.kdt), P(self.ks2),
                              P(self.bin), NBIN, NKD, NKS, P(A), P(c), P(op), P(D), P(xi), 1.0 / tau, 1.0 + th["rho"],
                              P(self.s_tgt), self.nt, P(self.zeta), P(pb), P(self.has), 1, self.bw_sq, self.T, 0.0,
                              P(self.g), P(self.lhat), P(mu), P(pbg), P(ptr), P(self.TW), P(self.TWd), P(self.SW), P(self.SWs))
        self.pbg, self.mu_t, self.ptrig, self.n_hat = pbg, mu, ptr, n_hat
        return n_hat


# ----------------------------------------------------------------------------------------------- M-step
def _stack(zones):
    """Sufficient statistics of a group of zones that share the kernel parameters."""
    S = dict(TW=sum(z.TW for z in zones), TWd=sum(z.TWd for z in zones), SW=sum(z.SW for z in zones),
             SWs=sum(z.SWs for z in zones))
    S["Wb"] = S["TW"].sum(1)
    S["dbar"] = np.where(S["TW"] > 0, S["TWd"] / np.where(S["TW"] > 0, S["TW"], 1.0), 1.0)
    S["s2bar"] = np.where(S["SW"] > 0, S["SWs"] / np.where(S["SW"] > 0, S["SW"], 1.0), 1.0)
    S["TWd_tot"] = float(S["TWd"].sum())
    cat = lambda k: np.concatenate([getattr(z, k) for z in zones])
    S["mp"], S["lw0"], S["lhat"], S["start"], S["end"], S["bin"] = (cat(k) for k in ("mp", "lw0", "lhat", "start", "end", "bin"))
    S["is_aux"] = cat("is_aux")
    S["zid"] = np.concatenate([np.full(z.ns, i) for i, z in enumerate(zones)])
    S["nz"] = len(zones)
    M0s = {z.M0 for z in zones}
    assert len(M0s) == 1, "zones sharing parameters need one M0"
    S["mpb"] = 3.9 + 0.1 * np.arange(NBIN) - zones[0].M0
    S["used"] = np.nonzero((S["Wb"] > 0) | (np.bincount(S["bin"], minlength=NBIN) > 0))[0]
    S["pos"] = S["start"] > 0
    return S


def objective(x, S, log_s=None, want_grad=True):
    """Value (to maximise) of the maximization-step objective and its gradient by the 10 kernel parameters
    (and by each zone's log s when log_s is given)."""
    th = dict(zip(NAMES, x[:10]))
    k0, tau, d, rho, gam, a = 10 ** th["log10_k0"], 10 ** th["log10_tau"], 10 ** th["log10_d"], th["rho"], th["gamma"], th["a"]
    mpb = S["mpb"]
    cb = 10 ** (th["c0"] + th["c1"] * mpb)
    omb = th["om0"] + th["om1"] * mpb
    Db = d * np.exp(gam * mpb)
    u = S["used"]
    # distribution term: time
    N, Nc, Nw, Nt = (np.zeros(NBIN) for _ in range(4))
    N[u], Nc[u], Nw[u], Nt[u] = tail(cb[u], omb[u], tau, np.zeros(u.size))
    Wb = S["Wb"]
    L = np.log(S["dbar"][u] + cb[u][:, None])
    TWu = S["TW"][u]
    val = -np.sum((1 + omb[u])[:, None] * TWu * L) - S["TWd_tot"] / tau - np.sum(Wb[u] * np.log(N[u]))
    g_c = np.zeros(NBIN); g_w = np.zeros(NBIN); g_D = np.zeros(NBIN)
    g_c[u] = -(1 + omb[u]) * np.sum(TWu / (S["dbar"][u] + cb[u][:, None]), 1) - Wb[u] * Nc[u] / N[u]
    g_w[u] = -np.sum(TWu * L, 1) - Wb[u] * Nw[u] / N[u]
    g_tau = S["TWd_tot"] / tau ** 2 - np.sum(Wb[u] * Nt[u] / N[u])
    # distribution term: space
    Ls = np.log(S["s2bar"][u] + Db[u][:, None])
    SWu = S["SW"][u]
    val += np.sum(Wb[u] * (np.log(rho) - np.log(np.pi) + rho * np.log(Db[u]))) - (1 + rho) * np.sum(SWu * Ls)
    g_D[u] = Wb[u] * rho / Db[u] - (1 + rho) * np.sum(SWu / (S["s2bar"][u] + Db[u][:, None]), 1)
    g_rho = np.sum(Wb[u] * (1 / rho + np.log(Db[u]))) - np.sum(SWu * Ls)
    # Poisson term of the aftershock counts
    b = S["bin"]
    ci_, oi_, Di = cb[b], omb[b], Db[b]
    Fe, Fec, Few, Fet = tail(ci_, oi_, tau, S["end"])
    Fs, Fsc, Fsw, Fst = N[b].copy(), Nc[b].copy(), Nw[b].copy(), Nt[b].copy()
    pos = S["pos"]
    if pos.any():
        Fs[pos], Fsc[pos], Fsw[pos], Fst[pos] = tail(ci_[pos], oi_[pos], tau, S["start"][pos])
    T = Fs - Fe
    Tc, Tw, Tt = Fsc - Fec, Fsw - Few, Fst - Fet
    ok = T > 1e-300
    lw = S["lw0"].copy()
    if log_s is not None:
        lw = lw + np.where(S["is_aux"], np.asarray(log_s)[S["zid"]], 0.0)
    logG = np.full(T.size, -700.0)
    logG[ok] = lw[ok] + np.log(k0) + a * S["mp"][ok] + np.log(np.pi) - np.log(rho) - rho * np.log(Di[ok]) + np.log(T[ok])
    G = np.exp(logG)
    lh = S["lhat"]
    val += float(np.sum(lh * logG - G))
    if not want_grad:
        return val
    e = lh - G
    eT = np.where(ok, e / np.where(ok, T, 1.0), 0.0)
    eT = np.nan_to_num(eT, nan=0.0, posinf=1e300, neginf=-1e300)
    g_c += np.bincount(b, weights=eT * Tc, minlength=NBIN)
    g_w += np.bincount(b, weights=eT * Tw, minlength=NBIN)
    g_tau += float(np.sum(eT * Tt))
    g_D += np.bincount(b, weights=e * (-rho / Di), minlength=NBIN)
    g_rho += float(np.sum(e * (-1 / rho - np.log(Di))))
    grad = np.zeros(x.size)
    grad[0] = LN10 * np.sum(e)                                 # log10_k0
    grad[1] = np.sum(e * S["mp"])                              # a
    grad[2] = np.sum(g_c * cb * LN10)                          # c0
    grad[3] = np.sum(g_c * cb * LN10 * mpb)                    # c1
    grad[4] = np.sum(g_w)                                      # om0
    grad[5] = np.sum(g_w * mpb)                                # om1
    grad[6] = g_tau * tau * LN10                               # log10_tau
    grad[7] = np.sum(g_D * Db) * LN10                          # log10_d
    grad[8] = np.sum(g_D * Db * mpb)                           # gamma
    grad[9] = g_rho                                            # rho
    if log_s is not None:
        grad[10:] = np.bincount(S["zid"], weights=np.where(S["is_aux"], e, 0.0), minlength=S["nz"])
    return val, grad


def mstep(x0, S, free, log_s0=None, fit_s=False, prior=None):
    """Maximise the objective over the free kernel parameters (bool mask over NAMES) and, if fit_s, each
    zone's log s, by etasfast's damped Newton steps with bounds (Hessian by forward differences of the
    analytic gradient). Returns the new full parameter vector, log s and the final value."""
    x0 = np.asarray(x0, float)
    idx = np.nonzero(free)[0]
    ns_ = S["nz"] if fit_s else 0
    lo = np.array([BOUNDS[NAMES[i]][0] for i in idx] + [-12.0] * ns_)
    hi = np.array([BOUNDS[NAMES[i]][1] for i in idx] + [3.0] * ns_)

    def full(y):
        x = x0.copy()
        x[idx] = y[:idx.size]
        return x, (y[idx.size:] if fit_s else log_s0)

    def vg(y):
        x, ls = full(y)
        v, gr = objective(np.r_[x, ls] if fit_s else x, S, log_s=ls)
        if prior is not None:                       # Gaussian prior on the kernel parameters (MAP-EM)
            ref, iv = prior
            v = v - 0.5 * float(np.sum(iv * (x - ref) ** 2))
            gr = gr.copy()
            gr[:10] = gr[:10] - iv * (x - ref)
        return v, (np.r_[gr[idx], gr[10:]] if fit_s else gr[idx])

    def F(y):
        v, gy = vg(y)
        if not (np.isfinite(v) and np.all(np.isfinite(gy))):
            return -np.inf, np.zeros(y.size), -np.eye(y.size)
        H = np.zeros((y.size, y.size))
        for k in range(y.size):
            h = 1e-6 * max(1.0, abs(y[k]))
            yp = y.copy()
            yp[k] = yp[k] + h if yp[k] + h <= hi[k] else yp[k] - h
            H[:, k] = (vg(yp)[1] - gy) / (yp[k] - y[k])
        H = 0.5 * (H + H.T)
        return v, gy, H

    y0 = np.clip(np.r_[x0[idx], (log_s0 if fit_s else [])], lo, hi)
    y, val, _ = _effit._newton(F, y0, lo, hi)
    x, ls = full(y)
    return x, ls, val


def fit(zones, theta0, free=None, groups=None, fit_s=False, max_iter=300, tol=1e-3, verbose=False, priors=None):
    """EM fit. groups: list of lists of zone indices sharing parameters (default: each zone alone).
    theta0: dict (shared start) or list of dicts per group. Returns per-group parameter dicts and log s."""
    if groups is None:
        groups = [[i] for i in range(len(zones))]
    if free is None:
        free = np.array([True] * 10)
    th = [dict(theta0) if isinstance(theta0, dict) else dict(theta0[k]) for k in range(len(groups))]
    hist = []
    for it in range(max_iter):
        for gi, grp in enumerate(groups):
            for i in grp:
                zones[i].estep(th[gi])
        diff = 0.0
        for gi, grp in enumerate(groups):
            zs = [zones[i] for i in grp]
            S = _stack(zs)
            x0 = np.array([th[gi][k] for k in NAMES])
            ls0 = np.array([z.log_s for z in zs]) if fit_s else None
            x, ls, _ = mstep(x0, S, free, ls0, fit_s, prior=None if priors is None else priors[gi])
            diff = max(diff, float(np.sum(np.abs(x - x0))) + (float(np.sum(np.abs(ls - ls0))) if fit_s else 0.0))
            th[gi] = dict(zip(NAMES, map(float, x)))
            if fit_s:
                for z, l in zip(zs, ls):
                    z.log_s = float(l)
        hist.append(diff)
        if verbose:
            print(it, f"{diff:.2e}", flush=True)
        if diff < tol:
            break
    for gi, grp in enumerate(groups):
        for i in grp:
            zones[i].estep(th[gi])
    return dict(theta=th, iterations=it + 1, history=hist, log_s=[z.log_s for z in zones])


# ----------------------------------------------------------------------------------------------- forecasts
class GSet:
    """Parents with their own kernels: log prefactor A (all multipliers included), Omori c and omega,
    distance scale D, and the in-zone share fin of their distance kernel (rho shared)."""

    def __init__(self, name, t, la, lo, m, A, c, om, D, rho, poly, g, seed=0):
        o = np.argsort(np.asarray(t, float), kind="stable")
        self.name = name
        self.t, self.la, self.lo, self.m, self.A, self.c, self.om, self.D = (np.asarray(v, float)[o] for v in (t, la, lo, m, A, c, om, D))
        self.fin = g["fin_kernel"](self.la, self.lo, self.D, rho, poly, K=128, seed=seed) if self.t.size else np.zeros(0)
        self.prod = np.exp(self.A) * np.pi * self.D ** (-rho) / rho * self.fin    # x time integral = expected in-zone count

    def __len__(self):
        return self.t.size


class FModel:
    """Forecast model: mu(x) + sum over parent sets of their kernels. Rates are densities (per day per km^2)
    of quakes at or above the zone's completeness, like forecast_v3.variants.ZoneModel's mu + trig."""

    def __init__(self, g, z, tau, rho, bm, mc, beta, sets, name="", info=None):
        self.g, self.z, self.name = g, z, name
        self.tau, self.rho = float(tau), float(rho)
        self.mc, self.beta = float(mc), float(beta)
        self.poly = Polygon(g["zones"][z]["coords"])
        self.L0 = g["zones"][z]["L0"]
        self.bm = bm
        self.bg_day = float(np.sum(bm["w"] * g["fin_gauss"](bm["la"], bm["lo"], np.sqrt(bm["bw_sq"]), self.poly)))
        self.ps = {s.name: s for s in sets}
        self.info = info or {}
        self.scale = {}                 # optional factors on the background ('bg') and on each parent set

    def mu(self, qla, qlo):
        return self.scale.get("bg", 1.0) * self.g["bg_density"](self.bm, np.asarray(qla, float), np.asarray(qlo, float))

    def trig(self, qt, qla, qlo, delay, which=None):
        qt, qla, qlo = C(qt), C(np.radians(qla)), C(np.radians(qlo))
        out = np.zeros(qt.size)
        for name, s in self.ps.items():
            if (which is not None and name != which) or len(s) == 0:
                continue
            o = np.empty(qt.size)
            # keep every array alive across the C call (a temporary's buffer could be freed before it runs)
            st, sla, slo, sA, sc, sop, sD = (C(v) for v in (s.t, np.radians(s.la), np.radians(s.lo), s.A, s.c, 1.0 + s.om, s.D))
            _lib.fe_rate(qt.size, P(qt), P(qla), P(qlo), len(s), P(st), P(sla), P(slo), P(sA), P(sc), P(sop), P(sD),
                         1.0 / self.tau, 1.0 + self.rho, float(delay), R_E, P(o))
            out += self.scale.get(name, 1.0) * o
        return out

    def rate(self, qt, qla, qlo, delay):
        return self.mu(qla, qlo) + self.trig(qt, qla, qlo, delay)

    def comp_bounds(self, bounds, delay, which=None):
        """Cumulative expected triggered count (M >= mc, in zone) from each bound's parents up to the bound,
        each parent counted from its delay on (differences give the count between bounds)."""
        bounds = np.asarray(bounds, float)
        out = np.zeros(bounds.size)
        for name, s in self.ps.items():
            if (which is not None and name != which) or len(s) == 0:
                continue
            key = np.round(s.c, 12) + 1j * np.round(s.om, 12)
            for kk in np.unique(key):
                k = key == kk
                t, pr = s.t[k], s.prod[k]
                c_, om_ = float(kk.real), float(kk.imag)
                for bi, B in enumerate(bounds):
                    sel = t < B - delay
                    if sel.any():
                        out[bi] += self.scale.get(name, 1.0) * float(np.sum(pr[sel] * TI(c_, om_, self.tau, np.full(int(sel.sum()), float(delay)), B - t[sel])))
        return out

    def expected(self, bounds, delay):
        bounds = np.asarray(bounds, float)
        return self.scale.get("bg", 1.0) * self.bg_day * np.diff(bounds) + np.diff(self.comp_bounds(bounds, delay))

    def parents(self):
        """Parent sets for sampling: each with times, places (zone-local degrees), magnitudes, the kernel's
        log prefactor A (all multipliers included), Omori c and omega, distance scale D, rho and tau, and the
        expected in-zone count per unit time integral (prod); plus the background model."""
        out = {name: dict(t=s.t, la=s.la, lo=s.lo, m=s.m, A=s.A, c=s.c, om=s.om, D=s.D, prod=s.prod, fin=s.fin)
               for name, s in self.ps.items()}
        return dict(sets=out, tau=self.tau, rho=self.rho, bm=self.bm, bg_day=self.bg_day, poly=self.poly, mc=self.mc,
                    kernel="g_j(dt, r) = exp(A_j - dt/tau) (dt + c_j)^(-1-om_j) (r^2 + D_j)^(-1-rho), r in km (haversine, R = 6378.1)")


def kernel_of(th, mp):
    """Per-parent kernel pieces (without offsets) at magnitudes above M0: log k0 + a m', c, omega, D."""
    return (np.log(10 ** th["log10_k0"]) + th["a"] * mp, 10 ** (th["c0"] + th["c1"] * mp), th["om0"] + th["om1"] * mp,
            10 ** th["log10_d"] * np.exp(th["gamma"] * mp))


def model_from_fit(g, fz, th, main_all, aux_all=None, log_s=None, lw_zone=0.0, name="", seed=0, mult_main=1.0, mult_aux=1.0):
    """FModel for forecasting from a fitted zone: parents = all observed quakes at or above their mc_current
    (with xi) and, if given, the smaller quakes (with the zone's factor s); background weights P_bg zeta / T at
    the fit's targets. mult_main / mult_aux: extra factors on the two sets (e.g. a global triggering scale)."""
    poly = Polygon(g["zones"][fz.z]["coords"])
    rho, tau = th["rho"], 10 ** th["log10_tau"]
    m = np.round(np.asarray(main_all["m"], float), 1)
    keep = m >= main_all["mcc"] - 1e-9
    mp = m[keep] - fz.M0
    A, c, om, D = kernel_of(th, mp)
    dmc = main_all["mcc"][keep] - fz.mc
    A = A + lw_zone - (th["a"] - fz.beta - th["gamma"] * rho) * dmc + np.log(mult_main)
    sets = [GSet("main", main_all["t"][keep], main_all["la"][keep], main_all["lo"][keep], m[keep], A, c, om, D, rho, poly, g, seed=seed)]
    if aux_all is not None:
        ma = np.round(np.asarray(aux_all["m"], float), 1)
        mpa = ma - fz.M0
        Aa, ca, oma, Da = kernel_of(th, mpa)
        ls = fz.log_s if log_s is None else log_s
        sets.append(GSet("aux", aux_all["t"], aux_all["la"], aux_all["lo"], ma, Aa + lw_zone + ls + np.log(mult_aux), ca, oma, Da,
                         rho, poly, g, seed=seed + 1))
    pbg = np.nan_to_num(np.asarray(fz.pbg, float))
    bm = dict(kind="free", la=np.asarray(fz.t_la, float), lo=np.asarray(fz.t_lo, float), w=pbg * fz.zeta / fz.T, bw_sq=fz.bw_sq)
    return FModel(g, fz.z, tau, rho, bm, fz.mc, fz.beta, sets, name=name,
                  info=dict(theta=dict(th), log_s=ls if aux_all is not None else None, M0=fz.M0, lw_zone=lw_zone))
