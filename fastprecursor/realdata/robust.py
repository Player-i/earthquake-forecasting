"""Combining earthquakes robustly.

PMF so far adds the earthquakes' scores with weights from the station noise model:
    T = sum_e Z_e / sqrt(sum_e D_e),   z_e = Z_e / sqrt(D_e) ~ N(0, 1) if the model is right.
On real data each earthquake's z_e has its own spread sigma_e and heavy tails (a few outlier
windows). Here, per earthquake and time constant, z_e is standardized by its own null
windows, u_e = (z_e - m_e) / sigma_e, passed through psi, and combined with the weights that
are optimal for a precursor of the same size on every earthquake:
    T = sum_e (sqrt(D_e) / sigma_e) psi(u_e) / sqrt(sum_e D_e / sigma_e^2).
psi: identity (reweighting only), Huber (clip at c), or rank-Gaussianization (each
earthquake's null mapped to N(0, 1), extended linearly beyond its range).
A planted precursor of slip s adds (s / G) sqrt(D_e) (H_e A) / sigma_e to u_e before psi, so
the planted-signal test stays exact. Thresholds come from each method's own null samples.

Usage: python -I robust.py <variant-tag> [seed ...]
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import json
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, REPO_ROOT + "/fastprecursor/realdata")
from realanalyze import load, draw, N_NULL, N_CAL, N_TRIAL, ALPHA   # noqa: E402
from realpipe import WORK, L, G_SCALE, MU_KM2                          # noqa: E402

A = np.exp(-(L - 1 - np.arange(L)) / 15.6)


class EventScores:
    """Per-earthquake null tables in standardized units, and the psi transforms."""

    def __init__(self, pm, robust_scale):
        ok = pm["D"] > 0
        self.ok_any = ok.any()
        z = np.zeros_like(pm["Z"])
        z[ok] = pm["Z"][ok] / np.sqrt(pm["D"][ok])[:, None]
        self.z, self.D, self.ok = z, pm["D"], ok
        zr = z[ok]
        if len(zr) >= 10:
            if robust_scale:
                self.m = np.median(zr, 0)
                self.s = 1.4826 * np.median(np.abs(zr - self.m), 0)
            else:
                self.m, self.s = zr.mean(0), zr.std(0)
        else:
            self.m, self.s = np.zeros(z.shape[1]), np.ones(z.shape[1])
        self.s = np.maximum(self.s, 1e-9)
        self.h = pm["H"] @ A                                     # template response per tau
        u = (zr - self.m) / self.s
        # rank-Gaussianization table per tau: sorted null u and their normal scores
        n = len(u)
        self.us = np.sort(u, 0) if n else np.zeros((0, z.shape[1]))
        self.gs = stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n) if n else np.zeros(0)

    def u(self, idx):
        return (self.z[idx] - self.m) / self.s

    def gauss(self, u):
        """Map u to N(0,1) through this earthquake's null (linear beyond its range)."""
        out = np.empty_like(u)
        n = len(self.gs)
        if n < 2:
            return u.copy()
        for j in range(u.shape[1]):
            xs, ys = self.us[:, j], self.gs
            v = np.interp(u[:, j], xs, ys)
            lo, hi = u[:, j] < xs[0], u[:, j] > xs[-1]
            # beyond the observed range: continue with unit slope in u
            v[lo] = ys[0] + (u[lo, j] - xs[0])
            v[hi] = ys[-1] + (u[hi, j] - xs[-1])
            out[:, j] = v
        return out


def make_psi(kind, c=None):
    if kind == "identity":
        return lambda es, u: u
    if kind == "huber":
        return lambda es, u: np.clip(u, -c, c)
    if kind == "rank":
        return lambda es, u: es.gauss(u)
    if kind == "soft":
        return lambda es, u: c * np.tanh(u / c)
    raise ValueError(kind)


def evaluate(tag, seed=7, methods=None, fixed_tau=None, verbose=True):
    rng = np.random.default_rng(seed)
    P, PU, PN = load()
    n_ev = len(P)
    idx_null, idx_cal, idx_tr = draw(P, N_NULL, rng), draw(P, N_CAL, rng), draw(P, N_TRIAL, rng)
    PM = [np.load(f"{WORK}/ev{k:02d}_pmfv_{tag}.npz") for k in range(n_ev)]
    evs = [e for e in range(n_ev) if len(P[e]["cand"])]
    taus = PM[0]["taus"]
    jsel = np.arange(len(taus)) if fixed_tau is None else np.array([int(np.argmin(np.abs(taus - fixed_tau)))])
    mw = np.linspace(5.8, 7.0, 73)
    slip = 10 ** (1.5 * mw + 9.1) / MU_KM2
    s_hat = json.load(open(f"{WORK}/real_results_2.json"))["implied_precursor"]["slip_m_on_1km2"]
    if methods is None:
        methods = [("model weights (current)", None, None),
                   ("reweighted", "identity", False),
                   ("reweighted, robust scale", "identity", True),
                   ("Huber c=2", "huber", True, 2.0), ("Huber c=3", "huber", True, 3.0),
                   ("rank-Gaussianized", "rank", True)]
    out = {}
    for spec in methods:
        name, kind, rob = spec[0], spec[1], spec[2]
        c = spec[3] if len(spec) > 3 else None
        if kind is None:          # current combination: sum Z / sqrt(sum D)
            def stat(idx, add=0.0):
                Z = sum(PM[e]["Z"][idx[:, e]][:, jsel] + add * PM[e]["D"][idx[:, e]][:, None] *
                        (PM[e]["H"] @ A)[jsel][None, :] for e in evs)
                D = sum(PM[e]["D"][idx[:, e]] for e in evs)
                with np.errstate(divide="ignore", invalid="ignore"):
                    return Z / np.sqrt(D)[:, None], D
        else:
            ES = {e: EventScores(PM[e], rob) for e in evs}
            psi = make_psi(kind, c)

            def stat(idx, add=0.0):
                num = 0.0
                den = 0.0
                for e in evs:
                    es = ES[e]
                    ii = idx[:, e]
                    D = es.D[ii]
                    u = es.u(ii)[:, jsel]
                    if add:
                        u = u + (add * np.sqrt(D))[:, None] * es.h[jsel][None, :] / es.s[jsel][None, :]
                    v = psi(es, u) if kind != "rank" else es.gauss(u) if len(jsel) == len(taus) else \
                        _gauss_sub(es, u, jsel)
                    w = np.sqrt(D)[:, None] / es.s[jsel][None, :]
                    w = np.where((D > 0)[:, None], w, 0.0)
                    num = num + w * v
                    den = den + w ** 2
                with np.errstate(divide="ignore", invalid="ignore"):
                    return num / np.sqrt(den), np.asarray(den).max(1) if np.ndim(den) == 2 else den
        zc, dc = stat(idx_cal)
        okc = dc > 0
        mu, sd = zc[okc].mean(0), zc[okc].std(0)

        def Zmax(idx, add=0.0):
            z, d = stat(idx, add)
            zs = ((z - mu) / sd).max(1)
            zs[d <= 0] = -np.inf
            return zs
        Zn = Zmax(idx_null)
        thr = np.quantile(Zn[np.isfinite(Zn)], 1 - ALPHA)
        thr05 = np.quantile(Zn[np.isfinite(Zn)], 0.95)
        det = np.array([np.mean(Zmax(idx_tr, s / G_SCALE) > thr) for s in slip])
        z_if = Zmax(idx_tr, s_hat / G_SCALE)

        def cross(level):
            i = np.flatnonzero(det >= level)
            if not len(i) or i[0] == 0:
                return float("nan")
            i = i[0]
            return float(mw[i - 1] + (level - det[i - 1]) / (det[i] - det[i - 1]) * (mw[i] - mw[i - 1]))
        # the real earthquakes: append each one's real window as an extra row, score it
        if kind is None:
            zr = sum(PM[e]["Z_real"][jsel] for e in range(n_ev)) / np.sqrt(sum(PM[e]["D_real"] for e in range(n_ev)))
        else:
            num = 0.0; den = 0.0
            for e in evs:
                es, Dr = ES[e], float(PM[e]["D_real"])
                if Dr <= 0:
                    continue
                u = ((PM[e]["Z_real"] / np.sqrt(Dr) - es.m) / es.s)[None, :]
                v = (psi(es, u) if kind != "rank" else es.gauss(u))[:, jsel]
                w = np.sqrt(Dr) / es.s[jsel]
                num = num + w * v[0]; den = den + w ** 2
            zr = num / np.sqrt(den)
        Zr = float(((zr - mu) / sd).max())
        out[name] = {"thr_0.1%": float(thr), "mw50": cross(0.5), "mw90": cross(0.9),
                     "real_Z": Zr, "real_p": float((1 + (Zn >= Zr).sum()) / (1 + len(Zn))),
                     "if_real_P(Z<=observed)": float(np.mean(z_if <= Zr)),
                     "if_real_P(p<0.05)": float(np.mean(z_if > thr05)),
                     "null_tail_ratio_vs_gauss": float(thr / stats.norm.ppf(1 - ALPHA)),
                     "det": det.tolist()}
        if verbose:
            print(f"  {name:28s} thr={thr:5.2f} Mw50={out[name]['mw50']:.3f} Mw90={out[name]['mw90']:.3f} "
                  f"if-real P(p<.05)={out[name]['if_real_P(p<0.05)']:.3f} real p={out[name]['real_p']:.3f}", flush=True)
    return out, mw


def _gauss_sub(es, u, jsel):
    full = np.zeros((len(u), len(es.s)))
    full[:, jsel] = u
    return es.gauss(full)[:, jsel]


SCAN = [("reweighted", "identity", False),
        ("Huber c=1.5", "huber", True, 1.5), ("Huber c=2", "huber", True, 2.0),
        ("Huber c=2.5", "huber", True, 2.5), ("soft clip c=2", "soft", True, 2.0),
        ("rank-Gaussianized", "rank", True)]

if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "uniform_sid0_rms"
    seeds = [int(x) for x in sys.argv[2:]] or [7]
    for sd_ in seeds:
        print(f"{tag}  seed {sd_}  (tau grid)")
        evaluate(tag, sd_, methods=SCAN)
