"""PMF variants on the paper's 90 earthquakes: which parts of the detector help on real data?

Three switches, all 8 combinations:
  common mode   "uniform": fit jointly with the slip over all stations (the PMF so far)
                "far":     subtract the inverse-variance mean of stations > 200 km away
                           (the critics' reference, inside PMF)
  multipath     sidereal filter over the previous 5 days, or none
  weights       "fd":  station noise from 5-minute differences (the PMF so far)
                "rms": each station's typical scatter over 24 h (the paper's and critics' weight)

Same events, null windows, prewhitening procedure (AR(1) fitted per event, then one shared
coefficient) and step correction as the original PMF run.

Usage: python -I realfar.py build | analyze
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import json
import sys
import time

import numpy as np

sys.path.insert(0, REPO_ROOT + "/fastprecursor")
sys.path.insert(0, REPO_ROOT + "/fastprecursor/realdata")
from fastprecursor.core import StackProblem                      # noqa: E402
from fastprecursor.pmf import PMF                                # noqa: E402
from realpipe import (WORK, L, ND, G_SCALE, MU_KM2, SEED, load_events, load_quakes,  # noqa: E402
                      event_grid, local_xy)
from realcme import epicentral_km, FAR_KM                         # noqa: E402

VARIANTS = [(n, sd, w) for n in ("uniform", "far") for sd in (5, 0) for w in ("fd", "rms")]


def tag(v):
    return f"{v[0]}_sid{v[1]}_{v[2]}"


def rms_noise(U, ends, n_max=60, seed=0):
    """Per station and component: median over windows of the RMS about the median of the
    first 24 h (the scatter the paper's weight 1/sj2 measures)."""
    rng = np.random.default_rng(seed)
    if len(ends) > n_max:
        ends = rng.choice(ends, n_max, replace=False)
    out = np.full((len(ends), U.shape[0], 2), np.nan)
    for i, end in enumerate(ends):
        W = U[:, end - L:end - L + ND, :].astype(np.float64)
        ok = ~np.isnan(W).any(axis=(1, 2))
        D = W[ok] - np.median(W[ok], axis=1, keepdims=True)
        out[i, ok] = np.sqrt((D ** 2).mean(axis=1))
    return np.nanmedian(out, axis=0)


def build_one(U, ev, k, end, s, far, v, ar_order, fixed_ar):
    n = U.shape[0]
    prob = StackProblem(U=U, station=np.arange(n), event=np.zeros(n, np.int64),
                        weight=np.zeros((n, 2)), window=L)
    forbidden = [np.arange(end - 2 * 288, end + 90 * 288, 288)]
    return PMF(prob, ev["g"] * G_SCALE, s, xy=local_xy(ev), nuisance=v[0], far=far,
               sidereal_days=v[1], ar_order=ar_order, ar=fixed_ar, forbidden=forbidden,
               n_ar_windows=600, seed=SEED + k)


def stage_build():
    events = load_events()
    quakes = load_quakes()
    t_all = time.perf_counter()
    phis = {tag(v): [] for v in VARIANTS}
    wts = {tag(v): [] for v in VARIANTS}
    noise = {}
    # pass 1: noise color per event and variant
    for k, ev in enumerate(events):
        paper = np.load(f"{WORK}/ev{k:02d}_paper.npz")
        U, t0 = event_grid(ev, correct=True, quakes=quakes)
        end = int(paper["end"])
        s_fd = np.maximum(paper["noise"], 1e-4)
        s_rms = rms_noise(U, paper["cand"] if len(paper["cand"]) else np.array([end]))
        s_rms = np.where(np.isfinite(s_rms), np.maximum(s_rms, 1e-4), s_fd)
        noise[k] = (s_fd, s_rms)
        far = epicentral_km(ev) > FAR_KM
        for v in VARIANTS:
            s = s_fd if v[2] == "fd" else s_rms
            det = build_one(U, ev, k, end, s, far, v, 1, None)
            if len(det.ar) and np.isfinite(det.ar[0]) and det.Dend.max() > 0:
                phis[tag(v)].append(det.ar[0]); wts[tag(v)].append(det.Dend.max())
            del det
        print(f"pass 1 {k:2d} {time.perf_counter() - t_all:5.0f} s", flush=True)
    phi = {t: float(np.average(phis[t], weights=wts[t])) for t in phis}
    print("phi", phi, flush=True)
    # pass 2: scores with one shared template set per variant
    for k, ev in enumerate(events):
        paper = np.load(f"{WORK}/ev{k:02d}_paper.npz")
        U, t0 = event_grid(ev, correct=True, quakes=quakes)
        end = int(paper["end"])
        cand = paper["cand"]
        far = epicentral_km(ev) > FAR_KM
        for v in VARIANTS:
            s = noise[k][0] if v[2] == "fd" else noise[k][1]
            det = build_one(U, ev, k, end, s, far, v, 0, [phi[tag(v)]])
            np.savez(f"{WORK}/ev{k:02d}_pmfv_{tag(v)}.npz",
                     Z=det.Z[0, cand - L, :].copy(), D=det.Dend[0, cand - L].copy(),
                     Z_real=det.Z[0, end - L, :].copy(), D_real=float(det.Dend[0, end - L]),
                     kept=det.kept_share_full[0], H=det.H, taus=det.taus_hours, phi=phi[tag(v)])
            del det
        print(f"pass 2 {k:2d} {time.perf_counter() - t_all:5.0f} s", flush=True)
    json.dump({"phi": phi, "seconds": time.perf_counter() - t_all},
              open(f"{WORK}/pmfv_report.json", "w"), indent=1)
    print("done", flush=True)


def stage_analyze():
    from realanalyze import load, draw, N_NULL, N_CAL, N_TRIAL, ALPHA
    rng = np.random.default_rng(7)
    P, PU, PN = load()
    n_ev = len(P)
    idx_null, idx_cal, idx_tr = draw(P, N_NULL, rng), draw(P, N_CAL, rng), draw(P, N_TRIAL, rng)
    A = np.exp(-(L - 1 - np.arange(L)) / 15.6)
    s_hat = json.load(open(f"{WORK}/real_results_2.json"))["implied_precursor"]["slip_m_on_1km2"]
    mw = np.linspace(4.0, 7.0, 121)
    slip = 10 ** (1.5 * mw + 9.1) / MU_KM2

    def at50(x, y):
        y = np.asarray(y)
        i = np.flatnonzero(y >= 0.5)
        if not len(i):
            return float("inf")
        i = i[0]
        if i == 0:
            return float(x[0])
        return float(x[i - 1] + (0.5 - y[i - 1]) / (y[i] - y[i - 1]) * (x[i] - x[i - 1]))

    out = {}
    check = None
    for v in VARIANTS:
        t = tag(v)
        PM = [np.load(f"{WORK}/ev{k:02d}_pmfv_{t}.npz") for k in range(n_ev)]
        if t == "uniform_sid5_fd":      # must reproduce the original PMF run exactly
            check = max(float(np.abs(PM[e]["Z"] - PU[e]["Z"]).max() / max(np.abs(PU[e]["Z"]).max(), 1e-300))
                        for e in range(n_ev) if len(P[e]["cand"]))

        def block(idx):
            ev = [e for e in range(n_ev) if len(P[e]["cand"])]
            Z = sum(PM[e]["Z"][idx[:, e]] for e in ev)
            D = sum(PM[e]["D"][idx[:, e]] for e in ev)
            with np.errstate(divide="ignore", invalid="ignore"):
                return Z / np.sqrt(D)[:, None], D

        zc, dc = block(idx_cal)
        mu, sd = zc[dc > 0].mean(0), zc[dc > 0].std(0)
        zn, dn = block(idx_null)
        Zn = ((zn - mu) / sd).max(1)
        Zn[dn <= 0] = -np.inf
        thr = np.quantile(Zn[np.isfinite(Zn)], 1 - ALPHA)
        thr05 = np.quantile(Zn[np.isfinite(Zn)], 0.95)
        zr = sum(PM[e]["Z_real"] for e in range(n_ev)) / np.sqrt(sum(PM[e]["D_real"] for e in range(n_ev)))
        Zr = float(((zr - mu) / sd).max())
        zt, dt_ = block(idx_tr)
        hA = PM[0]["H"] @ A

        def zstat(s):
            with np.errstate(divide="ignore", invalid="ignore"):
                z = zt + ((s / G_SCALE) * np.sqrt(dt_))[:, None] * hA[None, :]
                zs = ((z - mu) / sd).max(1)
            zs[dt_ <= 0] = -np.inf
            return zs

        det = [float(np.mean(zstat(s) > thr)) for s in slip]
        z_if = zstat(s_hat)
        out[t] = {
            "common_mode": v[0], "multipath_filter_days": v[1], "weights": v[2],
            "usable_earthquakes": int(sum(PM[e]["D_real"] > 0 for e in range(n_ev))),
            "kept_median": float(np.median([PM[e]["kept"] for e in range(n_ev) if PM[e]["D_real"] > 0])),
            "ar1": float(PM[0]["phi"]),
            "mw_50pct": at50(mw, det),
            "real_Z": Zr, "real_p": float((1 + (Zn >= Zr).sum()) / (1 + N_NULL)),
            "if_real_P(p<0.05)": float(np.mean(z_if > thr05)),
            "if_real_P(Z<=observed)": float(np.mean(z_if <= Zr)),
            "null_rate_at_threshold_on_trials": float(np.mean(zstat(0.0) > thr)),
            "detection": det,
        }
    res = {"check_uniform_sid5_fd_vs_original": check, "mw": mw.tolist(), "variants": out}
    json.dump(res, open(f"{WORK}/pmfv_results.json", "w"), indent=1)
    print("reproduces original PMF run: max rel diff", check)
    cols = ("mw_50pct", "real_p", "if_real_P(p<0.05)", "if_real_P(Z<=observed)", "usable_earthquakes",
            "kept_median", "ar1")
    print(f"{'variant':22s}" + "".join(f"{c[:14]:>16s}" for c in cols))
    for t, r in sorted(out.items(), key=lambda kv: kv[1]["mw_50pct"]):
        print(f"{t:22s}" + "".join(f"{r[c]:16.4f}" for c in cols))


if __name__ == "__main__":
    {"build": stage_build, "analyze": stage_analyze}[sys.argv[1]]()
