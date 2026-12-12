"""Real-data head-to-head on the paper's 90 earthquakes.

Both methods use the same null windows: the paper's scheme (4 random windows per day
through each earthquake's year, away from the earthquake), filtered by the paper's own
rules (75% of stations complete, no foreshock-like step). A null sample picks one window
per earthquake at random, as in the paper's test.

1. Real earthquakes: each method's statistic and p-value.
2. Real noise: how large is the network-wide (common-mode) part?
3. Planted signals: a precursor of known moment (exponential, tau = 1.3 h, on the true
   slip pattern of every earthquake) and fake network-wide motion with the same time
   shape, added to the real records of 20,000 random null samples. Thresholds are each
   method's own 0.1% false-alarm level from separate null samples.
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import json
import sys
from glob import glob

import numpy as np

sys.path.insert(0, REPO_ROOT + "/fastprecursor/realdata")
from realpipe import WORK, L, G_SCALE, MU_KM2  # noqa: E402

ALPHA = 1e-3
N_NULL, N_CAL, N_TRIAL = 200_000, 100_000, 20_000
WD = 22
NSMA = L - WD
N0 = NSMA - 24


def paper_stats(S):
    """r, SNR and rising-point count exactly as in the paper's notebook and make_test_2."""
    S = np.atleast_2d(S)
    c = np.zeros((len(S), L + 1))
    np.cumsum(S, axis=1, out=c[:, 1:])
    sma = (c[:, WD:WD + NSMA] - c[:, :NSMA]) / WD
    last = sma[:, -1]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = last / sma[:, :N0].max(1)
        snr = last / sma[:, :N0].std(1)
    d = np.diff(sma, axis=1) <= 0
    j_last = d.shape[1] - 1 - np.argmax(d[:, ::-1], axis=1)
    n = np.where(d.any(1), NSMA - j_last - 2, NSMA - 1)
    return r, snr, n


def load():
    P = [np.load(f) for f in sorted(glob(f"{WORK}/ev*_paper.npz"))]
    U = [np.load(f) for f in sorted(glob(f"{WORK}/ev*_pmf_uniform.npz"))]
    N = [np.load(f) for f in sorted(glob(f"{WORK}/ev*_pmf_none.npz"))]
    return P, U, N


def draw(P, n, rng):
    """One random kept window per earthquake (earthquakes without any are skipped)."""
    return np.stack([rng.integers(0, max(len(p["cand"]), 1), size=n) for p in P], axis=1)


def paper_sum(P, idx, field):
    out = None
    for e, p in enumerate(P):
        if len(p["cand"]) == 0:
            continue
        x = p[field][idx[:, e]]
        out = x.copy() if out is None else out + x
    return out


def main():
    rng = np.random.default_rng(7)
    P, PU, PN = load()
    n_ev = len(P)
    A = np.exp(-(L - 1 - np.arange(L)) / 15.6)              # tau = 1.3 h, 1 at the last epoch
    res = {"events": n_ev, "series": int(sum(len(p["noise"]) for p in P)),
           "null_windows_per_event_median": int(np.median([len(p["cand"]) for p in P]))}

    # ------------------------------------------------ null samples
    idx_null = draw(P, N_NULL, rng)
    idx_cal = draw(P, N_CAL, rng)
    idx_tr = draw(P, N_TRIAL, rng)

    def paper_null_stats(idx, chunk=20_000):
        rs, ss, ns = [], [], []
        for i in range(0, len(idx), chunk):
            r, s, n = paper_stats(paper_sum(P, idx[i:i + chunk], "S"))
            rs.append(r); ss.append(s); ns.append(n)
        return np.concatenate(rs), np.concatenate(ss), np.concatenate(ns)

    r0, s0, n0 = paper_null_stats(idx_null)
    S_real = sum(p["S_real"] for p in P)
    r_real, s_real, n_real = (x[0] for x in paper_stats(S_real))
    crit_null = (r0 > 1.82) & (n0 >= 23)
    res["paper"] = {
        "real": {"r": float(r_real), "snr": float(s_real), "rising_points": int(n_real)},
        "p_value_paper_criterion": float((1 + crit_null.sum()) / (1 + N_NULL)),
        "p_value_r": float((1 + (r0 >= r_real).sum()) / (1 + N_NULL)),
        "p_value_snr": float((1 + (s0 >= s_real).sum()) / (1 + N_NULL)),
        "null_rate_paper_criterion": float(crit_null.mean()),
    }

    def pmf_block(PM, idx):
        Z = sum(PM[e]["Z"][idx[:, e]] for e in range(n_ev) if len(P[e]["cand"]))
        D = sum(PM[e]["D"][idx[:, e]] for e in range(n_ev) if len(P[e]["cand"]))
        with np.errstate(divide="ignore", invalid="ignore"):
            return Z / np.sqrt(D)[:, None], D

    pmf = {}
    for name, PM in (("PMF", PU), ("PMF, no common-mode term", PN)):
        zc, dc = pmf_block(PM, idx_cal)
        ok = dc > 0
        mu, sd = zc[ok].mean(0), zc[ok].std(0)
        zn, dn = pmf_block(PM, idx_null)
        Zn = ((zn - mu) / sd).max(1)
        Zn[dn <= 0] = -np.inf
        zr = sum(PM[e]["Z_real"] for e in range(n_ev)) / np.sqrt(sum(PM[e]["D_real"] for e in range(n_ev)))
        Zr = ((zr - mu) / sd)
        H = PM[0]["H"]
        taus = PM[0]["taus"]
        zt, dt_ = pmf_block(PM, idx_tr)
        pmf[name] = {"mu": mu, "sd": sd, "null": Zn, "thr": np.quantile(Zn[np.isfinite(Zn)], 1 - ALPHA),
                     "zt": zt, "dt": dt_, "H": H, "PM": PM}
        res[name] = {
            "real": {"Z": float(Zr.max()), "best_tau_hours": float(taus[Zr.argmax()]),
                     "z_per_tau": dict(zip([f"{t:g}h" for t in taus], np.round(Zr, 2).tolist()))},
            "p_value": float((1 + (Zn >= Zr.max()).sum()) / (1 + N_NULL)),
            "prewhitening_ar1": float(PM[0]["phi"]),
            "sensitivity_kept_median": float(np.median([PM[e]["kept"] for e in range(n_ev)])),
        }

    # ------------------------------------------------ network-wide noise in real data
    cm = np.concatenate([p["cm"] for p in P if len(p["cm"])])
    res["common_mode_mm"] = {"median_east": float(np.median(cm[:, 0]) * 1e3),
                             "median_north": float(np.median(cm[:, 1]) * 1e3),
                             "windows": int(len(cm))}

    # ------------------------------------------------ planted signals
    S_tr = paper_sum(P, idx_tr, "S")
    Q_tr = paper_sum(P, idx_tr, "Q")
    d_dir = [p["V_real"] / np.linalg.norm(p["V_real"]) if np.linalg.norm(p["V_real"]) > 0 else np.zeros(2)
             for p in P]
    V_tr = sum((P[e]["V"][idx_tr[:, e]] @ d_dir[e]) for e in range(n_ev) if len(P[e]["cand"]))
    thr_r = np.quantile(r0[np.isfinite(r0)], 1 - ALPHA)
    thr_s = np.quantile(s0[np.isfinite(s0)], 1 - ALPHA)

    def paper_rates(resp):
        r, s, n = paper_stats(S_tr + resp[:, None] * A[None, :])
        return float(np.mean(r > thr_r)), float(np.mean(s > thr_s)), float(np.mean((r > 1.82) & (n >= 23)))

    def pmf_rate(name, numer):
        """numer: per-sample numerator gain per unit A(t), in the method's own units."""
        b = pmf[name]
        with np.errstate(divide="ignore", invalid="ignore"):
            z = b["zt"] + (numer / np.sqrt(b["dt"]))[:, None] * (b["H"] @ A)[None, :]
            zs = ((z - b["mu"]) / b["sd"]).max(1)
        zs[b["dt"] <= 0] = -np.inf
        return float(np.mean(zs > b["thr"]))

    mw = np.linspace(4.0, 7.0, 61)
    slip = 10 ** (1.5 * mw + 9.1) / MU_KM2                  # m of slip on the 1 km^2 patch
    curves = {k: [] for k in ("paper r", "paper SNR", "paper criterion", "PMF", "PMF, no common-mode term")}
    for s in slip:
        a, b_, c = paper_rates(s * Q_tr)
        curves["paper r"].append(a); curves["paper SNR"].append(b_); curves["paper criterion"].append(c)
        for name in ("PMF", "PMF, no common-mode term"):
            curves[name].append(pmf_rate(name, (s / G_SCALE) * pmf[name]["dt"]))
    res["true_precursor"] = {"mw": mw.tolist(), "detection": curves}

    kap_mm = np.geomspace(0.05, 20, 61)
    fa = {k: [] for k in ("paper r", "paper SNR", "paper criterion", "PMF", "PMF, no common-mode term")}
    CM_tr = sum((PN[e]["CM"][idx_tr[:, e]] @ d_dir[e]) for e in range(n_ev) if len(P[e]["cand"]))
    for k in kap_mm * 1e-3:
        a, b_, c = paper_rates(k * V_tr)
        fa["paper r"].append(a); fa["paper SNR"].append(b_); fa["paper criterion"].append(c)
        fa["PMF"].append(pmf_rate("PMF", 0.0 * pmf["PMF"]["dt"]))      # exactly blind
        fa["PMF, no common-mode term"].append(pmf_rate("PMF, no common-mode term", k * CM_tr))
    res["common_mode_artifact"] = {"amplitude_mm": kap_mm.tolist(), "false_alarm": fa}

    def at50(x, y):
        y = np.asarray(y)
        i = np.flatnonzero(y >= 0.5)
        if not len(i):
            return float("inf")
        i = i[0]
        if i == 0:
            return float(x[0])
        f = (0.5 - y[i - 1]) / (y[i] - y[i - 1])
        return float(x[i - 1] + f * (x[i] - x[i - 1]))

    res["mw_for_50pct_detection"] = {k: at50(mw, v) for k, v in curves.items()}
    best_paper = min(res["mw_for_50pct_detection"]["paper r"], res["mw_for_50pct_detection"]["paper SNR"])
    gain_mw = best_paper - res["mw_for_50pct_detection"]["PMF"]
    res["moment_ratio_paper_over_pmf"] = float(10 ** (1.5 * gain_mw))
    res["false_alarm_at_1mm_common_mode"] = {k: float(np.interp(1.0, kap_mm, v)) for k, v in fa.items()}
    # the precursor the paper reports, as a moment magnitude, for scale
    with open(f"{WORK}/real_results.json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("true_precursor", "common_mode_artifact")},
                     indent=1))


if __name__ == "__main__":
    main()
