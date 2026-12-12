"""Follow-up on the real 90 earthquakes.

1. How big a precursor does the paper's real stack imply (fit of exp(t / 1.3 h) plus a
   constant, in the paper's own slip units)?
2. If a precursor that big were real, how often would each method detect it? (Planted
   into real records of random null samples, as in realanalyze.py.)
3. Where does the paper's signal come from: the earthquakes the new detector can use
   (at least two stations, so network-wide noise can be separated) or the others?
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import json
import sys

import numpy as np

sys.path.insert(0, REPO_ROOT + "/fastprecursor/realdata")
from realanalyze import (load, draw, paper_sum, paper_stats, L, N_NULL, N_CAL, N_TRIAL,  # noqa: E402
                         ALPHA)
from realpipe import G_SCALE, MU_KM2  # noqa: E402


def main():
    rng = np.random.default_rng(7)
    P, PU, PN = load()
    n_ev = len(P)
    idx_null, idx_cal, idx_tr = draw(P, N_NULL, rng), draw(P, N_CAL, rng), draw(P, N_TRIAL, rng)
    A = np.exp(-(L - 1 - np.arange(L)) / 15.6)
    out = {}

    # 1. implied precursor
    S_real = sum(p["S_real"] for p in P)
    Sg = sum(p["Q_real"] for p in P)
    X = np.stack([np.ones(L), Sg * A], axis=1)
    c, s_hat = np.linalg.lstsq(X, S_real, rcond=None)[0]
    mw_hat = (np.log10(s_hat * MU_KM2) - 9.1) / 1.5
    out["implied_precursor"] = {"slip_m_on_1km2": float(s_hat), "Mw": float(mw_hat)}

    # 2. detection of a precursor of that size, planted in real records
    r0, s0, n0 = [], [], []
    for i in range(0, N_NULL, 20_000):
        r, s, n = paper_stats(paper_sum(P, idx_null[i:i + 20_000], "S"))
        r0.append(r); s0.append(s); n0.append(n)
    r0, s0, n0 = map(np.concatenate, (r0, s0, n0))
    _, snr_real, _ = paper_stats(S_real)
    S_tr = paper_sum(P, idx_tr, "S")
    Q_tr = paper_sum(P, idx_tr, "Q")
    r, snr, n = paper_stats(S_tr + (s_hat * Q_tr)[:, None] * A[None, :])
    out["paper_if_real"] = {
        "P(SNR >= observed)": float(np.mean(snr >= snr_real[0])),
        "P(detected at p<0.05, SNR)": float(np.mean(snr > np.quantile(s0, 0.95))),
        "P(detected at p<0.001, SNR)": float(np.mean(snr > np.quantile(s0, 1 - ALPHA))),
    }

    def block(PM, idx, use=None):
        ev = [e for e in range(n_ev) if len(P[e]["cand"]) and (use is None or use[e])]
        Z = sum(PM[e]["Z"][idx[:, e]] for e in ev)
        D = sum(PM[e]["D"][idx[:, e]] for e in ev)
        with np.errstate(divide="ignore", invalid="ignore"):
            return Z / np.sqrt(D)[:, None], D

    for name, PM in (("PMF", PU), ("PMF, no common-mode term", PN)):
        zc, dc = block(PM, idx_cal)
        mu, sd = zc[dc > 0].mean(0), zc[dc > 0].std(0)
        zn, dn = block(PM, idx_null)
        Zn = ((zn - mu) / sd).max(1)
        zr = sum(PM[e]["Z_real"] for e in range(n_ev)) / np.sqrt(sum(PM[e]["D_real"] for e in range(n_ev)))
        Z_obs = float(((zr - mu) / sd).max())
        zt, dt_ = block(PM, idx_tr)
        H = PM[0]["H"]
        with np.errstate(divide="ignore", invalid="ignore"):
            z = zt + ((s_hat / G_SCALE) * np.sqrt(dt_))[:, None] * (H @ A)[None, :]
        Zt = ((z - mu) / sd).max(1)
        out[name + " if real"] = {
            "observed_Z": Z_obs,
            "P(Z <= observed)": float(np.mean(Zt <= Z_obs)),
            "P(detected at p<0.05)": float(np.mean(Zt > np.quantile(Zn, 0.95))),
            "P(detected at p<0.001)": float(np.mean(Zt > np.quantile(Zn, 1 - ALPHA))),
            "median_Z": float(np.median(Zt)),
        }

    # 3. the paper's signal split by whether the new detector can use the earthquake
    usable = np.array([PU[e]["D_real"] > 0 for e in range(n_ev)])
    for label, use in (("earthquakes PMF can use", usable), ("earthquakes PMF cannot use", ~usable)):
        ev = [e for e in range(n_ev) if use[e]]
        S = sum(P[e]["S_real"] for e in ev)
        r, snr, n = paper_stats(S)
        sub = [e for e in ev if len(P[e]["cand"])]
        Sn = []
        for i in range(0, N_NULL, 20_000):
            Sn.append(paper_stats(sum(P[e]["S"][idx_null[i:i + 20_000, e]] for e in sub))[1])
        Sn = np.concatenate(Sn)
        out["paper on " + label] = {
            "events": int(use.sum()),
            "stations": int(sum(len(P[e]["noise"]) for e in ev)),
            "share_of_paper_weight": float(sum(P[e]["Q_real"] for e in ev) / Sg),
            "snr": float(snr[0]), "r": float(r[0]), "rising_points": int(n[0]),
            "p_value_snr": float((1 + (Sn >= snr[0]).sum()) / (1 + len(Sn))),
        }
    out["single_station_events_among_unusable"] = int(sum(len(P[e]["noise"]) == 1 for e in range(n_ev)
                                                          if not usable[e]))
    json.dump(out, open(REPO_ROOT + "/fastprecursor/realdata/work/real_results_2.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
