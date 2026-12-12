"""Recheck the best variants against the critics' filter on fresh null/trial samples (new
seeds), so picking the best of 8 on one sample set cannot flatter the winner. Also the
single-earthquake limit for Tohoku with the tuned detector."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import json
import sys

import numpy as np

sys.path.insert(0, REPO_ROOT + "/fastprecursor/realdata")
from realanalyze import load, draw, paper_stats, N_NULL, N_CAL, N_TRIAL, ALPHA   # noqa: E402
from realpipe import WORK, L, G_SCALE, MU_KM2, load_events                     # noqa: E402

P, PU, PN = load()
n_ev = len(P)
A = np.exp(-(L - 1 - np.arange(L)) / 15.6)
mw = np.linspace(5.8, 7.0, 121)
slip = 10 ** (1.5 * mw + 9.1) / MU_KM2
C = [np.load(f"{WORK}/ev{k:02d}_cme.npz") for k in range(n_ev)]
use_c = [e for e in range(n_ev) if C[e]["n_far"] >= 3 and len(C[e]["S"])]


def at50(y, level=0.5):
    y = np.asarray(y)
    i = np.flatnonzero(y >= level)[0]
    return float(mw[i - 1] + (level - y[i - 1]) / (y[i] - y[i - 1]) * (mw[i] - mw[i - 1]))


def both(y):
    return [round(at50(y, 0.5), 4), round(at50(y, 0.9), 4)]


out = {}
for seed in (7, 8, 9):
    rng = np.random.default_rng(seed)
    idx_null, idx_cal, idx_tr = draw(P, N_NULL, rng), draw(P, N_CAL, rng), draw(P, N_TRIAL, rng)
    row = {}
    # critics' filter, SNR statistic
    s0 = np.concatenate([paper_stats(sum(C[e]["S"][idx_null[i:i + 20000, e]] for e in use_c))[1]
                         for i in range(0, N_NULL, 20000)])
    thr = np.quantile(s0[np.isfinite(s0)], 1 - ALPHA)
    S_tr = sum(C[e]["S"][idx_tr[:, e]] for e in use_c)
    Q_tr = sum(C[e]["Qc"][idx_tr[:, e]] for e in use_c)
    row["critics' filter"] = both([np.mean(paper_stats(S_tr + (s * Q_tr)[:, None] * A[None])[1] > thr)
                                   for s in slip])
    for t in ("uniform_sid0_rms", "far_sid0_rms", "uniform_sid5_fd"):
        PM = [np.load(f"{WORK}/ev{k:02d}_pmfv_{t}.npz") for k in range(n_ev)]
        ev = [e for e in range(n_ev) if len(P[e]["cand"])]

        def block(idx):
            Z = sum(PM[e]["Z"][idx[:, e]] for e in ev)
            D = sum(PM[e]["D"][idx[:, e]] for e in ev)
            with np.errstate(divide="ignore", invalid="ignore"):
                return Z / np.sqrt(D)[:, None], D
        zc, dc = block(idx_cal)
        mu, sd = zc[dc > 0].mean(0), zc[dc > 0].std(0)
        zn, dn = block(idx_null)
        Zn = ((zn - mu) / sd).max(1)
        thr = np.quantile(Zn[(dn > 0)], 1 - ALPHA)
        zt, dt_ = block(idx_tr)
        hA = PM[0]["H"] @ A
        det = []
        for s in slip:
            with np.errstate(divide="ignore", invalid="ignore"):
                zs = (((zt + ((s / G_SCALE) * np.sqrt(dt_))[:, None] * hA[None]) - mu) / sd).max(1)
            zs[dt_ <= 0] = -np.inf
            det.append(np.mean(zs > thr))
        row[t] = both(det)
    out[f"seed {seed}"] = row
    print(seed, "Mw at 50% and 90% detection:", row, flush=True)

# single earthquake: tau = 1.5 h, 3 sigma of the earthquake's own null
events = load_events()
single = {}
for t in ("uniform_sid5_fd", "uniform_sid0_rms"):
    PM = [np.load(f"{WORK}/ev{k:02d}_pmfv_{t}.npz") for k in range(n_ev)]
    j = int(np.argmin(np.abs(PM[0]["taus"] - 1.5)))
    h = (PM[0]["H"] @ A)[j]
    lim = {}
    for e in range(n_ev):
        pm = PM[e]
        ok = pm["D"] > 0
        if pm["D_real"] <= 0 or ok.sum() < 30:
            continue
        z = pm["Z"][ok, j] / np.sqrt(pm["D"][ok])
        s3 = 3 * z.std() * G_SCALE / (np.sqrt(pm["D_real"]) * h)
        lim[events[e]["name"]] = float((np.log10(s3 * MU_KM2) - 9.1) / 1.5)
    v = np.array(list(lim.values()))
    single[t] = {"earthquakes": len(lim), "tohoku": next(x for k, x in lim.items() if k.startswith("20110311")),
                 "best": [min(lim, key=lim.get), float(v.min())], "median": float(np.median(v))}
out["single_earthquake_3sigma"] = single
print(json.dumps(single, indent=1))
json.dump(out, open(f"{WORK}/recheck_results.json", "w"), indent=1)
