"""Add the 2024 Mw 7.5 Noto earthquake to the test, processed exactly like the paper's 90
(NGL IGS14 5-minute data, 28 stations within 131 km that carry its information; null
windows 4 a day through the earthquake's year away from it; the paper's 75% and offset
filters; M6+ steps removed; tuned PMF). Templates: Okada point source at the USGS
hypocenter with the USGS W-phase mechanism, scaled by 1 / 1.18 to the paper's template
scale (median ratio over the 90 earthquakes).

Writes the 90 earthquakes plus Noto (as ev90) into work_noto/ for the combined analysis.

Usage: python -I noto.py build
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import datetime as dt
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, REPO_ROOT + "/fastprecursor")
sys.path.insert(0, REPO_ROOT + "/fastprecursor/realdata")
from fastprecursor.core import StackProblem                                  # noqa: E402
from fastprecursor.pmf import PMF                                            # noqa: E402
from realpipe import (WORK, CACHE, L, G_SCALE, SEED, J2000, parse_zip, event_grid, end_index,  # noqa: E402
                      paper_stacks, has_offset, robust_noise, common_mode_level, local_xy, load_quakes)
from realfar import rms_noise                                                # noqa: E402
from newdata import templates                                                # noqa: E402

KN = REPO_ROOT + "/data/kenv_new"
OUT = REPO_ROOT + "/fastprecursor/realdata/work_noto"
PHI = 0.4546179387317655
SCALE = 1.0 / 1.18


def noto_event():
    codes = [c.strip() for c in open(f"{KN}/noto_stations.txt") if c.strip()]
    pos = {}
    for line in open(REPO_ROOT + "/data/new/llh.out"):
        p = line.split()
        if len(p) >= 3:
            pos[p[0]] = (float(p[1]), (float(p[2]) + 180) % 360 - 180)
    lat = np.array([pos[c][0] for c in codes]); lon = np.array([pos[c][1] for c in codes])
    lat0, lon0, depth, mech = 37.4874, 137.271, 10.0, (49.23, 41.32, 102.5)
    g = templates(lat0, lon0, depth, mech, lat, lon) * SCALE
    return {"name": "20240101T07:10:09_MW_7.5", "dir": None, "time": dt.datetime(2024, 1, 1, 7, 10, 9),
            "mw": 7.5, "lat": lat0, "lon": lon0, "depth": depth, "codes": np.array(codes),
            "lonlat": np.stack([lon, lat], 1), "g": g}


def quakes():
    q = load_quakes()
    df = pd.read_csv(REPO_ROOT + "/data/new/m6_noto_2023_2024.csv")
    t = pd.to_datetime(df["time"]).dt.tz_localize(None)
    q += [(tt.to_pydatetime(), la, lo, m) for tt, la, lo, m in
          zip(t, df["latitude"], df["longitude"], df["mag"])]
    return q


def candidates(ev, t0, rng):
    """4 windows a day through the earthquake's year, none ending from 2 days before the
    earthquake to 90 days after it (computed on dates, so early-January events are right)."""
    y = ev["time"].year
    lo, hi = ev["time"] - dt.timedelta(days=2), ev["time"] + dt.timedelta(days=90)
    ends = []
    for i in range(8, 366):
        for j in range(0, 24, 6):
            t = dt.datetime(y, 1, 1) + dt.timedelta(days=i - 1, hours=rng.uniform(0, 6) + j)
            if lo <= t <= hi:
                continue
            ends.append(end_index(t, t0))
    return np.array(ends, dtype=np.int64)


def build():
    os.makedirs(OUT, exist_ok=True)
    for f in sorted(os.listdir(KN)):
        if f.endswith(".kenv.zip"):
            out = f"{CACHE}/{f[:-9]}.npy"
            if not os.path.exists(out):
                np.save(out, parse_zip(f"{KN}/{f}"))
    ev = noto_event()
    rng = np.random.default_rng(SEED + 90)
    U, t0 = event_grid(ev, correct=True, quakes=quakes())
    end = end_index(ev["time"], t0)
    cand = candidates(ev, t0, rng)
    S_real, S0_real, Q_real, V_real, n_real = paper_stacks(U, ev["g"], [end])
    S, S0, Q, V, npres = paper_stacks(U, ev["g"], cand)
    keep = (npres >= 0.75 * len(ev["codes"])) & np.array([not has_offset(s0) for s0 in S0])
    complete_real = int(n_real[0])
    np.savez(f"{OUT}/ev90_paper.npz", cand=cand[keep], S=S[keep], Q=Q[keep], V=V[keep], npres=npres[keep],
             S_real=S_real[0], Q_real=Q_real[0], V_real=V_real[0], end=end, t0=t0,
             noise=robust_noise(U), cm=common_mode_level(U, cand[keep], rng))
    s = rms_noise(U, cand[keep])
    s = np.where(np.isfinite(s), np.maximum(s, 1e-4), np.maximum(robust_noise(U), 1e-4))
    n = U.shape[0]
    prob = StackProblem(U=U, station=np.arange(n), event=np.zeros(n, np.int64),
                        weight=np.zeros((n, 2)), window=L)
    det = PMF(prob, ev["g"] * G_SCALE, s, xy=local_xy(ev), nuisance="uniform", sidereal_days=0,
              ar=[PHI], ar_order=0, forbidden=[np.arange(end - 2 * 288, end + 90 * 288, 288)], seed=SEED + 90)
    c = cand[keep]
    np.savez(f"{OUT}/ev90_pmfv_uniform_sid0_rms.npz", Z=det.Z[0, c - L, :].copy(), D=det.Dend[0, c - L].copy(),
             Z_real=det.Z[0, end - L, :].copy(), D_real=float(det.Dend[0, end - L]),
             kept=det.kept_share_full[0], H=det.H, taus=det.taus_hours, phi=det.ar)
    # the 90 earthquakes, unchanged
    for k in range(90):
        for kind in ("paper", "pmfv_uniform_sid0_rms"):
            src = f"{WORK}/ev{k:02d}_{kind}.npz"
            dst = f"{OUT}/ev{k:02d}_{kind}.npz"
            if not os.path.exists(dst):
                os.symlink(src, dst)
    for f in ("real_results_2.json",):
        shutil.copy(f"{WORK}/{f}", f"{OUT}/{f}")
    # how Noto compares
    V90 = [np.load(f"{WORK}/ev{k:02d}_pmfv_uniform_sid0_rms.npz") for k in range(90)]
    D90 = np.array([float(np.median(v["D"][v["D"] > 0])) if (v["D"] > 0).any() else 0.0 for v in V90])
    Dn = det.Dend[0, c - L]
    info = (ev["g"] ** 2 / s ** 2).sum(1)
    rep = {"stations": int(n), "complete_in_real_window": complete_real,
           "null_windows": {"candidates": int(len(cand)), "kept": int(keep.sum())},
           "median_D_noto": float(np.median(Dn[Dn > 0])) if (Dn > 0).any() else 0.0,
           "median_D_sum_90": float(D90.sum()), "median_D_kaikoura": float(D90[69]),
           "D_real_noto": float(det.Dend[0, end - L]),
           "share_of_noto_info_nearest_station": float(info.max() / info.sum()),
           "nearest_station": str(ev["codes"][int(np.argmax(info))]),
           "noise_rms_mm_nearest": (s[int(np.argmax(info))] * 1e3).round(2).tolist(),
           "noise_rms_mm_median": (np.median(s, 0) * 1e3).round(2).tolist()}
    json.dump(rep, open(f"{OUT}/noto_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    {"build": build}[sys.argv[1]]()
