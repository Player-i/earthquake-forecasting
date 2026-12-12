"""Richer temporal noise models for the tuned PMF (joint common-mode fit, no multipath
filter, daily-scatter weights), with tau = 1.3 h (the paper's value) added to the grid.

  ar1_shared   AR(1), one coefficient for all earthquakes (as before)
  arP_event    AR(P) fitted to each earthquake's own combined series (P = 1, 6, 24, 48)

Usage: python -I realtemp.py build
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import json
import sys
import time

import numpy as np

sys.path.insert(0, REPO_ROOT + "/fastprecursor")
sys.path.insert(0, REPO_ROOT + "/fastprecursor/realdata")
from fastprecursor.core import StackProblem                       # noqa: E402
from fastprecursor.pmf import PMF                                 # noqa: E402
from realpipe import WORK, L, G_SCALE, SEED, load_events, load_quakes, event_grid, local_xy  # noqa: E402
from realfar import rms_noise                                     # noqa: E402

TAUS = (0.25, 0.5, 1.0, 1.3, 1.5, 2.0, 3.0, 4.0, 6.0)
PHI_SHARED = 0.4546179387317655                  # tuned variant's shared AR(1) (pmfv_report.json)
VARIANTS = {"t_ar1_shared": dict(ar=[PHI_SHARED]), "t_ar1_event": dict(ar_order=1),
            "t_ar6_event": dict(ar_order=6), "t_ar24_event": dict(ar_order=24),
            "t_ar48_event": dict(ar_order=48)}


def stage_build():
    events = load_events()
    quakes = load_quakes()
    t_all = time.perf_counter()
    rep = {}
    for k, ev in enumerate(events):
        paper = np.load(f"{WORK}/ev{k:02d}_paper.npz")
        U, _ = event_grid(ev, correct=True, quakes=quakes)
        end = int(paper["end"])
        cand = paper["cand"]
        s = rms_noise(U, cand if len(cand) else np.array([end]))
        s = np.where(np.isfinite(s), np.maximum(s, 1e-4), np.maximum(paper["noise"], 1e-4))
        n = U.shape[0]
        prob = StackProblem(U=U, station=np.arange(n), event=np.zeros(n, np.int64),
                            weight=np.zeros((n, 2)), window=L)
        forbidden = [np.arange(end - 2 * 288, end + 90 * 288, 288)]
        for tag, kw in VARIANTS.items():
            kw = dict(kw)
            if "ar" in kw:
                kw["ar_order"] = 0
            try:
                det = PMF(prob, ev["g"] * G_SCALE, s, xy=local_xy(ev), nuisance="uniform", sidereal_days=0,
                          taus_hours=TAUS, forbidden=forbidden, n_ar_windows=600, seed=SEED + k, **kw)
                ar = np.asarray(det.ar)
            except (RuntimeError, np.linalg.LinAlgError):
                ar = np.array([np.nan])
            if not np.isfinite(ar).all():          # no usable windows: nothing to score anyway
                det = PMF(prob, ev["g"] * G_SCALE, s, xy=local_xy(ev), nuisance="uniform",
                          sidereal_days=0, taus_hours=TAUS, forbidden=forbidden, ar=[PHI_SHARED],
                          ar_order=0, seed=SEED + k)
            np.savez(f"{WORK}/ev{k:02d}_pmfv_{tag}.npz",
                     Z=det.Z[0, cand - L, :].copy(), D=det.Dend[0, cand - L].copy(),
                     Z_real=det.Z[0, end - L, :].copy(), D_real=float(det.Dend[0, end - L]),
                     kept=det.kept_share_full[0], H=det.H, taus=det.taus_hours, phi=det.ar)
            rep.setdefault(tag, []).append(det.ar.tolist()[:3])
            del det
        print(f"{k:2d} {time.perf_counter() - t_all:5.0f} s", flush=True)
    json.dump(rep, open(f"{WORK}/realtemp_report.json", "w"))
    print("done", flush=True)


if __name__ == "__main__":
    {"build": stage_build}[sys.argv[1]]()
