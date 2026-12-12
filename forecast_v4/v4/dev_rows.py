"""v4 development, step 1a (run as a cell: set FAMILY = "be" or "nandan", then exec this file).
Bases from forecast_v4/be fitted on 2000-2009 (parents: every ComCat quake from 1973, as be_model's default),
wrapped as corr bases for the 1-hour delay (v4lib.BEBase); targets = zone_m40 quakes at or above completeness.
Rows as corr's development (forecast_v4/corr/dev_build.py): controls drawn from the base's own intensity, r = 4.8
per expected quake, training 2000-2009 (seed 2000 + zone index), evaluation 2010-2019 (seed 3000 + zone index),
the baseline feature set only (groups=()). Also a sampler check (controls / r against the base's exact expected
count, per zone and window).
Writes .cache/forecast_v4/v4/dev_{FAMILY}_train.pkl, dev_{FAMILY}_eval.pkl, dev_{FAMILY}_sampler.csv."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import os
os.environ["OMP_NUM_THREADS"] = "1"
import sys, time
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0, REPO_ROOT + "/forecast_v4/v4")
import v4lib as v4
import corr as cr

FAMILY = globals().get("FAMILY", "be")
R_CTL = float(globals().get("R_CTL", 4.8))
SEED_TR, SEED_EV = int(globals().get("SEED_TR", 2000)), int(globals().get("SEED_EV", 3000))
TAG = globals().get("TAG", "")
t0 = time.time()
with threadpool_limits(1):
    C = v4.load_common()
    g, A, ZN = C["g"], C["A"], C["ZN"]
    BEM = v4.be_models(g, A, FAMILY, "2000_2009")
    BASES = {z: v4.BEBase(BEM[z], v4.DL, g["BETA"][z]) for z in ZN}
    TG = {z: v4.targets_A(A, z, g["ZMC"][z]) for z in ZN}
    print(f"[{FAMILY}] models and catalogues {time.time()-t0:.0f} s; parent sets per zone: "
          f"median {np.median([len(BASES[z].parents()) for z in ZN]):.0f}", flush=True)

    def logz(zi, z, n):
        if zi % 10 == 0:
            print(f"  zone {zi} {z}: {n} rows, {time.time()-t0:.0f} s", flush=True)

    out = {}
    for lab, (T1, T2, seed) in dict(train=(v4.FIT1, v4.FIT2, SEED_TR), eval=(v4.EV1, v4.EV2, SEED_EV)).items():
        D, CT = cr.build_rows(BASES, TG, T1, T2, v4.DL, R_CTL, seed, C["CATS"], C["SLAB"], C["GA"], groups=(), zones=ZN, log=logz)
        D.to_pickle(f"{v4.OUT}/dev_{FAMILY}{TAG}_{lab}.pkl")
        out[lab] = (D, CT)
        print(f"[{FAMILY}] {lab} rows {len(D)} ({int(D.is_target.sum())} M5+ targets, "
              f"{int((D.is_target & (D.mag >= 5.95)).sum())} M6+), {time.time()-t0:.0f} s", flush=True)

# sampler check: per zone and window, controls / r against the exact expected count; and placement losses
rows = []
for lab, (T1, T2, _) in dict(train=(v4.FIT1, v4.FIT2, 0), eval=(v4.EV1, v4.EV2, 0)).items():
    D, CT = out[lab]
    for zi, z in enumerate(ZN):
        E = float(np.diff(BASES[z].comp_bounds(np.array([T1, T2]), v4.DL))[0])
        n = int(((D.zone == zi) & ~D.is_target).sum())
        rows.append(dict(window=lab, zone=z, E_exact=E, Lam_sampler=CT[z]["Lam"], n_ctl=n, n_req=CT[z]["n_req"],
                         ctl_over_r=n / R_CTL, ratio=(n / R_CTL) / E if E > 0 else np.nan))
CHK = pd.DataFrame(rows)
CHK.to_csv(f"{v4.OUT}/dev_{FAMILY}{TAG}_sampler.csv", index=False)
for lab, c in CHK.groupby("window"):
    print(f"[{FAMILY}] {lab}: sum controls/r {c.ctl_over_r.sum():.1f} vs exact {c.E_exact.sum():.1f} "
          f"(ratio {c.ctl_over_r.sum() / c.E_exact.sum():.4f}); max |Lam_sampler/E - 1| "
          f"{np.max(np.abs(c.Lam_sampler / c.E_exact - 1)):.2e}; controls lost {int((c.n_req - c.n_ctl).sum())}")
print(f"[{FAMILY}] done {time.time()-t0:.0f} s")
