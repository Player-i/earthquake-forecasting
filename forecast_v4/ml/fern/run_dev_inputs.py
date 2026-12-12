"""FERN's h2h inputs for development (2010-2019, 1-hour delay), plus an information-set check. Run in a fresh
fern-tf kernel after setting RUN_TAG ("dev" or "devstop"), VARIANT ("fern" | "fern_plus") and WEIGHTS in the cell."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../..")) if "__file__" in globals() else _os.getcwd())
import os, sys, time, json
os.environ["OMP_NUM_THREADS"] = "1"
if REPO_ROOT + "/forecast_v4/ml/fern" not in sys.path:
    sys.path.append(REPO_ROOT + "/forecast_v4/ml/fern")
import numpy as np
import fern_core as fc
import fern_h2h as fh
for k, v in dict(RUN_TAG="dev", VARIANT="fern", WEIGHTS="weights_best.npz", DELAY=1 / 24, NAME=None).items():
    globals().setdefault(k, v)
t0 = time.time()
path = fh.build_period_inputs(RUN_TAG, "dev_2010_2019", DELAY, variant=VARIANT, weights=WEIGHTS, name=NAME)
inp = fh.h2h.load_inputs(path)
nm = list(inp.models)[0]
m = inp.models[nm]
print(f"{nm}: M>=mc expected {m['E'].sum():.1f} (MC sd {np.sqrt(m['V'].sum()):.2f}); "
      f"M6+ expected {(np.exp(-inp.beta * (6 - inp.mc))[:, None] * m['E']).sum():.1f} vs {int((inp.targets.mag >= 5.95).sum())} observed")

# ---- information-set check: rates at 40 targets with every quake at or after (t - delay) removed from the catalogs
fx = fc.Forecaster(f"{fh.RUNS}/{RUN_TAG}_{VARIANT}", weights=WEIGHTS)
tg = inp.targets
rng = np.random.RandomState(1)
pick = rng.choice(len(tg), size=min(40, len(tg)), replace=False)
diffs = []
for i in pick:
    r = tg.iloc[i]
    zn = fx.zone(r.zname)
    keep_fe, keep_tg = dict(zn.fe), dict(zn.tg)
    cut = fc.EPOCH_1990_S + (r.t - DELAY) * fc.DAY_S
    kf = zn.fe["ts"] < cut
    zn.fe = {k: v[kf] for k, v in keep_fe.items()}
    kt = zn.tg["t"] < r.t - DELAY
    zn.tg = {k: v[kt] for k, v in keep_tg.items()}
    a = fx.log_rate(r.zname, [r.t], [r.la], [r.lo], DELAY)[0]
    zn.fe, zn.tg = keep_fe, keep_tg
    diffs.append(abs(a - m["logr"][i]))
print(f"information-set check: max |ln rate difference| with the catalog cut at t - delay = {max(diffs):.2e} over {len(pick)} targets")
print(f"total {time.time() - t0:.0f} s")
