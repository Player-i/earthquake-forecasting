"""The head-to-head as one call. Run as a cell after setting, in the cell, before exec:
    PERIOD = "dev_2010_2019"      # or "test_1983_1991" for the final test (then ALLOW_TEST = True)
    DELAY = 1 / 24                 # primary: quakes reported at least 1 hour before the forecast moment
    ALLOW_TEST = False
    EXTRA_MODELS = []              # more model objects (name, log_rate, expected[, prepare])
    EXTRA_INPUTS = []              # paths of other models' saved inputs (h2h.save_inputs) for the same period/delay
    TAG = "dryrun"                 # output file tag
Builds forecast v3's B, S, S x G and final blend (2000-2019 fits, parents from 1973; h2h.v3_models), adds the other
models, scores every pair (M6+ and M7+, raw and level-matched, 13-week blocks, 2,000 resamples, seed 1) and writes
.cache/forecast_v4/h2h/h2h_{TAG}_{PERIOD}_{delay}.csv plus the merged inputs (.pkl)."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import os
os.environ["OMP_NUM_THREADS"] = "1"
import sys, time, pickle, importlib
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0, REPO_ROOT + "/forecast_v4/h2h")
import h2h
importlib.reload(h2h)
h2h.v3_paths()
W = os.environ["QUAKE_WORKDIR"]; OUT = f"{W}/.cache/forecast_v4/h2h"
g = {}
exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
ZN = g["ZN"]
BETA = np.array([g["BETA"][z] for z in ZN]); MC = np.array([g["ZMC"][z] for z in ZN])
A = pickle.load(open(f"{W}/.cache/forecast_v3/zone_m40.pkl", "rb"))
for k, v in dict(PERIOD="dev_2010_2019", DELAY=1 / 24, ALLOW_TEST=False, EXTRA_MODELS=[], EXTRA_INPUTS=[], TAG="dryrun").items():
    globals().setdefault(k, v)
t0 = time.time()
with threadpool_limits(1):
    V3M = h2h.v3_models(g, A, ZN, DELAY)
    print(f"v3 models {time.time() - t0:.0f} s", flush=True)
    dname = h2h.V3_DELAYS[round(float(DELAY), 12)]
    stem = f"{OUT}/h2h_{TAG}_{PERIOD}_{dname}"
    RES, INP = h2h.run_h2h(list(V3M.values()) + list(EXTRA_MODELS), PERIOD, DELAY, A, ZN, BETA, MC, out_csv=f"{stem}.csv",
                           allow_test=ALLOW_TEST, extra_inputs=EXTRA_INPUTS, save_path=f"{stem}_inputs.pkl",
                           order=["B", "S", "SxG", "final"] + [m.name for m in EXTRA_MODELS])
print(f"wrote {stem}.csv; total {time.time() - t0:.0f} s")
