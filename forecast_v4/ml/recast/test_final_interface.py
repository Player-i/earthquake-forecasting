"""Interface check of the final RECAST (recast_final.py): builds both harness objects with final B's zone models
(h2h.etas_final, parents from 1973) on one 13-week window inside 2019 (development data; the final model was
trained on it, so no score is computed or meaningful), checks that the inputs are finite and saves/merges them,
and checks that build_inputs refuses a test period. Run as a cell after train_final.py."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../..")) if "__file__" in globals() else _os.getcwd())
import os, sys, time, pickle, importlib
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, torch
torch.set_num_threads(1)
from threadpoolctl import threadpool_limits
_lim = threadpool_limits(1)
for p in [REPO_ROOT + "/forecast_v4/ml/recast", REPO_ROOT + "/forecast_v4/h2h"]:
    if p not in sys.path:
        sys.path.insert(0, p)
import recast_lib as rl
importlib.reload(rl)
import recast_final as rf
importlib.reload(rf)
import h2h
W = os.environ["QUAKE_WORKDIR"]
g = {}
exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
A = pickle.load(open(f"{W}/.cache/forecast_v3/zone_m40.pkl", "rb"))
t0 = time.time()
zms = rf.final_zone_models(g, A)
print(f"final B zone models {time.time() - t0:.0f} s", flush=True)
win = (10868.0, 10959.0)
path = f"{rl.CACHE}/interface_check_2019q4_inputs.pkl"
inp = rf.save_period_inputs(win, rl.DL, path, g=g, A=A, zms=zms)
for nm, m in inp.models.items():
    print(nm, "targets", m["logr"].size, "finite", bool(np.isfinite(m["logr"]).all()), "E total", round(float(m["E"].sum()), 1),
          "V given", m["V"] is not None)
back = h2h.load_inputs(path)
print("reloaded models:", list(back.models), "targets", len(back.targets), f"{time.time() - t0:.0f} s")
try:
    rf.save_period_inputs("test_1992_1999", rl.DL, f"{rl.CACHE}/should_not_exist.pkl", g=g, A=A, zms=zms)
    print("ERROR: a test period was not refused")
except PermissionError as e:
    print("test period refused as expected:", str(e)[:80])
