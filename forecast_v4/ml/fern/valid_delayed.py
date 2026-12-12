"""Delayed-information validation loss (2008-2009, 1-hour delay; the objective the harness scores) of trained runs,
on the same validation examples as train_run_delay. Run in a fresh fern-tf kernel after setting RUNS_TO_CHECK
(list of (run_dir_name, weights_file)) in the cell. Prints the loss per validation target for each run."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../..")) if "__file__" in globals() else _os.getcwd())
import os, sys, json
os.environ["OMP_NUM_THREADS"] = "1"
if REPO_ROOT + "/forecast_v4/ml/fern" not in sys.path:
    sys.path.append(REPO_ROOT + "/forecast_v4/ml/fern")
import numpy as np
import fern_core as fc
for k, v in dict(RUNS_TO_CHECK=[], VA=("2008-01-01", "2010-01-01"), DELAY=1 / 24).items():
    globals().setdefault(k, v)
out = []
for rname, wfile in RUNS_TO_CHECK:
    fx = fc.Forecaster(f"{fc.CACHE}/runs/{rname}", weights=wfile)
    cfg = fx.cfg
    vx = fc.DelayExamples(fx.zones, fc.td(VA[0]), fc.td(VA[1]), cfg, DELAY, seed=cfg["seed"] + 1)
    varr = vx.arrays(vx.sample(cfg["p_val"], np.random.RandomState(12345)), cfg["p_val"])
    vzone = vx.h_zone[varr["ti"]].astype(np.float64)
    _, _, ev = fc.make_delay_fns(fx.model, fx.order, cfg["side_deg"] ** 2)
    vl = 0.0
    for a in range(0, varr["ti"].size, 4096):
        vl += float(ev(*fc.delay_batch(varr, np.arange(a, min(varr["ti"].size, a + 4096)), vx.tables, vzone)))
    comp = float(np.sum(varr["w"][:, 0] > 0))
    out.append(dict(run=rname, weights=wfile, delayed_valid_loss=vl, per_target=vl / vx.n_events, n_targets=vx.n_events))
    print(f"{rname}/{wfile}: delayed validation loss {vl:.1f} = {vl / vx.n_events:.4f} per target ({vx.n_events} targets)", flush=True)
json.dump(out, open(f"{fc.CACHE}/valid_delayed_{len(out)}runs.json", "w"), indent=1)
