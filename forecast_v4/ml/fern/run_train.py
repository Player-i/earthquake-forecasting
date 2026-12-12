"""Train one FERN variant. Run in a fresh kernel of the fern-tf environment after setting, in the cell:
    VARIANT = "fern" | "fern_plus"; TRAIN = ("2000-01-01", "2008-01-01"); VALID = ("2008-01-01", "2010-01-01")
    TAG = "dev"; CFG_OVERRIDES = {}; OBJECTIVE = "standard" (the notebook's next-target loss) | "delayed" (DelayExamples)
Writes {CACHE}/runs/{TAG}_{VARIANT}/ (config.json, scalers.npz, history.json, weights_best.npz, weights_last.npz, train.log)."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../..")) if "__file__" in globals() else _os.getcwd())
import os, sys, time, json
os.environ["OMP_NUM_THREADS"] = "1"
if REPO_ROOT + "/forecast_v4/ml/fern" not in sys.path:
    sys.path.append(REPO_ROOT + "/forecast_v4/ml/fern")
import numpy as np
import fern_core as fc
for k, v in dict(VARIANT="fern", TRAIN=("2000-01-01", "2008-01-01"), VALID=("2008-01-01", "2010-01-01"), TAG="dev",
                 CFG_OVERRIDES={}, MAX_EPOCHS=None, OBJECTIVE="standard", DELAY=1 / 24).items():
    globals().setdefault(k, v)
cfg = dict(fc.BASE_CFG); cfg.update(CFG_OVERRIDES)
out_dir = f"{fc.CACHE}/runs/{TAG}_{VARIANT}"
os.makedirs(out_dir, exist_ok=True)
logf = open(f"{out_dir}/train.log", "a")


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True); logf.write(line + "\n"); logf.flush()


t0 = time.time()
log(f"start {VARIANT} ({OBJECTIVE}) train {TRAIN} valid {VALID} cfg {json.dumps(cfg)}")
if OBJECTIVE == "delayed":
    model, hist = fc.train_run_delay(VARIANT, fc.td(TRAIN[0]), fc.td(TRAIN[1]), fc.td(VALID[0]) if VALID else None,
                                     fc.td(VALID[1]) if VALID else None, cfg, out_dir, delay=DELAY, log=log, max_epochs=MAX_EPOCHS)
else:
    model, hist = fc.train_run(VARIANT, fc.td(TRAIN[0]), fc.td(TRAIN[1]), fc.td(VALID[0]) if VALID else None,
                               fc.td(VALID[1]) if VALID else None, cfg, out_dir, log=log, max_epochs=MAX_EPOCHS)
best = min(hist, key=lambda r: r["valid_loss"]) if VALID else hist[-1]
log(f"done in {time.time() - t0:.0f} s; best epoch {best['epoch']} valid loss {best['valid_loss']:.2f}")
