"""Final training of RECAST for the test periods: one shared model on 2000-2019 (no test-period data is read
for training or validation; nothing is scored).

Sequences: ComCat M >= mc - 0.05 quakes of each zone (zone_m40, the catalog and parents of the final tests),
history from 1990-01-01 as in development (10 years of history before the first NLL day), mark m - mc.
Split (the authors' time split, 70/30 as in development): training NLL on [2000-01-01, 2014-01-01),
validation NLL on [2014-01-01, 2020-01-01). Learning rate and seed: the development choice (dev_selected.json).
Writes final.ckpt, final_state.pt, final.json (config, hyperparameters, training record), final_history.csv.
Run as a cell: exec(open(REPO_ROOT + "/forecast_v4/ml/recast/train_final.py").read())."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../..")) if "__file__" in globals() else _os.getcwd())
import os, sys, json, shutil, pickle, importlib
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd, torch
torch.set_num_threads(1)
from threadpoolctl import threadpool_limits
_lim = threadpool_limits(1)
sys.path.insert(0, REPO_ROOT + "/forecast_v4/ml/recast")
import recast_lib as rl
importlib.reload(rl)
W = os.environ["QUAKE_WORKDIR"]
OUT = rl.CACHE
g = {}
exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
ZN = g["ZN"]
A = pickle.load(open(f"{W}/.cache/forecast_v3/zone_m40.pkl", "rb"))
T_H0, T_TR0, T_VA0, T_VA1 = 0.0, rl.td("2000-01-01"), rl.td("2014-01-01"), rl.td("2020-01-01")
cats = []
for z in ZN:
    t, m = rl.events_m40(A, g, z)
    k = t < T_VA1                         # nothing from 2020 on is used
    cats.append((t[k], m[k]))
mcs = [g["ZMC"][z] for z in ZN]
tr, va = rl.split_sequences(cats, mcs, T_H0, T_TR0, T_VA0, T_VA1)
print(f"train NLL events {sum(s.num_nll_events for s in tr)}, val NLL events {sum(s.num_nll_events for s in va)}; "
      f"max lengths {max(len(s) for s in tr)}, {max(len(s) for s in va)}", flush=True)
SEL = json.load(open(f"{OUT}/dev_selected.json"))
DEVI = json.load(open(f"{OUT}/{SEL['selected']}.json"))
tag = "final"
ck = f"{OUT}/ckpt_{tag}"
shutil.rmtree(ck, ignore_errors=True)
model, info, hist = rl.train_recast(tr, va, ck, seed=DEVI["seed"], learning_rate=DEVI["learning_rate"])
shutil.copyfile(info["best_path"], f"{OUT}/{tag}.ckpt")
torch.save(model.state_dict(), f"{OUT}/{tag}_state.pt")
hist.to_csv(f"{OUT}/{tag}_history.csv", index=False)
info.update(tag=tag, ckpt=f"{OUT}/{tag}.ckpt", state=f"{OUT}/{tag}_state.pt", hparams=dict(model.hparams),
            train_window=[T_TR0, T_VA0], val_window=[T_VA0, T_VA1], history_start=T_H0,
            catalog="zone_m40, M >= mc - 0.05", dev_choice=SEL["selected"],
            nll_train_eq=float(np.mean(rl.nll_eq(model, tr))), nll_val_eq=float(np.mean(rl.nll_eq(model, va))))
json.dump(info, open(f"{OUT}/{tag}.json", "w"), indent=1, default=float)
print(f"final: best val {info['best_val_loss']:.5f} after {info['epochs_run']} epochs, {info['train_seconds']:.0f} s", flush=True)
