"""Development training of RECAST (one shared model, 57 zones) with the authors' protocol.

Sequences: the study catalog (M >= mc, from 1990-01-01, the parents of the development B), mark m - mc.
Split (the authors' time split): NLL on [2000-01-01, 2007-01-01) for training, [2007-01-01, 2010-01-01) for
validation (early stopping and checkpoint choice); 1990-1999 is history only (as the authors' SCEDC split:
catalog from 1981, training NLL from 1985). Nothing after 2010-01-01 is read.
Runs: the authors' two learning-rate settings (5e-2 for their real catalogs, 1e-2 for their multi-sequence
synthetic set), seed 0 each; the run with the lower validation NLL is kept.
Run as a cell: exec(open(REPO_ROOT + "/forecast_v4/ml/recast/train_dev.py").read())."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../..")) if "__file__" in globals() else _os.getcwd())
import os, sys, json, shutil, time, importlib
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
T_TR0, T_VA0, T_VA1 = rl.td("2000-01-01"), rl.td("2007-01-01"), rl.td("2010-01-01")
cats = [rl.events_study(g, z) for z in ZN]
mcs = [g["ZMC"][z] for z in ZN]
tr, va = rl.split_sequences(cats, mcs, 0.0, T_TR0, T_VA0, T_VA1)
print(f"train NLL events {sum(s.num_nll_events for s in tr)}, val NLL events {sum(s.num_nll_events for s in va)}", flush=True)
RUNS = [dict(learning_rate=5e-2, seed=0), dict(learning_rate=1e-2, seed=0)]
results = []
for r in RUNS:
    tag = f"dev_lr{r['learning_rate']:g}_s{r['seed']}"
    if os.path.exists(f"{OUT}/{tag}.json"):
        results.append(json.load(open(f"{OUT}/{tag}.json")))
        print(f"{tag}: already done", flush=True)
        continue
    print(f"== {tag}", flush=True)
    ck = f"{OUT}/ckpt_{tag}"
    shutil.rmtree(ck, ignore_errors=True)
    model, info, hist = rl.train_recast(tr, va, ck, seed=r["seed"], learning_rate=r["learning_rate"])
    shutil.copyfile(info["best_path"], f"{OUT}/{tag}.ckpt")
    torch.save(model.state_dict(), f"{OUT}/{tag}_state.pt")
    hist.to_csv(f"{OUT}/{tag}_history.csv", index=False)
    info.update(tag=tag, ckpt=f"{OUT}/{tag}.ckpt", state=f"{OUT}/{tag}_state.pt", hparams=dict(model.hparams),
                train_window=[T_TR0, T_VA0], val_window=[T_VA0, T_VA1], history_start=0.0, catalog="study (st_lib.zone_events)",
                nll_train_eq=float(np.mean(rl.nll_eq(model, tr))), nll_val_eq=float(np.mean(rl.nll_eq(model, va))))
    json.dump(info, open(f"{OUT}/{tag}.json", "w"), indent=1, default=float)
    results.append(info)
    print(f"{tag}: best val {info['best_val_loss']:.5f} after {info['epochs_run']} epochs, {info['train_seconds']:.0f} s", flush=True)
best = min(results, key=lambda d: d["best_val_loss"])
json.dump(dict(selected=best["tag"], runs={d["tag"]: d["best_val_loss"] for d in results}), open(f"{OUT}/dev_selected.json", "w"), indent=1)
print("selected:", best["tag"], {d["tag"]: round(d["best_val_loss"], 5) for d in results}, flush=True)
