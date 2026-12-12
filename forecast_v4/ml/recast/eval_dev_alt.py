"""Sensitivity of the development score to the training run: the other development checkpoint (learning rate
5e-2, seed 0; validation NLL tied with the selected run to 1e-5) scored exactly as eval_dev.py (2010-2019, 1 h,
M6+ and M7+). Writes dev_h2h_recast_alt_2010_2019.csv. Run as a cell after eval_dev.py has run once."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../..")) if "__file__" in globals() else _os.getcwd())
import os, sys, json, pickle, time, importlib
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd, torch
torch.set_num_threads(1)
from threadpoolctl import threadpool_limits
_lim = threadpool_limits(1)
for p in [REPO_ROOT + "/forecast_v4/ml/recast", REPO_ROOT + "/forecast_v4/h2h", REPO_ROOT + "/forecast_v3",
          REPO_ROOT + "/forecast_v2", REPO_ROOT + "/etasfast"]:
    if p not in sys.path:
        sys.path.insert(0, p)
import recast_lib as rl
importlib.reload(rl)
import h2h
importlib.reload(h2h)
import variants as vr
W = os.environ["QUAKE_WORKDIR"]; V3 = f"{W}/.cache/forecast_v3"; OUT = rl.CACHE
g = {}
exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
ZN = g["ZN"]; DL = rl.DL
BETA = np.array([g["BETA"][z] for z in ZN]); MC = np.array([g["ZMC"][z] for z in ZN])
T1, T2 = h2h.DEV
FITS0 = pickle.load(open(f"{V3}/fits_2000_2009.pkl", "rb")); A = pickle.load(open(f"{V3}/zone_m40.pkl", "rb"))
F3 = pickle.load(open(f"{V3}/steps345_fits.pkl", "rb"))["F3"]
ZM = {}
for z in ZN:
    f = FITS0[z]; mc = f["mc"]; ids = set(g["zone_events"](z).id)
    a = A[z]; a = a[(a.magnitude < mc - 0.05) & (a.magnitude >= 3.95) & (a.t >= 0) & (~a.id.isin(ids))]
    sub = dict(t=a.t.to_numpy(), la=a.latitude.to_numpy(), lo=a.longitude.to_numpy(), m=a.magnitude.to_numpy())
    ZM[z] = vr.ZoneModel(g, z, f["theta"], f["bg_la"], f["bg_lo"], f["pbg"] / f["T"], f["bw_sq"], mc, g["BETA"][z], sub=sub)
CAT = {z: pd.DataFrame(dict(id=g["zone_events"](z).id.to_numpy(), t=ZM[z].t, latitude=ZM[z].la, longitude=ZM[z].lo,
                            magnitude=ZM[z].m)) for z in ZN}
B = h2h.ETASModel("B", ZM)
S = h2h.ETASModel("S", ZM, s=F3["s"], kappa=F3["kappa"])
SEL = json.load(open(f"{OUT}/dev_selected.json"))
alt = [k for k in SEL["runs"] if k != SEL["selected"]][0]
INFO = json.load(open(f"{OUT}/{alt}.json"))
model = rl.eq.models.RecurrentTPP.load_from_checkpoint(INFO["ckpt"], map_location="cpu").eval()
ev = lambda z: rl.events_study(g, z)
R0 = rl.RecastModel("RECAST0_alt", model, ZM, events=ev, mcs=g["ZMC"], t_origin=0.0)
R = rl.RecastMCModel("RECAST_alt", model, ZM, events=ev, mcs=g["ZMC"], t_origin=0.0, M_target=4000, M_int=32)
print("alternative checkpoint:", alt, "val NLL", INFO["best_val_loss"], flush=True)
inp = h2h.build_inputs([B, S, R0, R], T1, T2, DL, CAT, ZN, BETA, MC, period="dev_2010_2019")
inp = h2h.merge_inputs([inp, f"{OUT}/dev_inputs_recast_2010_2019_1h.pkl"])
res = h2h.score_h2h(inp)
res.to_csv(f"{OUT}/dev_h2h_recast_alt_2010_2019.csv", index=False)
h2h.print_table(res, order=["B", "S", "RECAST0", "RECAST", "RECAST0_alt", "RECAST_alt"])
