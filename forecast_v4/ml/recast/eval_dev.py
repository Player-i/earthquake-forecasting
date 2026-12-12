"""Development evaluation of RECAST on 2010-2019 (1-hour delay) in the forecast_v4 head-to-head harness.

Models (all from 2000-2009 fits/training only):
  B        strong ETAS fitted on 2000-2009 (validate_dev.py: fits_2000_2009, study catalog as parents)
  S        B plus smaller quakes as triggers (validate_dev.py: steps345 F3 settings)
  RECAST   E[lambda(t) | H(t - 1 h)] of the trained RECAST, the blind hour marginalised by RECAST's own dynamics
           (Monte Carlo), times B's spatial density at t (recast_lib.RecastMCModel)        [primary]
  RECAST0  RECAST's intensity given the reported history and no quake since it (the hazard of the current
           interval; the construction B itself uses), times B's spatial density (recast_lib.RecastModel)
Outputs (in .cache/forecast_v4/ml/recast/):
  dev_h2h_recast_2010_2019.csv          harness table (raw and level-matched, M6+ and M7+, every pair)
  dev_zone_scores_recast.csv            per-zone whole-period M6+ scores against B and S
  dev_inputs_recast_2010_2019_1h.pkl    H2HInputs with RECAST and RECAST0 only (h2h.merge_inputs with others)
  dev_temporal_recast.csv               purely temporal comparison: all M >= mc quakes, zone totals, 1 h and 0
Run as a cell: exec(open(REPO_ROOT + "/forecast_v4/ml/recast/eval_dev.py").read())."""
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
t0 = time.time()

# ---- B and S exactly as validate_dev.py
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
print(f"B and S zone models {time.time() - t0:.0f} s", flush=True)

# ---- RECAST: the development checkpoint with the lowest validation NLL
SEL = json.load(open(f"{OUT}/dev_selected.json"))
INFO = json.load(open(f"{OUT}/{SEL['selected']}.json"))
model = rl.eq.models.RecurrentTPP.load_from_checkpoint(INFO["ckpt"], map_location="cpu").eval()
ev = lambda z: rl.events_study(g, z)
R0 = rl.RecastModel("RECAST0", model, ZM, events=ev, mcs=g["ZMC"], t_origin=0.0)
R = rl.RecastMCModel("RECAST", model, ZM, events=ev, mcs=g["ZMC"], t_origin=0.0, M_target=4000, M_int=32)
print("RECAST checkpoint:", SEL["selected"], "val NLL", round(INFO["best_val_loss"], 5), "epochs", INFO["epochs_run"], flush=True)

# ---- harness: M6+ and M7+, raw and level-matched, 13-week block bootstrap
inp = h2h.build_inputs([B, S, R0, R], T1, T2, DL, CAT, ZN, BETA, MC, period="dev_2010_2019")
print(f"Monte Carlo paths {R.pred.paths}, path-steps {R.pred.steps}, paths stopped at the step cap {R.pred.capped}", flush=True)
res = h2h.score_h2h(inp)
res.to_csv(f"{OUT}/dev_h2h_recast_2010_2019.csv", index=False)
h2h.print_table(res, order=["B", "S", "RECAST0", "RECAST"])
zs = h2h.zone_scores(inp, "B", 6.0, ["S", "RECAST0", "RECAST"])
zs["RECAST_over_S"] = zs["RECAST"] - zs["S"]
zs.to_csv(f"{OUT}/dev_zone_scores_recast.csv", index=False)
only = h2h.H2HInputs(inp.period, inp.T1, inp.T2, inp.delay, inp.zones, inp.beta, inp.mc, inp.edges, inp.targets)
for nm in ("RECAST", "RECAST0"):
    only.add(nm, **inp.models[nm])
h2h.save_inputs(only, f"{OUT}/dev_inputs_recast_2010_2019_1h.pkl")
pickle.dump({z: R.diag[z] for z in R.diag}, open(f"{OUT}/dev_recast_mc_diag.pkl", "wb"))
print(f"harness done {time.time() - t0:.0f} s", flush=True)

# ---- purely temporal comparison: every M >= mc quake of 2010-2019, zone-integrated rates, 13-week blocks
edges = inp.edges; nb = edges.size - 1
idx = np.random.default_rng(h2h.SEED).integers(0, nb, (h2h.B_BOOT, nb))


def temporal_terms(delay):
    """Per zone and block: number of quakes, sum of ln zone-total rates and expected counts (M >= mc)."""
    names = ("RECAST", "RECAST0", "B", "S") if delay > 0 else ("RECAST0", "B", "S")
    out = {"n": np.zeros((len(ZN), nb))}
    for nm in names:
        out[f"L_{nm}"] = np.zeros((len(ZN), nb)); out[f"E_{nm}"] = np.zeros((len(ZN), nb))
    for zi, z in enumerate(ZN):
        zm = ZM[z]
        k = (zm.t >= T1) & (zm.t < T2)
        tq = zm.t[k]
        bi = h2h.blocks_of(tq, edges)
        main = rl.etas_total_rate(zm, tq, delay); sub = rl.etas_total_rate(zm, tq, delay, "sub")
        out["n"][zi] = np.bincount(bi, minlength=nb)
        lr = {"RECAST0": R0.fc[z].log_intensity(tq, delay), "B": np.log(zm.bg_day + main),
              "S": np.log(zm.bg_day + F3["kappa"] * (main + F3["s"] * sub))}
        cm = np.diff(rl.etas_total_cum(zm, edges, delay)); cs = np.diff(rl.etas_total_cum(zm, edges, delay, "sub"))
        bg = zm.bg_day * np.diff(edges)
        E = {"RECAST0": np.diff(R0.fc[z].cumulative(edges, delay)), "B": bg + cm, "S": bg + F3["kappa"] * (cm + F3["s"] * cs)}
        if delay > 0:
            lam, var, p, h = R.pred.predictive(R.fc[z], tq, delay, 256, torch.Generator().manual_seed(777 + zi))
            lr["RECAST"] = np.log(lam)
            E["RECAST"] = inp.models["RECAST"]["E"][zi]
        for nm in names:
            out[f"L_{nm}"][zi] = np.bincount(bi, weights=lr[nm], minlength=nb)
            out[f"E_{nm}"][zi] = E[nm]
    return out, names


rows = []
for delay in (DL, 0.0):
    tt, names = temporal_terms(delay)
    n_b = tt["n"].sum(0); N = n_b.sum()
    pairs = [(X, Y) for X in names for Y in names if X != Y and Y in ("B", "S") and not (X == "B" and Y == "S")]
    for X, Y in pairs:
        d_zb = (tt[f"L_{X}"] - tt[f"L_{Y}"]) - (tt[f"E_{X}"] - tt[f"E_{Y}"])
        d_b = d_zb.sum(0); sc = d_b.sum()
        gb = np.exp(d_b[idx].sum(1) / n_b[idx].sum(1))
        lo, hi = np.percentile(gb, [2.5, 97.5])
        s_z = d_zb.sum(1)
        rows.append(dict(delay_h=delay * 24, model=X, ref=Y, n_events=int(N), score_nats=float(sc),
                         gain_per_event=float(np.exp(sc / N)), lo=float(lo), hi=float(hi),
                         zones_won=int((s_z > 1e-9).sum()), zones_lost=int((s_z < -1e-9).sum()),
                         E_model=float(tt[f"E_{X}"].sum()), E_ref=float(tt[f"E_{Y}"].sum()),
                         loglik_per_event_model=float((tt[f"L_{X}"].sum() - tt[f"E_{X}"].sum()) / N)))
TEMP = pd.DataFrame(rows)
TEMP.to_csv(f"{OUT}/dev_temporal_recast.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("\npurely temporal comparison, all M >= mc quakes 2010-2019 (zone totals; gain per quake, 13-week block 95% CI):")
print(TEMP.round(4).to_string(index=False))
print(f"total {time.time() - t0:.0f} s", flush=True)
