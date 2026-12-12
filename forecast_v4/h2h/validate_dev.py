"""Validate the h2h harness on development data only (2010-2019, M6+, 1-hour delay) by reproducing forecast v3's
recorded numbers with models rebuilt from the 2000-2009 fits and the saved step 6 and 7 terms:
  step 3  S over B                      1.0858 (1.0367 to 1.1532)   steps345_dev_results.csv
  step 6  S x G over S (tiny)           1.0859 (0.9881 to 1.2105)   step6_dev_results.csv
          S x G over B                  1.1792 (1.0720 to 1.2959)
  step 7  blend over S x G, 2010-2016   1.0728                      step7_blend.json
          blend over S x G, 2017-2019   1.0388 (0.9839 to 1.1269)
Run as a cell: exec(open(REPO_ROOT + "/forecast_v4/h2h/validate_dev.py").read()). Writes validation_dev.csv and
dev_h2h_2010_2019.csv to .cache/forecast_v4/h2h/."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import os
os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, pickle, time, importlib
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
for p in [REPO_ROOT + "/forecast_v4/h2h", REPO_ROOT + "/forecast_v3", REPO_ROOT + "/forecast_v2", REPO_ROOT + "/etasfast"]:
    if p not in sys.path:
        sys.path.insert(0, p)
W = os.environ["QUAKE_WORKDIR"]; V3 = f"{W}/.cache/forecast_v3"; OUT = f"{W}/.cache/forecast_v4/h2h"
g = {}
exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
import h2h
importlib.reload(h2h)
import variants as vr, steps345 as s5, evaluate as evl
ZN = g["ZN"]; DL = 1.0 / 24.0
BETA = np.array([g["BETA"][z] for z in ZN]); MC = np.array([g["ZMC"][z] for z in ZN])
t0 = time.time()
lim = threadpool_limits(1)
FITS0 = pickle.load(open(f"{V3}/fits_2000_2009.pkl", "rb")); A = pickle.load(open(f"{V3}/zone_m40.pkl", "rb"))
FT = pickle.load(open(f"{V3}/steps345_fits.pkl", "rb")); F3 = FT["F3"]
assert all(abs(FITS0[z]["mc"] - g["ZMC"][z]) < 1e-9 for z in ZN)

# ---- B and S exactly as in the steps 3-5 cell: 2000-2009 fits, the study's catalog as parents (and targets),
# ---- ComCat M4.0 to mc quakes from 1990 (not in the study's catalog) as the smaller-quake triggers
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
print(f"zone models {time.time() - t0:.0f} s; S settings s={F3['s']:.5f} kappa={F3['kappa']:.5f}", flush=True)

# ---- S x G from the saved step 6 rows and correction (tiny trees): control-variate and plain estimators
DEVD = pd.read_pickle(f"{V3}/step6_eval_2010_2019.pkl")
T6 = pickle.load(open(f"{V3}/step6_dev_terms.pkl", "rb"))
assert T6["best"] == "tiny"
f_ev, alpha = T6["terms"]["f_ev"], T6["terms"]["alpha"]
SG = h2h.ControlCorrected("SxG", S, DEVD, f_ev, alpha, ZN, method="cv")
SGp = h2h.ControlCorrected("SxG_plain", S, DEVD, f_ev, alpha, ZN, method="plain")

# ---- basic ETAS and the map as in run_step7_dev (zones_prepared: study catalog, basic 'full' parameters, map 'fit')
ZP = pickle.load(open(f"{W}/.cache/forecast_v2/zones_prepared.pkl", "rb"))


def basic_lr(z, t, la, lo, delay):
    zd = ZP["ZD"][z]; b = zd["basic"]; tj = zd["t"]
    out = np.full(len(t), b["mu"])
    for i, q in enumerate(t):
        s_ = tj < q - delay
        out[i] += b["K"] * np.sum(b["w"][s_] * (q - tj[s_] + b["c"]) ** (-b["p"]))
    smap, cref = ZP["MAPS"][z]["fit"]
    return np.log(out * g["bg_density"](smap, la, lo))


def basic_E(z, edges, delay):
    zd = ZP["ZD"][z]; b = zd["basic"]; tj = zd["t"]
    F = lambda x: (b["c"] ** (1 - b["p"]) - (x + b["c"]) ** (1 - b["p"])) / (b["p"] - 1)
    Cb = np.array([b["K"] * np.sum(b["w"][tj < T - delay] * (F(T - tj[tj < T - delay]) - F(delay))) for T in edges])
    return b["mu"] * np.diff(edges) + np.diff(Cb)


def map_lr(z, t, la, lo, delay):
    smap, cref = ZP["MAPS"][z]["fit"]
    return np.log(cref * g["bg_density"](smap, la, lo))


BAS = h2h.FnModel("basic", basic_lr, basic_E)
MAP = h2h.FnModel("map", map_lr, lambda z, edges, delay: ZP["MAPS"][z]["fit"][1] * np.diff(edges))
BL7 = json.load(open(f"{V3}/step7_blend.json"))
BLEND = h2h.Blend("blend", [SGp, BAS, MAP], BL7["weights"])

# ---- harness on 2010-2019 (development only)
t1 = time.time()
inp = h2h.build_inputs([B, S, SG, SGp, BAS, MAP, BLEND], *h2h.DEV, DL, CAT, ZN, BETA, MC, period="dev_2010_2019")
h2h.save_inputs(inp, f"{OUT}/dev_inputs_2010_2019_1h.pkl")
print(f"inputs {time.time() - t1:.0f} s", flush=True)
for nm in ("SxG", "SxG_plain"):
    E_ = inp.models[nm]["E"]
    print(f"{nm}: {(E_ < 0).sum()} of {E_.size} zone-blocks negative (min {E_.min():.2f}); total {E_.sum():.1f}; "
          f"MC sd of total {np.sqrt(inp.models[nm]['V'].sum()):.1f}", flush=True)
res_exact = h2h.score_h2h(inp, mc_in_ci=False)                 # recorded numbers ignored Monte Carlo error
res = h2h.score_h2h(inp)                                       # default: Monte Carlo noise in the intervals
res.to_csv(f"{OUT}/dev_h2h_2010_2019.csv", index=False)
pick = lambda R, X, Y, Mt=6.0, sc="raw": R[(R.model == X) & (R.ref == Y) & (R.Mt == Mt) & (R.score == sc)].iloc[0]

# ---- step 7 sub-periods (fit 2010-2016, check 2017-2019)
B_CHECK = 9867.0
inp_fit = h2h.build_inputs([SGp, BLEND], h2h.DEV[0], B_CHECK, DL, CAT, ZN, BETA, MC, period="dev_2010_2016", verbose=False)
inp_chk = h2h.build_inputs([SGp, BLEND], B_CHECK, h2h.DEV[1], DL, CAT, ZN, BETA, MC, period="dev_2017_2019", verbose=False)
r_fit = h2h.score_h2h(inp_fit, mts=(6.0,), mc_in_ci=False)
r_chk = h2h.score_h2h(inp_chk, mts=(6.0,), mc_in_ci=False)

# ---- recorded numbers
D345 = pd.read_csv(f"{V3}/steps345_dev_results.csv").set_index("variant")
D6 = pd.read_csv(f"{V3}/step6_dev_results.csv").set_index("size")
REC = [("step3 S over B", "S", "B", res_exact, D345.loc["step3", "gain"], D345.loc["step3", "lo"], D345.loc["step3", "hi"]),
       ("step6 SxG over S (tiny)", "SxG", "S", res_exact, D6.loc["tiny", "G_over_S"], D6.loc["tiny", "G_lo"], D6.loc["tiny", "G_hi"]),
       ("step6 SxG over B (tiny)", "SxG", "B", res_exact, D6.loc["tiny", "SG_over_B"], D6.loc["tiny", "SG_lo"], D6.loc["tiny", "SG_hi"]),
       ("step7 blend over SxG 2010-2016", "blend", "SxG_plain", r_fit, BL7["fit"], np.nan, np.nan),
       ("step7 blend over SxG 2017-2019", "blend", "SxG_plain", r_chk, BL7["check"], BL7["check_ci"][0], BL7["check_ci"][1])]
val = []
for lab, X, Y, R, gr, lr_, hr in REC:
    r = pick(R, X, Y)
    val.append(dict(quantity=lab, recorded=gr, recorded_lo=lr_, recorded_hi=hr, harness=r.gain, harness_lo=r.lo, harness_hi=r.hi,
                    n=r.n_targets, max_abs_diff=np.nanmax(np.abs(np.array([r.gain - gr, r.lo - lr_, r.hi - hr], float)))))

# ---- independent checks
# (a) per-zone scores against the saved weekly step-3 terms
rows345 = pickle.load(open(f"{V3}/steps345_dev_weekly.pkl", "rb"))
zs = h2h.zone_scores(inp, "B", 6.0, ["S"]).set_index("zone")
dz = max(abs(zs.loc[r["zone"], "S"] - r["d"].sum()) for r in rows345 if r["variant"] == "step3")
# (b) the S rates at targets equal the step 6 rows' lamS and lamB
tg6 = DEVD[DEVD.is_target & (DEVD.mag >= 5.95)].sort_values(["zone", "t"])
sel6 = inp.targets.mag >= 5.95
d_lamS = np.max(np.abs(inp.models["S"]["logr"][sel6.to_numpy()] - np.log(tg6.lamS.to_numpy())))
d_lamB = np.max(np.abs(inp.models["B"]["logr"][sel6.to_numpy()] - np.log(tg6.lamB.to_numpy())))
# (c) level-matched score = raw score of the rescaled models, built independently
for Mt in (6.0, 7.0):
    Pt = np.exp(-BETA * (Mt - MC)); N = int((inp.targets.mag >= Mt - 0.05).sum())
    sc = h2h.H2HInputs("chk", inp.T1, inp.T2, inp.delay, ZN, BETA, MC, inp.edges, inp.targets)
    for nm in ("S", "B"):
        m = inp.models[nm]; c = N / (Pt[:, None] * m["E"]).sum()
        sc.add(nm, m["logr"] + np.log(c), m["E"] * c)
    a_ = pick(h2h.score_h2h(sc, mts=(Mt,), B=10), "S", "B", Mt, "raw").gain
    b_ = pick(res, "S", "B", Mt, "level").gain
    val.append(dict(quantity=f"level-matched S over B M{Mt:g}+ = raw score of rescaled models", recorded=a_, harness=b_,
                    max_abs_diff=abs(a_ - b_)))
# (d) the test-period guard refuses 1983-1991, 1992-1999 and 2020-2026
refused = []
for T1_, T2_ in [(h2h.td("1985-01-01"), h2h.td("1986-01-01")), (h2h.td("1995-01-01"), h2h.td("1996-01-01")),
                 (h2h.td("2021-01-01"), h2h.td("2022-01-01")), (h2h.DEV[0], h2h.DEV[1] + 1.0)]:
    try:
        h2h.guard_period(T1_, T2_)
        refused.append(False)
    except PermissionError:
        refused.append(True)
V = pd.DataFrame(val)
V.to_csv(f"{OUT}/validation_dev.csv", index=False)
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
print(V.round(6).to_string(index=False))
print(f"per-zone S over B vs saved weekly terms: max |diff| = {dz:.2e} nats; ln rates vs step 6 rows: S {d_lamS:.2e}, B {d_lamB:.2e}")
print("guard refuses 1985, 1995, 2021, and dev window stretched past 2020-01-03:", refused)
print(f"total {time.time() - t0:.0f} s")
h2h.print_table(res, order=["B", "S", "SxG", "blend", "basic", "map"])

# ---- save / load / merge round trip: split the inputs in two files, merge, and score again
pa, pb = f"{OUT}/_rt_a.pkl", f"{OUT}/_rt_b.pkl"
ia = h2h.H2HInputs(inp.period, inp.T1, inp.T2, inp.delay, inp.zones, inp.beta, inp.mc, inp.edges, inp.targets)
ib = h2h.H2HInputs(inp.period, inp.T1, inp.T2, inp.delay, inp.zones, inp.beta, inp.mc, inp.edges, inp.targets)
for nm in ("B", "S"):
    ia.add(nm, **inp.models[nm])
for nm in ("SxG", "blend"):
    ib.add(nm, **inp.models[nm])
h2h.save_inputs(ia, pa); h2h.save_inputs(ib, pb)
rt = h2h.score_h2h(h2h.merge_inputs([pa, pb]))
os.remove(pa); os.remove(pb)
ref_ = res[res.model.isin(["B", "S", "SxG", "blend"]) & res.ref.isin(["B", "S", "SxG", "blend"])]
key = ["Mt", "score", "model", "ref"]
mrg = ref_.merge(rt, on=key, suffixes=("", "_rt"))
print(f"merge round trip: {len(mrg)} rows, max |gain diff| {np.abs(mrg.gain - mrg.gain_rt).max():.1e}, "
      f"max |CI diff| {np.abs(np.r_[mrg.lo - mrg.lo_rt, mrg.hi - mrg.hi_rt]).max():.1e}")
# ---- the study catalog's M6+ targets for 2010-2019 against zone_m40's (the catalog of the final tests)
tA = h2h.targets_from(A, ZN, *h2h.DEV)
same = len(tA) == len(inp.targets) and np.array_equal(tA.zone.to_numpy(), inp.targets.zone.to_numpy()) and \
    np.allclose(tA.t.to_numpy(), inp.targets.t.to_numpy(), atol=1e-6)
print(f"2010-2019 M6+ targets: study catalog {len(inp.targets)}, zone_m40 {len(tA)}, identical lists: {same}")
