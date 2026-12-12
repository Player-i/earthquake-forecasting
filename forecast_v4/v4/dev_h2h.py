"""v4 development, steps 2 and 3 (run as a cell after dev_fitG.py). Set BASE (the chosen base: "be", "nandan" or
"S") first; optional V4_TERMS (path of the chosen G's dev terms, default dev_terms_{BASE}.pkl), TAG.

Step 2, blend (forecast_v3 step 7): v4 = softmax weights over (base x G, basic ETAS, smoothed map) fitted on
2010-01-01 to 2017-01-06 (M6+, 1-hour delay), checked on 2017-01-06 to 2020-01-03; kept only if the check gain
over base x G is above 1. Basic ETAS: the study's joint temporal fit refitted on 2000-2009 (v4lib.fit_basic), spread
by the development map; map: forecast_v2's 2000-2009 30 km smoothing with its 2000-2009 rate.
Step 3, development head-to-head (h2h harness, 2010-2019, 1 hour, M6+ and M7+, raw and level-matched): v4 against
B, S, ETAS-STAI, Nandan-style, BE, the equal-weight ETAS ensemble (B, ETAS-STAI, Nandan-style, BE), RECAST (saved
inputs), S x G (corr's development G), FERN (saved inputs, if present); plus v4 against BE without the Tohoku zone.
Writes .cache/forecast_v4/v4/dev_basic_2000_2009.json, dev_blend{TAG}.json, dev_inputs_v4{TAG}_2010_2019_1h.pkl,
dev_h2h_v4{TAG}_2010_2019.csv, dev_h2h_v4{TAG}_no_tohoku.csv, dev_zone_scores_v4{TAG}.csv."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import os
os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, pickle, time, glob
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0, REPO_ROOT + "/forecast_v4/v4")
import v4lib as v4
import corr as cr
import h2h

BASE = globals().get("BASE", "be")
TAG = globals().get("TAG", "")
V4_TERMS = globals().get("V4_TERMS", f"{v4.OUT}/dev_terms_{BASE}.pkl")
V4_ROWS = globals().get("V4_ROWS", None)
EXTRA = globals().get("EXTRA", [])          # more harness model objects (development only)
TOHOKU = "PA\\OK#0"
CORR = f"{v4.W}/.cache/forecast_v4/corr"
t0 = time.time()
lim = threadpool_limits(1)
C = v4.load_common()
g, A, ZN, BETA, MC = C["g"], C["A"], C["ZN"], C["BETA"], C["MC"]
T1, T2 = h2h.DEV

# ---- challengers (2000-2009 fits)
Sb, Bb, SS = v4.dev_S_B(g, A)
B = v4.BaseH("B", Bb)
S = v4.BaseH("S", Sb)
M_st = v4.be_models(g, A, "stai", "2000_2009")
M_nd = v4.be_models(g, A, "nandan", "2000_2009")
M_be = v4.be_models(g, A, "be", "2000_2009")
STAI = v4.BEH("ETAS-STAI", M_st)
ND = v4.BEH("Nandan", M_nd)
BE = v4.BEH("BE", M_be)
ENS = h2h.Blend("ETAS-ensemble", [B, STAI, ND, BE], [0.25] * 4)
DS = pd.read_pickle(f"{CORR}/dev_eval.pkl")
TS = pickle.load(open(f"{v4.OUT}/dev_terms_S.pkl", "rb"))
SxG = v4.RowsCorrected("SxG", Sb, DS, TS["f"], TS["alpha"], ZN, v4.DL)
print(f"challengers {time.time()-t0:.0f} s", flush=True)

# ---- v4's parts: base x G, basic ETAS (2000-2009 refit), map
if BASE == "S":
    XG = SxG
    XG_name = "SxG"
else:
    XB = {z: v4.BEBase((M_be if BASE == "be" else M_nd)[z], v4.DL, g["BETA"][z]) for z in ZN}
    DX = pd.read_pickle(V4_ROWS or f"{v4.OUT}/dev_{BASE}_eval.pkl")
    TX = pickle.load(open(V4_TERMS, "rb"))
    XG_name = f"{'BE' if BASE == 'be' else 'Nandan'}xG"
    XG = v4.RowsCorrected(XG_name, XB, DX, TX["f"], TX["alpha"], ZN, v4.DL)
bpath = f"{v4.OUT}/dev_basic_2000_2009.json"
if os.path.exists(bpath):
    bb = json.load(open(bpath)); bb["mu"] = np.array(bb["mu"])
else:
    bb = v4.fit_basic(g, v4.FIT1, v4.FIT2)
    json.dump({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in bb.items()}, open(bpath, "w"), indent=1)
print("basic ETAS 2000-2009:", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in bb.items() if k != "mu"},
      f"{time.time()-t0:.0f} s", flush=True)
ZP = pickle.load(open(f"{v4.W}/.cache/forecast_v2/zones_prepared.pkl", "rb"))
MAPS = {z: ZP["MAPS"][z]["fit"] for z in ZN}
BAS = v4.BasicDev("basic", g, bb, MAPS)
MAP = v4.MapDev("map", g, MAPS)

# ---- step 2: blend weights on 2010-2016, check on 2017-2019
parts = [XG, BAS, MAP]
inp_fit = h2h.build_inputs(parts, T1, v4.B_CHECK, v4.DL, A, ZN, BETA, MC, period="dev_2010_2016", verbose=False)
inp_chk = h2h.build_inputs(parts, v4.B_CHECK, T2, v4.DL, A, ZN, BETA, MC, period="dev_2017_2019", verbose=False)
wts, opt = v4.fit_blend(inp_fit, [p.name for p in parts])
BL = h2h.Blend("blend", parts, wts)
for nm, inp_ in (("fit", inp_fit), ("chk", inp_chk)):
    b = h2h.build_inputs([BL], inp_.T1, inp_.T2, v4.DL, A, ZN, BETA, MC, period=inp_.period, verbose=False)
    inp_.add("blend", b.models["blend"]["logr"], b.models["blend"]["E"], b.models["blend"]["V"])
pick = lambda R, X, Y, Mt=6.0, sc="raw": R[(R.model == X) & (R.ref == Y) & (R.Mt == Mt) & (R.score == sc)].iloc[0]
r_fit = pick(h2h.score_h2h(inp_fit, mts=(6.0,)), "blend", XG_name)
r_chk = pick(h2h.score_h2h(inp_chk, mts=(6.0,)), "blend", XG_name)
keep = bool(r_chk.gain > 1.0)
blend_info = dict(base=BASE, parts=[p.name for p in parts], weights=[float(w) for w in wts], fit=float(r_fit.gain),
                  fit_n=int(r_fit.n_targets), check=float(r_chk.gain), check_ci=[float(r_chk.lo), float(r_chk.hi)],
                  check_n=int(r_chk.n_targets), keep=keep, basic="2000-2009 refit (dev_basic_2000_2009.json)",
                  map="forecast_v2 zones_prepared MAPS fit (2000-2009)", optimizer=str(opt.message))
json.dump(blend_info, open(f"{v4.OUT}/dev_blend{TAG}.json", "w"), indent=1)
print("blend:", blend_info, f"{time.time()-t0:.0f} s", flush=True)
V4 = h2h.Blend("v4", parts, wts) if keep else None
if V4 is None:
    V4 = XG.__class__.__new__(XG.__class__); V4.__dict__.update(XG.__dict__); V4.name = "v4"

# ---- step 3: development head-to-head
models = [B, S, STAI, ND, BE, ENS, SxG, V4] + ([XG] if BASE != "S" else []) + list(EXTRA)
inp = h2h.build_inputs(models, T1, T2, v4.DL, A, ZN, BETA, MC, period="dev_2010_2019")
extra = [f"{v4.W}/.cache/forecast_v4/ml/recast/dev_inputs_recast_2010_2019_1h.pkl"]
fern = sorted(glob.glob(f"{v4.W}/.cache/forecast_v4/ml/fern/inputs/*dev_2010_2019_1h*.pkl"))
inp = h2h.merge_inputs([inp] + extra + fern)
h2h.save_inputs(inp, f"{v4.OUT}/dev_inputs_v4{TAG}_2010_2019_1h.pkl")
res = h2h.score_h2h(inp)
res.to_csv(f"{v4.OUT}/dev_h2h_v4{TAG}_2010_2019.csv", index=False)
print(f"models in the head-to-head: {list(inp.models)}; fern inputs: {fern}")
order = ["B", "S", "ETAS-STAI", "Nandan", "BE", "ETAS-ensemble", "RECAST", "RECAST0", "SxG"] + \
        [n for n in inp.models if n.startswith("FERN")] + ([XG_name] if BASE != "S" else []) + ["v4"]
tab = res[(res.model == "v4") & (res.score.isin(["raw", "level"]))]
show = tab.pivot_table(index=["ref"], columns=["Mt", "score"], values=["gain", "lo", "hi", "zones_won", "zones_with_targets"], aggfunc="first")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
for Mt in (6.0, 7.0):
    print(f"--- v4 over each model, M{Mt:g}+ ---")
    for sc_ in ("raw", "level"):
        for ref in [o for o in order if o in inp.models and o != "v4"]:
            r = pick(res, "v4", ref, Mt, sc_)
            print(f"  {sc_:<5} v4 over {ref:<14} {r.gain:.4f} ({r.lo:.4f} to {r.hi:.4f})  zones won {r.zones_won}/{r.zones_with_targets} "
                  f"(lost {r.zones_lost}, sign p={r.sign_p:.2g})  n={r.n_targets}")
# ---- without the Tohoku zone
inp_nt = v4.subset_inputs(inp, drop_zones=[TOHOKU])
res_nt = h2h.score_h2h(inp_nt, mts=(6.0, 7.0))
res_nt.to_csv(f"{v4.OUT}/dev_h2h_v4{TAG}_no_tohoku.csv", index=False)
for ref in ("BE", "SxG", "B"):
    r = pick(res_nt, "v4", ref)
    print(f"  without {TOHOKU}: v4 over {ref} {r.gain:.4f} ({r.lo:.4f} to {r.hi:.4f}), n={r.n_targets}")
h2h.zone_scores(inp, "B", 6.0).to_csv(f"{v4.OUT}/dev_zone_scores_v4{TAG}.csv", index=False)
print(f"total {time.time()-t0:.0f} s")
