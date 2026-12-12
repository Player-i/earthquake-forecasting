"""corr development, part 3 (run as a cell): checks of the base-agnostic pieces.
1. The adapter for forecast_v4/be's ZoneM (belib.model_B_dev with set multipliers kappa and kappa * s) against
   ETASBase S: rates, expected counts and the sampler's totals, zone by zone.
2. Corrected (base x G as a model): its rate at the 2010-2019 M6+ targets and its expected counts per block,
   against the development rows' f and controls.
3. The old estimator (controls from B weighted by S/B, forecast_v3 step 6) against the new one on 2010-2019:
   Monte Carlo standard error per quake and the largest share of one control in its block's expected count.
Writes .cache/forecast_v4/corr/dev_checks.json and dev_G_tiny_baseline.pkl (the development G)."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import os
os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, pickle, time
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0, REPO_ROOT + "/forecast_v4/corr")
W = os.environ["QUAKE_WORKDIR"]; V3 = f"{W}/.cache/forecast_v3"; OUT = f"{W}/.cache/forecast_v4/corr"
g = {}
exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
import corr as cr
import ceiling as cg
ZN = g["ZN"]
DL = 1.0 / 24.0
FITS0 = pickle.load(open(f"{V3}/fits_2000_2009.pkl", "rb"))
A = pickle.load(open(f"{V3}/zone_m40.pkl", "rb"))
SS = json.load(open(f"{V3}/step6_S_settings.json"))
out = {}
t0 = time.time()

# ---- 1. ZoneM adapter -----------------------------------------------------------------------------------
sys.path.insert(0, REPO_ROOT + "/forecast_v4/be")
import belib
zs = ["OK/PA#0", "SL/AN#0", ZN[20]]
BASES = cr.dev_bases(g, A, FITS0, SS["s"], SS["kappa"], zones=zs)
edges = np.array([cr.EV1] + [cr.td(f"{y}-01-01") for y in range(2011, 2020)] + [cr.EV2])
chk1 = []
for z in zs:
    S = BASES[z][0]
    zmb = belib.model_B_dev(g, A, FITS0, z, with_sub=True)
    Sb = cr.as_base(zmb, wmult={"main": SS["kappa"], "sub": SS["kappa"] * SS["s"]})
    rng = np.random.default_rng(5)
    C = cr.sample_controls(S, cr.EV1, cr.EV2, DL, 2.0, rng)
    q = slice(0, min(2000, C["t"].size))
    r1 = S.rate(C["t"][q], C["la"][q], C["lo"][q], DL)
    r2 = Sb.rate(C["t"][q], C["la"][q], C["lo"][q], DL)
    E1, E2 = np.diff(S.comp_bounds(edges, DL)), np.diff(Sb.comp_bounds(edges, DL))
    C2 = cr.sample_controls(Sb, cr.EV1, cr.EV2, DL, 2.0, np.random.default_rng(5))
    chk1.append(dict(zone=z, type=type(Sb).__name__, max_rel_rate_diff=float(np.max(np.abs(r2 / r1 - 1))),
                     max_rel_E_diff=float(np.max(np.abs(E2 / E1 - 1))), Lam_S=C["Lam"], Lam_adapter=C2["Lam"],
                     n_S=int(C["t"].size), n_adapter=int(C2["t"].size)))
    print(chk1[-1], flush=True)
out["zonem_adapter"] = chk1

# ---- 2. Corrected -----------------------------------------------------------------------------------------
DTR = pd.read_pickle(f"{OUT}/dev_train.pkl")
DEV = pd.read_pickle(f"{OUT}/dev_eval.pkl")
with threadpool_limits(1):
    m = cr.fit(DTR, cr.TINY, cr.feature_cols(DTR))
    a = cr.alpha_for(cr.f_of(m, DTR), DTR)
G = dict(model=m, alpha=a, zones=list(ZN), groups=(), drop=None, delay=DL, params=cr.TINY, mt_train=5.0)
pickle.dump(G, open(f"{OUT}/dev_G_tiny_baseline.pkl", "wb"))
ref = pickle.load(open(f"{OUT}/dev_terms_tiny_baseline.pkl", "rb"))
CATS = {z: cr.zone_cats(A, z) for z in ZN}
SLAB = cg.Slab(f"{W}/.cache/global/slab2/x/Slab2Distribute_Mar2018/Slab2_TXT")
GA = cg.GlobalActivity([CATS[z][0] for z in ZN])
EDG = cr.block_bounds(cr.EV1, cr.EV2)
chk2 = []
for z in zs:
    S = BASES[z][0]
    zi = ZN.index(z)
    M = cr.Corrected(G, S, CATS[z], SLAB, GA)
    k = ((DEV.zone == zi) & DEV.is_target & (DEV.mag >= 5.95)).to_numpy()
    lamG = M.rate(DEV.t.to_numpy()[k], DEV.la.to_numpy()[k], DEV.lo.to_numpy()[k], DL)
    lam_rows = DEV.lam_base.to_numpy()[k] * np.exp(ref["f"][k] + ref["alpha"])
    E, V = M.expected(EDG, DL, r=20.0, seed=11)
    c = ((DEV.zone == zi) & ~DEV.is_target).to_numpy()
    E_rows = np.bincount(np.clip(np.searchsorted(EDG, DEV.t.to_numpy()[c], side="right") - 1, 0, EDG.size - 2),
                         weights=DEV.L.to_numpy()[c] * np.exp(ref["f"][c] + ref["alpha"]), minlength=EDG.size - 1)
    chk2.append(dict(zone=z, n6=int(k.sum()), max_rel_rate_diff=float(np.max(np.abs(lamG / lam_rows - 1))) if k.any() else None,
                     E_total_corrected_r20=float(E.sum()), E_total_rows_r4p8=float(E_rows.sum()),
                     mc_sd_corrected=float(np.sqrt(V.sum())), E_base=float(np.diff(S.comp_bounds(EDG[[0, -1]], DL))[0])))
    print(chk2[-1], flush=True)
out["corrected"] = chk2

# ---- 3. old estimator against the new ------------------------------------------------------------------------
old = pd.read_pickle(f"{V3}/step6_eval_2010_2019.pkl")
oterms = pickle.load(open(f"{V3}/step6_dev_terms.pkl", "rb"))
fo, ao = oterms["terms"]["f_ev"], oterms["terms"]["alpha"]
c = (~old.is_target).to_numpy()
w = (old.Pt6 * old.Lam_over_n * old.ratio).to_numpy()[c]
eo = w * np.exp(fo[c] + ao)
bi = np.clip(np.searchsorted(EDG, old.t.to_numpy()[c], side="right") - 1, 0, EDG.size - 2)
tot = np.bincount(bi, weights=eo, minlength=EDG.size - 1)
n6 = int((old.is_target & (old.mag >= 5.95)).sum())
out["old_estimator"] = dict(mc_se_nats_per_quake=float(np.sqrt(np.sum((w * (np.exp(fo[c] + ao) - 1)) ** 2)) / n6),
                            max_ctl_share_of_block=float((eo / tot[bi]).max()), max_ratio_S_over_B=float(old.ratio.max()),
                            controls=int(c.sum()), n6=n6)
cn = (~DEV.is_target).to_numpy()
en = (cr.Pt_of(DEV, 6.0) * DEV.L.to_numpy())[cn] * np.exp(ref["f"][cn] + ref["alpha"])
bn = np.clip(np.searchsorted(EDG, DEV.t.to_numpy()[cn], side="right") - 1, 0, EDG.size - 2)
totn = np.bincount(bn, weights=en, minlength=EDG.size - 1)
out["new_estimator"] = dict(mc_se_nats_per_quake=float(np.sqrt(ref["vG"].sum()) / ref["nG"].sum()),
                            max_ctl_share_of_block=float((en / totn[bn]).max()), controls=int(cn.sum()), n6=int(ref["nG"].sum()))
print("old:", out["old_estimator"], "\nnew:", out["new_estimator"], flush=True)
json.dump(out, open(f"{OUT}/dev_checks.json", "w"), indent=1, default=float)
print(f"done {time.time()-t0:.0f} s")
