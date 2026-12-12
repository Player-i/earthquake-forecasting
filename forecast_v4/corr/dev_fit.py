"""corr development, part 2 (run as a cell after dev_build.py): fit G on the 2000-2009 rows, score it on 2010-2019
at the 1-hour delay against S, and S x G against B (S over B exact from dev_build). Set VARIANTS first: a list of
dicts (name, groups, params, mt, drop) or tuples (name, groups, params, mt). Appends to
.cache/forecast_v4/corr/dev_results.csv and keeps each variant's evaluation terms in dev_terms_<name>.pkl.
Each variant is also compared with REF (default tiny_baseline) on the same blocks: the ratio of their gains per
quake with a 13-week block bootstrap interval (paired)."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import os
os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, pickle, time
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0, REPO_ROOT + "/forecast_v4/corr")
W = os.environ["QUAKE_WORKDIR"]; OUT = f"{W}/.cache/forecast_v4/corr"
import corr as cr
TAG = globals().get("TAG", "")
REF = globals().get("REF", "tiny_baseline")
DTR = pd.read_pickle(f"{OUT}/dev_train{TAG}.pkl")
DEV = pd.read_pickle(f"{OUT}/dev_eval{TAG}.pkl")
SB = pickle.load(open(f"{OUT}/dev_SB_terms.pkl", "rb"))
dS, nS, EDG = SB["dS"], SB["nS"], SB["edges"]
VARIANTS = globals().get("VARIANTS", [("tiny_baseline", (), cr.TINY, 5.0)])
NOTE = globals().get("NOTE", "")
ref_path = f"{OUT}/dev_terms_{REF}{TAG}.pkl"
res = []
for v in VARIANTS:
    if isinstance(v, tuple):
        v = dict(name=v[0], groups=v[1], params=v[2], mt=v[3])
    name, groups, params, mt, drop = v["name"], tuple(v.get("groups", ())), v.get("params", cr.TINY), v.get("mt", 5.0), v.get("drop")
    t1 = time.time()
    cols = cr.feature_cols(DTR, groups, drop)
    with threadpool_limits(1):
        m = cr.fit(DTR, params, cols, mt_train=mt, seed=v.get("seed", 0))
        f_tr = cr.f_of(m, DTR)
        a = cr.alpha_for(f_tr, DTR)
        f = cr.f_of(m, DEV)
    dG, nG, vG = cr.correction_terms(f, a, DEV, EDG)
    assert np.allclose(nG, nS), (nG.sum(), nS.sum())
    rG = cr.summarize("G/S", dG, nG, vG)
    rT = cr.summarize("SG/B", dS + dG, nS, vG)
    # how bounded the control terms are: largest share of one control in its block's expected M6+ count
    c = (~DEV.is_target).to_numpy()
    e = (cr.Pt_of(DEV, 6.0) * DEV.L.to_numpy())[c] * np.exp(f[c] + a)
    bi = np.clip(np.searchsorted(EDG, DEV.t.to_numpy()[c], side="right") - 1, 0, EDG.size - 2)
    tot = np.bincount(bi, weights=e, minlength=EDG.size - 1)
    share = e / tot[bi]
    row = dict(variant=name + TAG, note=NOTE, groups="+".join(groups) or "baseline", drop=drop or "", n_features=len(m.cols_),
               mt_train=mt, params=json.dumps(params), alpha=a, n6=int(nS.sum()),
               G_over_S=rG["gain"], G_lo=rG["lo"], G_hi=rG["hi"], SG_over_B=rT["gain"], SG_lo=rT["lo"], SG_hi=rT["hi"],
               mc_se_nats_per_quake=rG["mc_se_per_quake"], max_ctl_share_of_block=float(share.max()),
               max_exp_f_alpha_ctl=float(np.exp(f[c] + a).max()), min_exp_f_alpha_ctl=float(np.exp(f[c] + a).min()),
               mean_f_alpha_targets6=float(np.mean(f[(DEV.is_target & (DEV.mag >= 5.95)).to_numpy()] + a)),
               train_rows=len(DTR), eval_rows=len(DEV), seconds=round(time.time() - t1, 1))
    pickle.dump(dict(dG=dG, nG=nG, vG=vG, f=f, alpha=a, cols=m.cols_), open(f"{OUT}/dev_terms_{name}{TAG}.pkl", "wb"))
    if os.path.exists(ref_path):
        R0 = pickle.load(open(ref_path, "rb"))
        gr, ci = cr.block_ci(dG - R0["dG"], nS)
        row.update(vs_ref=REF, ratio_vs_ref=gr, ratio_lo=ci[0], ratio_hi=ci[1])
    res.append(row)
    print({k: (round(x, 4) if isinstance(x, float) else x) for k, x in row.items() if k not in ("params", "note")}, flush=True)
R = pd.DataFrame(res)
path = f"{OUT}/dev_results.csv"
if os.path.exists(path):
    R = pd.concat([pd.read_csv(path), R], ignore_index=True).drop_duplicates("variant", keep="last")
R.to_csv(path, index=False)
