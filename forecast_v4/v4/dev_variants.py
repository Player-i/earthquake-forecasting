"""v4 development, step 4 (run as a cell after dev_fitG.py and, for stacking, dev_stack_rates.py): G variants on a
base's 2000-2009 rows, scored on 2010-2019 at 1 hour (M6+, 13-week blocks, 2,000 resamples, seed 1).
Set VARIANTS: list of dicts with name, base ("be" | "nandan" | "S"), tag (row-file tag, default ""), stack (tuple
of challenger names whose ln rate ratio to B enters G: "S", "STAI", "ND", "BE"; default ()), mt (training target
magnitude, default 5.0), params (default corr.TINY), seed (tree seed, default 0).
Each variant: G over its base, base x G over B, over BE, over S x G and over BE x G (paired, same blocks; S x G
and BE x G = dev_terms_S.pkl, dev_terms_be.pkl from dev_fitG.py), Monte Carlo SE.
Appends to .cache/forecast_v4/v4/dev_variants.csv; keeps each variant's terms and G in dev_var_{name}.pkl."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import os
os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, pickle, time
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0, REPO_ROOT + "/forecast_v4/v4")
import v4lib as v4
import corr as cr

VARIANTS = globals().get("VARIANTS", [])
CORR = f"{v4.W}/.cache/forecast_v4/corr"
EDG = cr.block_bounds(v4.EV1, v4.EV2)
EX = pickle.load(open(f"{v4.OUT}/dev_exact_terms.pkl", "rb"))
REF = {k: pickle.load(open(f"{v4.OUT}/dev_terms_{k}.pkl", "rb")) for k in ("S", "be", "nandan")}
t0 = time.time()
_cache = {}


def rows(base, tag, lab, stack):
    key = (base, tag, lab)
    if key not in _cache:
        path = f"{CORR}/dev_{lab}{tag}.pkl" if base == "S" else f"{v4.OUT}/dev_{base}{tag}_{lab}.pkl"
        D = pd.read_pickle(path)
        lrp = f"{v4.OUT}/dev_{base}{tag}_{lab}_lr.pkl"
        if os.path.exists(lrp):
            D = v4.add_stack(D, pd.read_pickle(lrp), ["S", "STAI", "ND", "BE"])
        _cache[key] = D
    return _cache[key]


res = []
with threadpool_limits(1):
    for v in VARIANTS:
        t1 = time.time()
        name, base, tag = v["name"], v["base"], v.get("tag", "")
        stack, mt, params, seed = tuple(v.get("stack", ())), float(v.get("mt", 5.0)), v.get("params", cr.TINY), int(v.get("seed", 0))
        DTR, DEV = rows(base, tag, "train", stack), rows(base, tag, "eval", stack)
        cols = [c for c in v4.g_cols(DTR, stack=False)] + [f"stk_{s}" for s in stack]
        m = cr.fit(DTR, params, cols, mt_train=mt, seed=seed)
        a = cr.alpha_for(cr.f_of(m, DTR), DTR)
        f = cr.f_of(m, DEV)
        dG, nG, vG = cr.correction_terms(f, a, DEV, EDG)
        key = {"be": "be", "nandan": "nandan", "S": "S"}[base]
        dB, nB = EX[(key, "B")]
        dBE = EX[(key, "be")][0] if key != "be" else np.zeros_like(dG)
        dXB = dB + dG
        r = dict(variant=name, base=base, tag=tag, stack="+".join(stack), mt=mt, params=json.dumps(params), seed=seed,
                 n_features=len(m.cols_), alpha=a, n6=int(nG.sum()))
        for lab_, d in (("G_over_base", dG), ("over_B", dXB), ("over_BE", dBE + dG), ("over_SxG", dXB - REF["S"]["dXG_B"]),
                        ("over_BExG", dXB - REF["be"]["dXG_B"]), ("over_NDxG", dXB - REF["nandan"]["dXG_B"])):
            gq, ci = cr.block_ci(d, nG)
            r[lab_], r[lab_ + "_lo"], r[lab_ + "_hi"] = gq, ci[0], ci[1]
        r["mc_se_nats_per_quake"] = float(np.sqrt(vG.sum()) / nG.sum())
        r["seconds"] = round(time.time() - t1, 1)
        res.append(r)
        pickle.dump(dict(G=dict(model=m, alpha=a, zones=None, groups=(), drop=None, delay=v4.DL, params=params, mt_train=mt,
                                stack=stack), dG=dG, nG=nG, vG=vG, f=f, alpha=a, dXG_B=dXB, cols=m.cols_),
                    open(f"{v4.OUT}/dev_var_{name}.pkl", "wb"))
        print(f"{name:<28} G/base {r['G_over_base']:.4f} ({r['G_over_base_lo']:.4f}-{r['G_over_base_hi']:.4f}) | /B {r['over_B']:.4f} "
              f"| /BE {r['over_BE']:.4f} ({r['over_BE_lo']:.4f}-{r['over_BE_hi']:.4f}) | /SxG {r['over_SxG']:.4f} "
              f"({r['over_SxG_lo']:.4f}-{r['over_SxG_hi']:.4f}) | /BExG {r['over_BExG']:.4f} | MC se {r['mc_se_nats_per_quake']:.4f} "
              f"| {r['seconds']} s", flush=True)
R = pd.DataFrame(res)
path = f"{v4.OUT}/dev_variants.csv"
if os.path.exists(path):
    R = pd.concat([pd.read_csv(path), R], ignore_index=True).drop_duplicates("variant", keep="last")
R.to_csv(path, index=False)
print(f"done {time.time()-t0:.0f} s")
