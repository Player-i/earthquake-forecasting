"""Step 6 (development) fit and score: learned correction G on top of S (smaller quakes as triggers), trained
on 2000-2009, scored on 2010-2019 against S, and S x G against the 2000-2009 baseline B. Capacity chosen on
2010-2019 among three sizes. Run as a cell with W set."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")) if "__file__" in globals() else _os.getcwd())
import os, sys, json, pickle, time
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
for p in [REPO_ROOT + "/forecast_v3", REPO_ROOT + "/forecast_v2"]:
    if p not in sys.path:
        sys.path.insert(0, p)
W = os.environ["QUAKE_WORKDIR"]; V3 = f"{W}/.cache/forecast_v3"
import learned as lr, steps345 as s5, evaluate as evl
DTR = pd.read_pickle(f"{V3}/step6_train_2000_2009.pkl"); DEVD = pd.read_pickle(f"{V3}/step6_eval_2010_2019.pkl")
NW = len(s5.weeks())
# S over B on 2010-2019, exact (steps 3-5 development terms of the kept upgrade)
rows = pickle.load(open(f"{V3}/steps345_dev_weekly.pkl", "rb"))
dS = sum(r["d"] for r in rows if r["variant"] == "step3"); nS = sum(r["n"] for r in rows if r["variant"] == "step3")
SIZES = {"tiny": dict(learning_rate=0.05, max_iter=100, max_leaf_nodes=7, min_samples_leaf=300, l2_regularization=1.0),
         "small": dict(learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1.0),
         "medium": dict(learning_rate=0.05, max_iter=400, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0)}
res, keep_terms = [], {}
t0 = time.time()
with threadpool_limits(1):
    for name, P in SIZES.items():
        m, K = lr.fit(DTR, P)
        a = lr.alpha_for(lr.f_of(m, K, DTR), DTR)
        f_ev = lr.f_of(m, K, DEVD)
        dG, nG = lr.weekly_terms(f_ev, a, DEVD, s5.EV1, NW)
        g_G, ci_G = evl.block_ci(dG, nG)
        g_T, ci_T = evl.block_ci(dS + dG, nS)
        res.append(dict(size=name, G_over_S=g_G, G_lo=ci_G[0], G_hi=ci_G[1], SG_over_B=g_T, SG_lo=ci_T[0], SG_hi=ci_T[1],
                        n6=int(nG.sum()), alpha=a))
        keep_terms[name] = dict(dG=dG, nG=nG, f_ev=f_ev, alpha=a)
        print(res[-1], f"{time.time()-t0:.0f} s", flush=True)
R = pd.DataFrame(res)
g_S, ci_S = evl.block_ci(dS, nS)
print(f"S over B (smaller quakes as triggers): x{g_S:.4f} ({ci_S[0]:.4f} to {ci_S[1]:.4f}); M6+ counted: {int(nS.sum())} vs {int(R.n6.iloc[0])} in the G data")
R.to_csv(f"{V3}/step6_dev_results.csv", index=False)
best = R.sort_values("G_over_S", ascending=False).iloc[0]["size"]
pickle.dump(dict(best=best, terms=keep_terms[best], dS=dS, nS=nS), open(f"{V3}/step6_dev_terms.pkl", "wb"))
print("chosen size:", best)
