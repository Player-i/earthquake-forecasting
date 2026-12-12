"""Step 8: build the frozen final model (2000-2019 fits) and score it once on 1992-1999 and 2020-2026.
Run as a cell: set DELAYS (list of (name, days)) first, then exec this file. Results go to
.cache/forecast_v3/final/."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")) if "__file__" in globals() else _os.getcwd())
import os, sys, json, pickle, time
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
for p in [REPO_ROOT + "/forecast_v3", REPO_ROOT + "/forecast_v2", REPO_ROOT + "/etasfast", REPO_ROOT + "/slowslip", REPO_ROOT + "/aicat"]:
    if p not in sys.path:
        sys.path.insert(0, p)
W = os.environ["QUAKE_WORKDIR"]; V3 = f"{W}/.cache/forecast_v3"; OUTF = f"{V3}/final"; os.makedirs(OUTF, exist_ok=True)
g = {}
exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
import final_run as fr, final as fn, learned as lr, ceiling as cg
ZN = g["ZN"]
ZP = pickle.load(open(f"{W}/.cache/forecast_v2/zones_prepared.pkl", "rb"))
A = pickle.load(open(f"{V3}/zone_m40.pkl", "rb"))
BLEND = json.load(open(f"{V3}/step7_blend.json")); WTS = tuple(BLEND["weights"]) if BLEND["keep"] else (1.0, 0.0, 0.0)
TINY = dict(learning_rate=0.05, max_iter=100, max_leaf_nodes=7, min_samples_leaf=300, l2_regularization=1.0)
t0 = time.time()
ZMF = {z: fn.full_model(g, z, A) for z in ZN}
spath = f"{OUTF}/S_settings.json"
if os.path.exists(spath):
    S = json.load(open(spath))
else:
    S = fr.fit_S(ZMF); json.dump(S, open(spath, "w"))
print(f"full models and S {time.time()-t0:.0f} s: s={S['s']:.4f} kappa={S['kappa']:.4f}", flush=True)
SLAB = cg.Slab(f"{W}/.cache/global/slab2/x/Slab2Distribute_Mar2018/Slab2_TXT")
GA = cg.GlobalActivity([fr.zone_cats(A, z)[0] for z in ZN])

# maps and basic ETAS per period
T73, T92 = fr.td("1973-01-01"), fr.td("1992-01-01")
MAPS = {"2020-2026": {z: ZP["MAPS"][z]["test"] for z in ZN}, "1992-1999": {}}
for z in ZN:
    zm = ZMF[z]; k = (zm.t >= T73) & (zm.t < T92)
    la, lo = zm.la[k], zm.lo[k]
    norm = np.sum(g["fin_gauss"](la, lo, 30.0, zm.poly))
    MAPS["1992-1999"][z] = (dict(kind="free", la=la, lo=lo, w=np.full(la.size, 1.0 / max(norm, 1e-9)), bw_sq=900.0), k.sum() / (T92 - T73))
ALPHA_B = float(g["basic"]["full"]["alpha"])


def basic_fns(z, delay):
    b = ZP["ZD"][z]["basic"]; zm = ZMF[z]
    w = np.exp(ALPHA_B * (zm.m - (g["ZMC"][z] - 0.05))); t = zm.t
    F = lambda x: (b["c"] ** (1 - b["p"]) - (x + b["c"]) ** (1 - b["p"])) / (b["p"] - 1)

    def rate(qt):
        out = np.full(len(qt), b["mu"])
        for i, q in enumerate(qt):
            s = t < q - delay
            out[i] += b["K"] * np.sum(w[s] * (q - t[s] + b["c"]) ** (-b["p"]))
        return out

    def comp(edges):
        out = np.zeros(len(edges) - 1)
        for i in range(len(edges) - 1):
            a_, b_ = edges[i], edges[i + 1]
            s = t < b_ - delay
            out[i] = b["mu"] * (b_ - a_) + b["K"] * np.sum(w[s] * (F(b_ - t[s]) - F(np.maximum(a_ - t[s], delay))))
        return out
    return rate, comp


RES = []
for dname, delay in DELAYS:
    t1 = time.time()
    tr_path = f"{OUTF}/train_{dname}.pkl"
    if os.path.exists(tr_path):
        DTR = pd.read_pickle(tr_path)
    else:
        DTR = fr.build_rows(g, ZMF, A, S, *fr.FIT_ALL, delay, 4.8, 7000, SLAB, GA); DTR.to_pickle(tr_path)
    with threadpool_limits(2):
        m, K = lr.fit(DTR, TINY)
        alpha = lr.alpha_for(lr.f_of(m, K, DTR), DTR)
    pickle.dump(dict(model=m, K=K, alpha=alpha), open(f"{OUTF}/G_{dname}.pkl", "wb"))
    print(f"[{dname}] trained on {len(DTR)} rows ({int(DTR.is_target.sum())} M5+), alpha={alpha:.3f}; {time.time()-t1:.0f} s", flush=True)
    for per, (T1, T2) in fr.PERIODS.items():
        te_path = f"{OUTF}/test_{per}_{dname}.pkl"
        if os.path.exists(te_path):
            DTE = pd.read_pickle(te_path)
        else:
            DTE = fr.build_rows(g, ZMF, A, S, T1, T2, delay, 4.8, 9000 if per == "1992-1999" else 11000, SLAB, GA); DTE.to_pickle(te_path)
        f_te = lr.f_of(m, K, DTE)
        ZDB = {z: basic_fns(z, delay) for z in ZN}
        for Mt in (6.0, 7.0):
            terms, n = fr.score_period(g, ZMF, ZDB, MAPS[per], S, DTE, f_te, alpha, WTS, T1, T2, delay, Mt=Mt)
            pickle.dump(dict(terms=terms, n=n), open(f"{OUTF}/terms_{per}_{dname}_M{int(Mt)}.pkl", "wb"))
            row = dict(delay=dname, period=per, Mt=Mt, n=int(n.sum()))
            for key in ("final", "SG", "S", "B_over_map"):
                gq, ci = fr.block_ci(terms[key], n)
                row[key] = gq; row[key + "_lo"] = ci[0]; row[key + "_hi"] = ci[1]
            RES.append(row)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    print(f"[{dname}] done in {time.time()-t1:.0f} s", flush=True)
R = pd.DataFrame(RES)
old = f"{OUTF}/results.csv"
if os.path.exists(old):
    R = pd.concat([pd.read_csv(old), R], ignore_index=True).drop_duplicates(["delay", "period", "Mt"], keep="last")
R.to_csv(old, index=False)
