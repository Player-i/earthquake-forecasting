"""Collect the frozen test results for every delay from the saved block terms, and run the post-hoc checks
(posthoc.py) on the saved models and test rows. Run as a cell; writes final/results_all.csv and
final/posthoc.csv."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")) if "__file__" in globals() else _os.getcwd())
DELAYS = []
exec(open(REPO_ROOT + "/forecast_v3/run_final.py").read())
import posthoc as ph

ALL = [("instant", 0.0), ("10min", 10 / 1440), ("1h", 1 / 24), ("1d", 1.0)]
pre, post = [], []
for dname, delay in ALL:
    Gd = pickle.load(open(f"{OUTF}/G_{dname}.pkl", "rb"))
    m, K, alpha = Gd["model"], Gd["K"], Gd["alpha"]
    ZDB = {z: basic_fns(z, delay) for z in ZN}
    for per, (T1, T2) in fr.PERIODS.items():
        DTE = pd.read_pickle(f"{OUTF}/test_{per}_{dname}.pkl")
        f_te = lr.f_of(m, K, DTE)
        for Mt in (6.0, 7.0):
            d = pickle.load(open(f"{OUTF}/terms_{per}_{dname}_M{int(Mt)}.pkl", "rb"))
            terms, n = d["terms"], d["n"]
            row = dict(delay=dname, period=per, Mt=Mt, n=int(n.sum()))
            for key in ("final", "SG", "S", "B_over_map"):
                gq, ci = fr.block_ci(terms[key], n)
                row[key] = gq; row[key + "_lo"] = ci[0]; row[key + "_hi"] = ci[1]
            pre.append(row)
            o = ph.score_period_sn(g, ZMF, ZDB, MAPS[per], S, DTE, f_te, alpha, WTS, T1, T2, delay, Mt=Mt)
            prow = dict(delay=dname, period=per, Mt=Mt, n=int(n.sum()), alpha=alpha,
                        mc_se_SG_nats_per_quake=float(np.sqrt(o["SG_mcvar"].sum()) / n.sum()),
                        worst_block_SG_prereg=float(terms["SG"].min()))
            for key in ("SG_sn", "final_sn", "const"):
                gq, ci = fr.block_ci(o[key], n)
                prow[key] = gq; prow[key + "_lo"] = ci[0]; prow[key + "_hi"] = ci[1]
            post.append(prow)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in prow.items()}, flush=True)
pd.DataFrame(pre).to_csv(f"{OUTF}/results_all.csv", index=False)
pd.DataFrame(post).to_csv(f"{OUTF}/posthoc.csv", index=False)
