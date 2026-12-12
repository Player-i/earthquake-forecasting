"""Checks of v4_final's model object (run as a cell; no test period is touched, nothing on a test period is
scored).
1. Code path on development data: V4Core built with the development G (dev_G_be.pkl) and the 2000-2009 BE at 1 hour,
   with the development rows' control rate and seed (r = 4.8, seed 3000), on 2010-2019, must reproduce the
   development BE x G exactly: ln rates at the 888 M6+ targets (features computed at the targets) against the
   rows' values, and expected counts per zone and block (the same controls) against RowsCorrected's.
2. The frozen object for each delay on the last 13 weeks of 2019 (inside the final fits' window): inputs built
   (not scored), finite ln rates, expected counts and Monte Carlo variances, and v4's expected M6+ total against
   BE's.
Writes .cache/forecast_v4/v4/final/check_final_object.json."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import os
os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, pickle, time
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0, REPO_ROOT + "/forecast_v4/v4")
import v4lib as v4
import v4_final as vf
import h2h

PARTS = globals().get("PARTS", (1, 2))
t0 = time.time()
lim = threadpool_limits(1)
C = vf.common()
g, A, ZN, BETA, MC = C["g"], C["A"], C["ZN"], C["BETA"], C["MC"]
out = {}
if 1 in PARTS:
    M = v4.be_models(g, A, "be", "2000_2009")
    bases = {z: v4.BEBase(M[z], v4.DL, g["BETA"][z]) for z in ZN}
    G = pickle.load(open(f"{v4.OUT}/dev_G_be.pkl", "rb"))
    core = vf.V4Core("core_dev", v4.DL, G, C, bases, None, r=4.8, seed=3000)
    D = pd.read_pickle(f"{v4.OUT}/dev_be_eval.pkl")
    T = pickle.load(open(f"{v4.OUT}/dev_terms_be.pkl", "rb"))
    rc = v4.RowsCorrected("rows_dev", bases, D, T["f"], T["alpha"], ZN, v4.DL)
    inp = h2h.build_inputs([core, rc], *h2h.DEV, v4.DL, A, ZN, BETA, MC, period="dev_2010_2019")
    a, b = inp.models["core_dev"], inp.models["rows_dev"]
    out["dev_code_path"] = dict(max_abs_logr_diff=float(np.max(np.abs(a["logr"] - b["logr"]))),
                                max_abs_E_diff=float(np.max(np.abs(a["E"] - b["E"]))), E_total_core=float(a["E"].sum()),
                                E_total_rows=float(b["E"].sum()), max_abs_V_diff=float(np.max(np.abs(a["V"] - b["V"]))))
    print("1.", out["dev_code_path"], f"{time.time()-t0:.0f} s", flush=True)
if 2 in PARTS:
    T1, T2 = h2h.td("2019-10-01"), h2h.td("2020-01-01")
    res = {}
    for dname, delay in v4.DELAYS.items():
        t1 = time.time()
        V4 = vf.build(delay)
        BEf = v4.BEH("BE", v4.be_models(g, A, "be", "2000_2019"))
        inp = h2h.build_inputs([V4, BEf], T1, T2, delay, A, ZN, BETA, MC, period="check_2019q4", verbose=False)
        m, e = inp.models["v4"], inp.models["BE"]
        Pt = np.exp(-BETA * (6.0 - MC))
        res[dname] = dict(n_targets=len(inp.targets), logr_finite=bool(np.isfinite(m["logr"]).all()),
                          E6_v4=float((Pt[:, None] * m["E"]).sum()), E6_BE=float((Pt[:, None] * e["E"]).sum()),
                          mc_sd_E6_v4=float(np.sqrt(((Pt ** 2)[:, None] * (m["V"] if m["V"] is not None else 0)).sum())),
                          mean_logr_v4_minus_BE=float(np.mean(m["logr"] - e["logr"])) if len(inp.targets) else None,
                          seconds=round(time.time() - t1))
        print("2.", dname, res[dname], flush=True)
    out["final_object_2019q4"] = res
json.dump(out, open(f"{vf.FINAL}/check_final_object{globals().get('TAGC', '')}.json", "w"), indent=1)
print(f"done {time.time()-t0:.0f} s")
