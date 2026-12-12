"""v4 development, step 4 (stacking inputs; run as a cell: set ROWS = list of (base, row-file tag) first, e.g.
[("be", ""), ("nandan", "")]). ln rates of the challengers B, S, ETAS-STAI, Nandan-style and BE (2000-2009 fits,
1-hour delay) at every row of a base's development rows (training 2000-2009 and evaluation 2010-2019), for G's
stacking features ln(rate_X / rate_B). Writes .cache/forecast_v4/v4/dev_{base}{tag}_{train|eval}_lr.pkl."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import os
os.environ["OMP_NUM_THREADS"] = "1"
import sys, time
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0, REPO_ROOT + "/forecast_v4/v4")
import v4lib as v4

ROWS = globals().get("ROWS", [("be", ""), ("nandan", "")])
CORR = f"{v4.W}/.cache/forecast_v4/corr"
t0 = time.time()
with threadpool_limits(1):
    C = v4.load_common()
    g, A, ZN = C["g"], C["A"], C["ZN"]
    Sb, Bb, SS = v4.dev_S_B(g, A)
    MODELS = {"B": Bb, "S": Sb}
    for fam, nm in (("stai", "STAI"), ("nandan", "ND"), ("be", "BE")):
        M = v4.be_models(g, A, fam, "2000_2009")
        MODELS[nm] = {z: v4.BEBase(M[z], v4.DL, g["BETA"][z]) for z in ZN}
    print(f"models {time.time()-t0:.0f} s", flush=True)
    for base, tag in ROWS:
        for lab in ("train", "eval"):
            path = f"{CORR}/dev_{lab}{tag}.pkl" if base == "S" else f"{v4.OUT}/dev_{base}{tag}_{lab}.pkl"
            D = pd.read_pickle(path)
            LR = v4.log_rates_at(D, MODELS, ZN, v4.DL)
            LR.to_pickle(f"{v4.OUT}/dev_{base}{tag}_{lab}_lr.pkl")
            own = {"be": "BE", "nandan": "ND", "S": "S"}[base]
            dif = np.abs(LR[own].to_numpy() - np.log(D.lam_base.to_numpy()))
            print(f"[{base}{tag} {lab}] {len(D)} rows; max |ln rate_{own} - ln lam_base| = {dif.max():.2e}; "
                  f"{time.time()-t0:.0f} s", flush=True)
print(f"done {time.time()-t0:.0f} s")
