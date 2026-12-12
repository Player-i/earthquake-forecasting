"""Step 7 (development): blend S x G with basic ETAS and the map, weights fitted on 2010-2016 (M6+, 1-hour
delay), checked on 2017-2019. Kept only if the 2017-2019 gain over S x G is above 1. Run as a cell."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")) if "__file__" in globals() else _os.getcwd())
import os, sys, json, pickle, time
import numpy as np, pandas as pd
from scipy.optimize import minimize
for p in [REPO_ROOT + "/forecast_v3", REPO_ROOT + "/forecast_v2", REPO_ROOT + "/etasfast", REPO_ROOT + "/slowslip", REPO_ROOT + "/aicat"]:
    if p not in sys.path:
        sys.path.insert(0, p)
W = os.environ["QUAKE_WORKDIR"]; V3 = f"{W}/.cache/forecast_v3"
g = {}
exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
import engine as eng, score as sc, steps345 as s5, evaluate as evl
ZP = pickle.load(open(f"{W}/.cache/forecast_v2/zones_prepared.pkl", "rb"))
ZN = g["ZN"]; DL = 1.0 / 24.0
DEVD = pd.read_pickle(f"{V3}/step6_eval_2010_2019.pkl")
T6 = pickle.load(open(f"{V3}/step6_dev_terms.pkl", "rb")); f_ev, alpha = T6["terms"]["f_ev"], T6["terms"]["alpha"]
wk = s5.weeks(); NW = wk.size; bounds = np.r_[wk, wk[-1] + 7.0]
DEVD = DEVD.assign(f=f_ev)
tg = DEVD[DEVD.is_target & (DEVD.mag >= 5.95)].copy()
ct = DEVD[~DEVD.is_target].copy()
# per target: S x G rate, basic ETAS rate, map rate (all M >= mc units); per week: expected M6+ counts
lamSG = (tg.lamS * np.exp(tg.f + alpha)).to_numpy()
lam_b = np.zeros(len(tg)); lam_m = np.zeros(len(tg))
Eb = np.zeros(NW); Em = np.zeros(NW)
for zi, z in enumerate(ZN):
    zd = ZP["ZD"][z]; smap, cref = ZP["MAPS"][z]["fit"]
    Pt6 = np.exp(-zd["beta"] * (6.0 - zd["mc"]))
    rate_b, Cb = eng.basic_rates(zd, bounds, delay=DL)
    Eb += Pt6 * (zd["basic"]["mu"] * 7.0 + np.diff(Cb)); Em += Pt6 * cref * 7.0
    k = (tg.zone == zi).to_numpy()
    if k.any():
        u = g["bg_density"](smap, tg.la.to_numpy()[k], tg.lo.to_numpy()[k])
        idx = np.searchsorted(zd["t"], tg.t.to_numpy()[k])
        assert np.allclose(zd["t"][idx], tg.t.to_numpy()[k])
        lam_b[k] = (rate_b[idx] - zd["basic"]["mu"] + zd["basic"]["mu"]) * u
        lam_m[k] = cref * u
w_t = np.clip(np.floor((tg.t.to_numpy() - s5.EV1) / 7.0).astype(int), 0, NW - 1)
w_c = np.clip(np.floor((ct.t.to_numpy() - s5.EV1) / 7.0).astype(int), 0, NW - 1)
ESG = np.bincount(w_c, weights=(ct.Pt6 * ct.Lam_over_n * ct.ratio * np.exp(ct.f + alpha)).to_numpy(), minlength=NW)
n_w = np.bincount(w_t, minlength=NW).astype(float)


def weekly(wts):
    ws, wb, wm = wts
    lam = ws * lamSG + wb * lam_b + wm * lam_m
    d = np.bincount(w_t, weights=np.log(lam / lamSG), minlength=NW)
    return d - ((ws - 1.0) * ESG + wb * Eb + wm * Em)


fitw = wk < sc.B_CHECK; chkw = ~fitw


def nll(x):
    e = np.exp(np.r_[0.0, x]); wts = e / e.sum()
    return -weekly(wts)[fitw].sum()


r = minimize(nll, np.array([-3.0, -3.0]), method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-6))
e = np.exp(np.r_[0.0, r.x]); WTS = e / e.sum()
d = weekly(WTS)
g_fit = np.exp(d[fitw].sum() / n_w[fitw].sum()); g_chk, ci_chk = evl.block_ci(d[chkw], n_w[chkw])
keep = bool(g_chk > 1.0)
print(f"blend weights (S x G, basic ETAS, map): {np.round(WTS, 5)}; 2010-2016 x{g_fit:.4f}; 2017-2019 x{g_chk:.4f} ({ci_chk[0]:.4f} to {ci_chk[1]:.4f}); keep {keep}")
json.dump(dict(weights=list(map(float, WTS)), fit=float(g_fit), check=float(g_chk), check_ci=ci_chk, keep=keep), open(f"{V3}/step7_blend.json", "w"))
pickle.dump(dict(d_blend=d, n=n_w), open(f"{V3}/step7_dev_terms.pkl", "wb"))
