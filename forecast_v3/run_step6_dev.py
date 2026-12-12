"""Step 6 (development): stack the kept structural upgrades into S, train the hour-scale learned correction on
2000-2009 with S as offset, and score S and S x G against the 2000-2009 baseline B on 2010-2019 (M6+, 1-hour
delay). Run as a cell: exec(open(...).read()) with W set."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")) if "__file__" in globals() else _os.getcwd())
import os, sys, json, pickle, time
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
for p in [REPO_ROOT + "/forecast_v3", REPO_ROOT + "/forecast_v2", REPO_ROOT + "/etasfast", REPO_ROOT + "/slowslip", REPO_ROOT + "/aicat"]:
    if p not in sys.path:
        sys.path.insert(0, p)
W = os.environ["QUAKE_WORKDIR"]
g = {}
exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
import variants as vr, steps345 as s5, ceiling as cg, engine as eng, learned as lr, evaluate as evl
ZN = g["ZN"]; V3 = f"{W}/.cache/forecast_v3"
FITS0 = pickle.load(open(f"{V3}/fits_2000_2009.pkl", "rb"))
A = pickle.load(open(f"{V3}/zone_m40.pkl", "rb"))
FT = pickle.load(open(f"{V3}/steps345_fits.pkl", "rb"))
DEV = pd.read_csv(f"{V3}/steps345_dev_results.csv").set_index("variant")
KEEP = {v: bool(DEV.loc[v, "lo"] > 1.0) for v in ("step3", "step4", "step5")}
print("kept on 2010-2019:", KEEP, flush=True)
DL = 1.0 / 24.0

t0 = time.time(); ZM = {}
for z in ZN:
    f = FITS0[z]; mc = f["mc"]; ids = set(g["zone_events"](z).id)
    a = A[z]; a = a[(a.magnitude < mc - 0.05) & (a.magnitude >= 3.95) & (a.t >= 0) & (~a.id.isin(ids))]
    sub = dict(t=a.t.to_numpy(), la=a.latitude.to_numpy(), lo=a.longitude.to_numpy(), m=a.magnitude.to_numpy())
    ZM[z] = vr.ZoneModel(g, z, f["theta"], f["bg_la"], f["bg_lo"], f["pbg"] / f["T"], f["bw_sq"], mc, g["BETA"][z], sub=sub)

# ---- global settings of S (joint s, kappa refit at the kept w1 when steps 3 and 4 are both kept) ----
w1 = FT["F4"]["w1"] if KEEP["step4"] else 0.0
if KEEP["step3"]:
    P = []
    for z in ZN:
        zm = ZM[z]; qt, qla, qlo = s5.fit_targets(zm)
        P.append(dict(mu=zm.mu(qla, qlo), tm=zm.trig(qt, qla, qlo, 0.0, w1=w1), ts=zm.trig(qt, qla, qlo, 0.0, which="sub"),
                      bgL=zm.bg_day * (s5.FIT2 - s5.FIT1), cm=zm.comp_window(s5.FIT1, s5.FIT2, 0.0, w1=w1),
                      cs=zm.comp_window(s5.FIT1, s5.FIT2, 0.0, which="sub")))
    J = s5.fit_sub(P); s_sub, kappa = J["s"], J["kappa"]
elif KEEP["step4"]:
    s_sub, kappa = 0.0, FT["F4"]["kappa"]
else:
    s_sub, kappa = 0.0, 1.0
theta_bg = FT["F5"]["theta"] if KEEP["step5"] else None
SET = dict(w1=w1, s=s_sub, kappa=kappa, theta_bg=None if theta_bg is None else list(map(float, theta_bg)), keep=KEEP)
print("S settings:", SET, f"({time.time()-t0:.0f} s)", flush=True)

SLAB = cg.Slab(f"{W}/.cache/global/slab2/x/Slab2Distribute_Mar2018/Slab2_TXT")


def covariates(z, la, lo, t_end):
    zm = ZM[z]; a = A[z]; old = a[a.t < t_end]
    lon_real = ((lo + zm.L0 + 180) % 360) - 180
    dep, dip, dist = SLAB(la, lon_real)
    has = np.isfinite(dep).astype(float)
    xq = eng._xyz(la, lo)
    o45 = old[old.magnitude >= 4.45]; o6 = old[old.magnitude >= 5.95]
    n45 = np.zeros(len(la)); mom6 = np.zeros(len(la))
    if len(o45):
        tr = cKDTree(eng._xyz(o45.latitude.to_numpy(), o45.longitude.to_numpy()))
        n45 = np.array([len(x) for x in tr.query_ball_point(xq, 2 * np.sin(50.0 / (2 * 6371.0)))], float)
    if len(o6):
        tr6 = cKDTree(eng._xyz(o6.latitude.to_numpy(), o6.longitude.to_numpy())); mo = 10 ** (1.5 * (o6.magnitude.to_numpy() - 6.0))
        mom6 = np.array([mo[x].sum() for x in tr6.query_ball_point(xq, 2 * np.sin(100.0 / (2 * 6371.0)))])
    return np.column_stack([has, np.nan_to_num(dep) / 100.0, np.nan_to_num(dip) / 45.0, np.log10(dist + 10.0) / 3.0,
                            np.log10(1.0 + n45) / 3.0, np.log10(1.0 + mom6) / 3.0])


rng_bg = np.random.default_rng(5)
NORM = {}
if theta_bg is not None:
    for z in ZN:
        bla, blo = s5.bg_draws(ZM[z], rng_bg)
        NORM[z] = float(np.exp(covariates(z, bla, blo, s5.FIT2) @ theta_bg).mean())


def stacked_for(z):
    zm = ZM[z]

    def f(qt, qla, qlo):
        mu = zm.mu(qla, qlo)
        if theta_bg is not None:
            mu = mu * np.exp(covariates(z, qla, qlo, s5.FIT2) @ theta_bg) / NORM[z]
        tr = zm.trig(qt, qla, qlo, DL, w1=w1)
        if s_sub > 0:
            tr = tr + s_sub * zm.trig(qt, qla, qlo, DL, which="sub")
        return mu, mu + kappa * tr
    return f


def cats(z):
    a = A[z]
    c45 = a[a.magnitude >= 4.45]; c40 = a[a.magnitude >= 3.95]
    mk = lambda c: dict(t=c.t.to_numpy(), la=c.latitude.to_numpy(), lo=c.longitude.to_numpy(), m=c.magnitude.to_numpy(),
                        dep=c.depth.to_numpy(dtype=float), id=c.id.to_numpy())
    return mk(c45), mk(c40)


GA = cg.GlobalActivity([cats(z)[0] for z in ZN])


def build(T1, T2, r, seed):
    parts = []
    for zi, z in enumerate(ZN):
        c45, c40 = cats(z)
        parts.append(lr.rows_for_zone(g, zi, ZM[z], stacked_for(z), c45, c40, T1, T2, DL, r, np.random.default_rng(seed + zi), SLAB, GA))
    return pd.concat(parts, ignore_index=True)


t0 = time.time()
DTR = build(s5.FIT1, s5.FIT2, 4.8, 2000)
DEVD = build(s5.EV1, s5.EV2, 4.8, 3000)
DTR.to_pickle(f"{V3}/step6_train_2000_2009.pkl"); DEVD.to_pickle(f"{V3}/step6_eval_2010_2019.pkl")
print(f"datasets: train {len(DTR)} rows ({int(DTR.is_target.sum())} M5+), eval {len(DEVD)} rows ({int((DEVD.mag >= 5.95).sum())} M6+); {time.time()-t0:.0f} s", flush=True)
json.dump(SET, open(f"{V3}/step6_S_settings.json", "w"))
