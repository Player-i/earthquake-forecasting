"""corr development, part 1 (run as a cell: exec(open(...).read())).
Bases S and B from the 2000-2009 strong-ETAS refits with the development (s, kappa); the sampler check (yearly
control counts / r against the base's analytic expected counts, by source); rows for training (2000-2009) and
evaluation (2010-2019) at the 1-hour delay, controls drawn from S; S over B on 2010-2019, exact.
Writes .cache/forecast_v4/corr/{dev_train.pkl, dev_eval.pkl, dev_sampler_check.csv, dev_SB_terms.pkl}."""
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
R_CTL = float(globals().get("R_CTL", 4.8))
TAG = globals().get("TAG", "")
SEED_TR, SEED_EV = int(globals().get("SEED_TR", 2000)), int(globals().get("SEED_EV", 3000))
FITS0 = pickle.load(open(f"{V3}/fits_2000_2009.pkl", "rb"))
A = pickle.load(open(f"{V3}/zone_m40.pkl", "rb"))
SS = json.load(open(f"{V3}/step6_S_settings.json"))
FT = pickle.load(open(f"{V3}/steps345_fits.pkl", "rb"))
print("development (s, kappa):", SS["s"], SS["kappa"], "| steps345 F3:", {k: FT["F3"][k] for k in FT["F3"] if k in ("s", "kappa")}, flush=True)

t0 = time.time()
with threadpool_limits(1):
    BASES = cr.dev_bases(g, A, FITS0, SS["s"], SS["kappa"])
S = {z: BASES[z][0] for z in ZN}
B = {z: BASES[z][1] for z in ZN}
TG = {z: dict(t=S[z].zm.t, la=S[z].zm.la, lo=S[z].zm.lo, m=S[z].zm.m) for z in ZN}
CATS = {z: cr.zone_cats(A, z) for z in ZN}
SLAB = cg.Slab(f"{W}/.cache/global/slab2/x/Slab2Distribute_Mar2018/Slab2_TXT")
GA = cg.GlobalActivity([CATS[z][0] for z in ZN])
print(f"bases, catalogues, slab: {time.time()-t0:.0f} s", flush=True)

# ---- S over B on 2010-2019 at 1 hour, exact -------------------------------------------------------------
EDG = cr.block_bounds(cr.EV1, cr.EV2)
if not os.path.exists(f"{OUT}/dev_SB_terms.pkl"):
    dS = np.zeros(EDG.size - 1); nS = np.zeros(EDG.size - 1)
    for z in ZN:
        d, n = cr.exact_terms(S[z], B[z], TG[z], EDG, DL)
        dS += d; nS += n
    pickle.dump(dict(dS=dS, nS=nS, edges=EDG), open(f"{OUT}/dev_SB_terms.pkl", "wb"))
    print("S over B 2010-2019 (exact):", cr.summarize("S/B", dS, nS), f"{time.time()-t0:.0f} s", flush=True)

# ---- rows ---------------------------------------------------------------------------------------------
def logz(zi, z, n):
    if zi % 10 == 0:
        print(f"  zone {zi} {z}: {n} rows, {time.time()-t0:.0f} s", flush=True)

with threadpool_limits(1):
    DTR, CTR = cr.build_rows(S, TG, cr.FIT1, cr.FIT2, DL, R_CTL, SEED_TR, CATS, SLAB, GA, zones=ZN, log=logz)
    DTR.to_pickle(f"{OUT}/dev_train{TAG}.pkl")
    print(f"train rows {len(DTR)} ({int(DTR.is_target.sum())} M5+), {time.time()-t0:.0f} s", flush=True)
    DEV, CEV = cr.build_rows(S, TG, cr.EV1, cr.EV2, DL, R_CTL, SEED_EV, CATS, SLAB, GA, zones=ZN, log=logz)
    DEV.to_pickle(f"{OUT}/dev_eval{TAG}.pkl")
    print(f"eval rows {len(DEV)} ({int((DEV.is_target & (DEV.mag >= 5.95)).sum())} M6+), {time.time()-t0:.0f} s", flush=True)

# ---- sampler check: yearly control counts / r against the analytic expected counts, by source ----------
rows = []
for (T1, T2, D, CT) in ((cr.FIT1, cr.FIT2, DTR, CTR), (cr.EV1, cr.EV2, DEV, CEV)):
    jan1 = [cr.td(f"{y}-01-01") for y in range(1990, 2030)]
    edges = np.array([T1] + [x for x in jan1 if T1 + 3 < x < T2 - 3] + [T2])
    ny = edges.size - 1
    Ebg, Emain, Esub = np.zeros(ny), np.zeros(ny), np.zeros(ny)
    Nbg, Nmain, Nsub, NL = np.zeros(ny), np.zeros(ny), np.zeros(ny), np.zeros(ny)
    for zi, z in enumerate(ZN):
        zm = S[z].zm
        Ebg += zm.bg_day * np.diff(edges)
        Emain += S[z].kappa * np.diff(zm.comp_bounds(edges, DL))
        Esub += S[z].kappa * S[z].s * np.diff(zm.comp_bounds(edges, DL, which="sub"))
        c = D[(D.zone == zi) & (~D.is_target)]
        yi = np.clip(np.searchsorted(edges, c.t.to_numpy(), side="right") - 1, 0, ny - 1)
        src = c.src.to_numpy()
        Nbg += np.bincount(yi[src == -1], minlength=ny)
        Nmain += np.bincount(yi[src == 0], minlength=ny)
        Nsub += np.bincount(yi[src == 1], minlength=ny)
        NL += np.bincount(yi, weights=c.L.to_numpy(), minlength=ny)
    for i in range(ny):
        E = Ebg[i] + Emain[i] + Esub[i]
        N = Nbg[i] + Nmain[i] + Nsub[i]
        rows.append(dict(start=float(edges[i]), year=int(pd.Timestamp(cr.D0 + pd.Timedelta(days=float(edges[i]))).year),
                         days=float(edges[i + 1] - edges[i]), E_total=E, ctl_over_r=N / R_CTL, ratio_total=N / R_CTL / E,
                         ctl_times_L=NL[i], ratio_L=NL[i] / E,
                         E_bg=Ebg[i], ratio_bg=Nbg[i] / R_CTL / Ebg[i], E_main=Emain[i], ratio_main=Nmain[i] / R_CTL / Emain[i],
                         E_sub=Esub[i], ratio_sub=(Nsub[i] / R_CTL / Esub[i]) if Esub[i] > 0 else np.nan, n_ctl=int(N),
                         binom_sd=float(np.sqrt(N) / max(N, 1))))
CHK = pd.DataFrame(rows)
CHK.to_csv(f"{OUT}/dev_sampler_check{TAG}.csv", index=False)
pd.set_option("display.width", 200)
print(CHK[["year", "E_total", "ctl_over_r", "ratio_total", "ratio_L", "ratio_bg", "ratio_main", "ratio_sub", "binom_sd"]].round(4).to_string(index=False))
lost = {k: sum(v["n_req"] - v["n"] for v in C.values()) for k, C in (("train", CTR), ("eval", CEV))}
print("controls not placed (of requested):", lost, "| requested:", sum(v["n_req"] for v in CTR.values()), sum(v["n_req"] for v in CEV.values()))
print(f"done {time.time()-t0:.0f} s")
