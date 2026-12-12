
import os, json, glob, time, ctypes, subprocess, numpy as np, pandas as pd, shapely
from shapely.geometry import Polygon
from etas.inversion import _time_integral
G = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "global"); Z = f"{G}/zones"; FITS = f"{Z}/fits"; SC = f"{Z}/scores"
os.makedirs(SC, exist_ok=True)
E_DIR = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas")
zones = json.load(open(f"{Z}/zones.json")); zt = pd.read_csv(f"{Z}/zone_table.csv")
safe = lambda z: z.replace("/", "-").replace("\\", "_").replace("#", "_")
ZMC = zt.set_index("zone").mc.to_dict(); ZN = list(zones.keys())
for so, src in (("libst.so", "st_etas.c"), ("libetas.so", "etas.c")):
    if not os.path.exists(f"{E_DIR}/{so}"):
        subprocess.run(["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-o", f"{E_DIR}/{so}", f"{E_DIR}/{src}", "-lm"], check=True)
st = ctypes.CDLL(f"{E_DIR}/libst.so"); lib = ctypes.CDLL(f"{E_DIR}/libetas.so")
dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"); ci, cd = ctypes.c_int, ctypes.c_double
st.st_rate.argtypes = [ci, dp, dp, dp, ci, dp, dp, dp, dp] + [cd] * 9 + [dp]
st.st_window.argtypes = [ci, dp, cd, dp, dp, ci, dp, dp, dp, dp] + [cd] * 9 + [dp]
st.gauss_density.argtypes = [ci, dp, dp, ci, dp, dp, dp, cd, cd, dp]
lib.etas_window.argtypes = [ci, dp, cd, ci, dp, dp, cd, cd, dp]
lib.etas_rate.argtypes = [ci, dp, ci, dp, dp, cd, cd, dp]
REARTH = 6.3781e3
C_ = lambda x: np.ascontiguousarray(x, dtype=np.float64)
def P(par):
    return (10 ** par["log10_k0"], par["a"], 10 ** par["log10_c"], par["omega"], 10 ** par["log10_tau"], 10 ** par["log10_d"], par["gamma"], par["rho"])
def rate(qt, qla, qlo, t, la, lo, mp, par):
    out = np.empty(len(qt)); st.st_rate(len(qt), C_(qt), C_(np.radians(qla)), C_(np.radians(qlo)), len(t), C_(t), C_(np.radians(la)), C_(np.radians(lo)), C_(mp), *P(par), REARTH, out); return out
def window(t0, h, qla, qlo, t, la, lo, mp, par):
    out = np.empty(len(t0)); st.st_window(len(t0), C_(t0), h, C_(np.radians(qla)), C_(np.radians(qlo)), len(t), C_(t), C_(np.radians(la)), C_(np.radians(lo)), C_(mp), *P(par), REARTH, out); return out
D0 = pd.Timestamp("1990-01-01")
tday = lambda s: (pd.Timestamp(s) - D0) / pd.Timedelta(days=1)
T0d, T1d_, T2d_ = tday("2000-01-01"), tday("2015-01-01"), tday("2020-01-01")
_ev_cache = {}
def zone_events(zname):
    if zname not in _ev_cache:
        c = pd.read_csv(f"{Z}/cat_{safe(zname)}.csv", parse_dates=["time"]); c["magnitude"] = np.round(c.magnitude, 1)
        c = c[c.magnitude >= ZMC[zname] - 1e-9].copy(); c["t"] = (c.time - D0) / pd.Timedelta(days=1)
        _ev_cache[zname] = c.sort_values("t").reset_index(drop=True)
    return _ev_cache[zname]
def fin_kernel(la, lo, D2, rho, poly, K=64, seed=0):
    rng = np.random.default_rng(seed); n = len(la); u = rng.random((n, K)); th = rng.random((n, K)) * 2 * np.pi
    r = np.sqrt(D2[:, None] * ((1 - u) ** (-1 / rho) - 1))
    pla = la[:, None] + r * np.cos(th) / 111.195; plo = lo[:, None] + r * np.sin(th) / (111.195 * np.cos(np.radians(la[:, None])))
    return shapely.contains_xy(poly, pla.ravel(), plo.ravel()).reshape(n, K).mean(1)
def fin_gauss(la, lo, bw, poly, K=64, seed=1):
    rng = np.random.default_rng(seed); n = len(la)
    pla = la[:, None] + rng.normal(0, bw, (n, K)) / 111.195; plo = lo[:, None] + rng.normal(0, bw, (n, K)) / (111.195 * np.cos(np.radians(la[:, None])))
    return shapely.contains_xy(poly, pla.ravel(), plo.ravel()).reshape(n, K).mean(1)
def background_model(pj, fit_dir):
    if not pj.get("free_background"):
        return dict(kind="const", mu=10 ** pj["final_parameters"]["log10_mu"])
    tb = pd.read_csv(f"{fit_dir}/trig_and_bg_probs_{pj['id']}.csv")
    return dict(kind="free", la=tb.latitude.to_numpy(), lo=tb.longitude.to_numpy(),
                w=tb.P_background.to_numpy() * tb.zeta_plus_1.to_numpy() / pj["timewindow_length"], bw_sq=pj["bw_sq"])
def bg_density(bm, qla, qlo):
    if bm["kind"] == "const":
        return np.full(len(qla), bm["mu"])
    out = np.empty(len(qla)); st.gauss_density(len(qla), C_(np.radians(qla)), C_(np.radians(qlo)), len(bm["la"]), C_(np.radians(bm["la"])), C_(np.radians(bm["lo"])), C_(bm["w"]), bm["bw_sq"], REARTH, out); return out
def bg_integral(bm, poly, area, dt):
    if bm["kind"] == "const":
        return bm["mu"] * area * dt
    return np.sum(bm["w"] * fin_gauss(bm["la"], bm["lo"], np.sqrt(bm["bw_sq"]), poly)) * dt
def F_all(x, c, p):
    q = p - 1.0; L1, L0 = np.log(x + c), np.log(c)
    if abs(q) < 1e-6:
        F = L1 - L0; Fp = -(L1 ** 2 - L0 ** 2) / 2
    else:
        F = (np.exp(-q * L0) - np.exp(-q * L1)) / q; Fp = (-L0 * np.exp(-q * L0) + L1 * np.exp(-q * L1)) / q - F / q
    return F, np.exp(-p * L1) - np.exp(-p * L0), Fp
def EG(beta_, x, Mp):
    dB = beta_ - x
    return beta_ / dB * (1 - np.exp(-dB * Mp)) / (1 - np.exp(-beta_ * Mp)) if abs(dB) > 1e-9 else beta_ * Mp / (1 - np.exp(-beta_ * Mp))
NB = 28; DELTA = 7.0 / NB
def cascade_matrix_fn(tint, Eprod):
    A = np.zeros((NB, NB)); us = (np.arange(16) + 0.5) / 16 * DELTA
    for i in range(NB):
        for k in range(i, NB):
            lo_ = np.maximum(k * DELTA - (i * DELTA + us), 0.0); hi_ = (k + 1) * DELTA - (i * DELTA + us)
            A[k, i] = Eprod * np.mean(tint(lo_, hi_))
    return A
class StrongZone:
    def __init__(self, z, pj, fit_dir):
        self.z, self.pj = z, pj; par = pj["final_parameters"]; self.par = par; mc_min = pj["m_ref"] - pj["delta_m"] / 2
        ev = zone_events(z); self.poly = Polygon(zones[z]["coords"])
        self.tj, self.la, self.lo = ev.t.to_numpy(), ev.latitude.to_numpy(), ev.longitude.to_numpy(); self.mp = ev.magnitude.to_numpy() - mc_min
        k0, a_, c_, om, tau, d_, gm, rh = P(par); self.tp = (c_, om, tau)
        D2 = d_ * np.exp(gm * self.mp); self.fin = fin_kernel(self.la, self.lo, D2, rh, self.poly, K=128)
        self.prod = k0 * np.exp(a_ * self.mp) * np.pi * D2 ** (-rh) / rh * self.fin
        self.bm = background_model(pj, fit_dir); self.bg_day = bg_integral(self.bm, self.poly, pj["area"], 1.0)
        Eprod = k0 * EG(pj["beta"], a_ - rh * gm, 9.5 - mc_min) * np.pi * d_ ** (-rh) / rh * np.mean(self.fin)
        self.IA = np.linalg.inv(np.eye(NB) - cascade_matrix_fn(lambda lo_, hi_: _time_integral(c_, om, tau, lo_, hi_), Eprod))
    def week(self, s0, recent=60.0):
        c_, om, tau = self.tp; n = np.searchsorted(self.tj, s0); r0 = np.searchsorted(self.tj, s0 - recent)
        old = np.sum(self.prod[:r0] * _time_integral(c_, om, tau, s0 - self.tj[:r0], s0 - self.tj[:r0] + 7)) if r0 else 0.0
        Dd = np.full(NB, self.bg_day * DELTA + old / NB)
        if n > r0:
            dt = s0 - self.tj[r0:n]
            for b in range(NB):
                Dd[b] += np.sum(self.prod[r0:n] * _time_integral(c_, om, tau, dt + b * DELTA, dt + (b + 1) * DELTA))
        N = self.IA @ Dd
        return N.sum() / Dd.sum(), N.sum()
bjs = json.load(open(f"{Z}/basic_etas_and_beta.json"))
basic = {k: {kk: (np.array(vv) if isinstance(vv, list) else vv) for kk, vv in v.items()} for k, v in bjs["basic"].items()}
BETA = bjs["beta"]
class BasicZone:
    def __init__(self, z, b):
        ev = zone_events(z); zi = ZN.index(z); self.b = b
        self.tj = ev.t.to_numpy(); self.w = np.exp(b["alpha"] * (ev.magnitude.to_numpy() - (ZMC[z] - 0.05))); self.mu = b["mu"][zi]
        self.tint = lambda lo_, hi_: F_all(hi_, b["c"], b["p"])[0] - F_all(lo_, b["c"], b["p"])[0]
        Eprod = b["K"] * EG(BETA[z], b["alpha"], 9.5 - (ZMC[z] - 0.05))
        self.IA = np.linalg.inv(np.eye(NB) - cascade_matrix_fn(self.tint, Eprod))
    def week(self, s0, recent=60.0):
        n = np.searchsorted(self.tj, s0); r0 = np.searchsorted(self.tj, s0 - recent); K = self.b["K"]
        old = K * np.sum(self.w[:r0] * self.tint(s0 - self.tj[:r0], s0 - self.tj[:r0] + 7)) if r0 else 0.0
        Dd = np.full(NB, self.mu * DELTA + old / NB)
        if n > r0:
            dt = s0 - self.tj[r0:n]
            for bb in range(NB):
                Dd[bb] += K * np.sum(self.w[r0:n] * self.tint(dt + bb * DELTA, dt + (bb + 1) * DELTA))
        N = self.IA @ Dd
        return N.sum() / Dd.sum(), N.sum()
SMOOTH = {}
for _z in ZN:
    _ev = zone_events(_z); _tr = _ev[(_ev.t >= T0d) & (_ev.t < T2d_)]
    SMOOTH[_z] = dict(la=_tr.latitude.to_numpy(), lo=_tr.longitude.to_numpy(), n=len(_tr))
def smooth_map(z, t_end_d, bw=30.0):
    ev = zone_events(z); trn = ev[(ev.t >= T0d) & (ev.t < t_end_d)]; poly = Polygon(zones[z]["coords"])
    norm = np.sum(fin_gauss(trn.latitude.to_numpy(), trn.longitude.to_numpy(), bw, poly))
    return dict(kind="free", la=trn.latitude.to_numpy(), lo=trn.longitude.to_numpy(), w=np.full(len(trn), 1.0 / max(norm, 1e-9)), bw_sq=bw ** 2)
S0w = tday("2010-01-01"); W = int((tday("2026-12-10") - S0w) // 7); sw = S0w + 7 * np.arange(W)
def score_zone_final(z, pj, fit_dir, Mts=(6.0, 7.0)):
    szn = StrongZone(z, pj, fit_dir); bzn = BasicZone(z, basic["full"])
    CFs, Cs, CFb, Cb = np.zeros(W), np.zeros(W), np.zeros(W), np.zeros(W)
    for w in range(W):
        CFs[w], Cs[w] = szn.week(sw[w]); CFb[w], Cb[w] = bzn.week(sw[w])
    C_ref = np.full(W, SMOOTH[z]["n"] / (T2d_ - T0d) * 7); smap = smooth_map(z, T2d_)
    ev = zone_events(z); mp = szn.mp; rows, det = [], []
    for Mt in Mts:
        tg = ev[(ev.magnitude >= Mt) & (ev.t >= S0w) & (ev.t < S0w + 7 * W)]
        wk = ((tg.t.to_numpy() - S0w) // 7).astype(int)
        if len(tg):
            trig = window(sw[wk], 7.0, tg.latitude.to_numpy(), tg.longitude.to_numpy(), szn.tj, szn.la, szn.lo, mp, szn.par)
            L_s = (bg_density(szn.bm, tg.latitude.to_numpy(), tg.longitude.to_numpy()) * 7 + trig) * CFs[wk]
            u = bg_density(smap, tg.latitude.to_numpy(), tg.longitude.to_numpy()); L_b, L_r = Cb[wk] * u, C_ref[wk] * u
        else:
            L_s = L_b = L_r = np.array([])
        Pt = np.exp(-BETA[z] * (Mt - ZMC[z]))
        for per, wsel in (("2010-2019", sw < T2d_), ("2020-2026", sw >= T2d_)):
            kk = wsel[wk] if len(tg) else np.array([], bool)
            rows.append(dict(zone=z, Mt=Mt, period=per, n=int(kk.sum()),
                             ll_strong=float(np.sum(np.log(L_s[kk] / L_r[kk])) - Pt * np.sum(Cs[wsel] - C_ref[wsel])),
                             ll_basic=float(np.sum(np.log(L_b[kk] / L_r[kk])) - Pt * np.sum(Cb[wsel] - C_ref[wsel])),
                             exp_strong=float(Pt * np.sum(Cs[wsel])), exp_basic=float(Pt * np.sum(Cb[wsel])), exp_ref=float(Pt * np.sum(C_ref[wsel]))))
        for i in range(len(tg)):
            det.append(dict(zone=z, Mt=Mt, id=tg.id.iloc[i], time=str(tg.time.iloc[i]), magnitude=float(tg.magnitude.iloc[i]),
                            latitude=float(tg.latitude.iloc[i]), longitude=float(((tg.longitude.iloc[i] + zones[z]["L0"] + 180) % 360) - 180),
                            week_start=str((D0 + pd.Timedelta(days=float(sw[wk[i]]))).date()),
                            gain_strong=float(L_s[i] / L_r[i]), gain_basic=float(L_b[i] / L_r[i])))
    return rows, det
def score_ready():
    new = 0
    for z in ZN:
        fid = f"{safe(z)}_freebg_full"; out = f"{SC}/{safe(z)}.json"
        if os.path.exists(out) or not os.path.exists(f"{FITS}/parameters_{fid}.json"):
            continue
        with open(f"{FITS}/parameters_{fid}.json") as fh:
            pjz = json.load(fh)
        t0 = time.time(); rows_z, det_z = score_zone_final(z, pjz, FITS)
        with open(out, "w") as fh:
            json.dump(dict(rows=rows_z, det=det_z), fh)
        new += 1; print(f"scored {z} in {time.time() - t0:.0f} s", flush=True)
    return new
