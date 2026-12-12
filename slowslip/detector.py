"""Causal slow-slip detector for daily GPS, the global form of the Cascadia detector.

Same rules as the Cascadia detector that passed the blind tremor test (results/cascadia_validation_report.md):
daily east/north positions cleaned of outliers, equipment and earthquake steps masked from NGL's step list;
a line plus a ramp of 10, 20 or 40 days fitted per station and day; ramp amplitudes stacked against the
surface motion of thrust slip on point sources (Okada) on the plate interface, after removing motion common
to nearby stations; each station's standardized amplitude clipped at 3; robust z per source; a detection is
a peak with z >= 5.

What changes, and why:
- causal: the ramp ENDS on the detection day and only earlier data are used (a 90-day line before it), so a
  detection is known on its day and can feed a forecast. The Cascadia version centred the ramp and used 45
  days of data after it.
- sources everywhere GPS sees a subduction interface: Slab2 points at 20, 35 and 50 km depth every 25 km,
  with Slab2's strike and dip (Cascadia used one 35 km line with dip 15).
- common motion: removed per station over stations within 300 km (Cascadia: over its whole ~500 km network).
- detections at least 20 days or 300 km from a stronger one (Cascadia: 20 days, one network).
"""
import glob
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp

MJD0 = 55197                       # 2010-01-01
TS = (10, 20, 40)                  # ramp lengths, days
PRE = 90                           # days of line fitted before the ramp
CLIP = 3.0
ZMIN = 5.0
SEP_DAYS, SEP_KM = 20, 300.0
NEIGH_KM = 300.0                   # common-motion neighbourhood and stacking radius
DEPTHS = (20.0, 35.0, 50.0)
SPACING_KM = 25.0
R_EARTH = 6371.0
MON = {m: i for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split(), 1)}


def mjd(ts):
    return int((pd.Timestamp(ts) - pd.Timestamp("1858-11-17")).days)


def dist_km(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(np.minimum(h, 1.0)))


def load_series(sites, tenv3_dir, mjd1):
    """East and north (mm, station median removed, float32), outliers removed as in Cascadia; keeps stations
    with >= 3 years of valid days. Returns kept site list, E, N."""
    ND = mjd1 - MJD0
    E = np.full((len(sites), ND), np.nan, np.float32)
    N = np.full((len(sites), ND), np.nan, np.float32)
    for k, s in enumerate(sites):
        try:
            d = pd.read_csv(f"{tenv3_dir}/{s}.tenv3", sep=r"\s+", skiprows=1, header=None, usecols=[3, 7, 8, 9, 10], on_bad_lines="skip")
        except Exception:
            continue
        m = d[3].to_numpy(int)
        ok = (m >= MJD0) & (m < mjd1)
        if ok.sum() < 365:
            continue
        idx = m[ok] - MJD0
        e = (d[7].to_numpy(float)[ok] + d[8].to_numpy(float)[ok]) * 1e3
        n = (d[9].to_numpy(float)[ok] + d[10].to_numpy(float)[ok]) * 1e3
        E[k, idx] = e - np.median(e)
        N[k, idx] = n - np.median(n)

    def clean(X):
        df = pd.DataFrame(X.T.astype(np.float64))
        med = df.rolling(15, center=True, min_periods=5).median().to_numpy().T
        r = X - med
        mad = np.nanmedian(np.abs(r - np.nanmedian(r, 1, keepdims=True)), 1, keepdims=True) * 1.4826
        X = X.copy()
        X[np.abs(r) > 5 * mad] = np.nan
        return X
    out_e, out_n = [], []
    for a in range(0, len(sites), 400):                       # chunks keep memory low
        out_e.append(clean(E[a:a + 400]))
        out_n.append(clean(N[a:a + 400]))
    E, N = np.concatenate(out_e), np.concatenate(out_n)
    keep = (np.isfinite(E) & np.isfinite(N)).sum(1) >= 3 * 365
    return [s for s, k in zip(sites, keep) if k], E[keep], N[keep]


def step_mask(sites, steps_file, ND):
    """Days with an equipment or earthquake step (NGL steps.txt)."""
    idx = {s: k for k, s in enumerate(sites)}
    SM = np.zeros((len(sites), ND), bool)
    for line in open(steps_file):
        p = line.split()
        if len(p) >= 3 and p[0] in idx:
            try:
                yy, mm, dd = int(p[1][:2]), MON[p[1][2:5]], int(p[1][5:7])
                y = 2000 + yy if yy < 80 else 1900 + yy
                d0 = (pd.Timestamp(y, mm, dd) - pd.Timestamp(2010, 1, 1)).days
            except Exception:
                continue
            if 0 <= d0 < ND:
                SM[idx[p[0]], d0] = True
    return SM


def _corr(F, k):
    """sum_s F[:, d + s] k[s] for a kernel k on s in [-W, W] (the Cascadia detector's corr_all)."""
    W = (len(k) - 1) // 2
    n = F.shape[1] + len(k) - 1
    nfft = 1 << (n - 1).bit_length()
    full = np.fft.irfft(np.fft.rfft(F, nfft, axis=1) * np.fft.rfft(k[::-1], nfft)[None, :], nfft, axis=1)
    return full[:, W:W + F.shape[1]]


def ramp_fit_causal(E, N, SM, T, chunk=200):
    """Amplitude (mm) of a ramp of T days ending on each day, on top of a line fitted over the PRE days
    before it; past data only. Returns ae, an (float32, NaN where not fitted)."""
    W = T + PRE
    s = np.arange(-W, W + 1, dtype=float)
    sup = (s <= 0).astype(float)
    R = np.clip((s + T) / T, 0, 1) - 0.5
    b = [np.ones_like(s), s / W, R]
    K, ND = E.shape
    ae = np.full((K, ND), np.nan, np.float32)
    an = np.full((K, ND), np.nan, np.float32)
    for a0 in range(0, K, chunk):
        sl = slice(a0, min(K, a0 + chunk))
        Ec, Nc = E[sl].astype(np.float64), N[sl].astype(np.float64)
        m = (np.isfinite(Ec) & np.isfinite(Nc)).astype(float)
        M = np.empty(Ec.shape + (3, 3))
        for i in range(3):
            for j in range(i, 3):
                M[..., i, j] = M[..., j, i] = _corr(m, b[i] * b[j] * sup)
        cnt = M[..., 0, 0]
        inner = _corr(m, ((s >= -T) & (s <= 0)).astype(float))
        left = _corr(m, (s < -T).astype(float))
        stepw = _corr(SM[sl].astype(float), sup) > 0.5
        ok = (cnt >= 0.6 * (W + 1)) & (inner >= 0.5 * (T + 1)) & (left >= 0.3 * PRE) & ~stepw
        Minv = np.linalg.inv(M[ok])
        for X, out in ((Ec, ae), (Nc, an)):
            mx = np.where(m > 0, X, 0.0)
            r = np.stack([_corr(mx, bi * sup) for bi in b], -1)
            a = np.full(Ec.shape, np.nan)
            a[ok] = np.einsum("nj,nj->n", Minv[:, 2, :], r[ok])
            out[sl] = a
    return ae, an


def _rsd(x):
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if x.size > 100 else np.inf


def neighbours(lat, lon, km=NEIGH_KM):
    """Sparse 0/1 matrix of stations within km of each other (diagonal included)."""
    K = len(lat)
    rows, cols = [], []
    for k in range(K):
        d = dist_km(lat[k], lon[k], lat, lon)
        nb = np.nonzero(d <= km)[0]
        rows.append(np.full(nb.size, k)); cols.append(nb)
    return sp.csr_matrix((np.ones(sum(len(c) for c in cols)), (np.concatenate(rows), np.concatenate(cols))), shape=(K, K))


def weights_residuals(ae, an, NB):
    """Two passes as the Cascadia detector's prep(T, two_pass=True), with the common motion taken over each
    station's own neighbourhood: weights 1/sd^2 (sd floored at 0.05 mm), residual = amplitude minus the
    weighted neighbourhood mean. Returns W, R (K x ND x 2, float32)."""
    A = np.stack([ae, an], -1)
    K = A.shape[0]
    sd = np.array([[_rsd(A[k, :, c]) for c in range(2)] for k in range(K)])
    for it in range(2):
        sd = np.maximum(sd, 0.05)
        Wt = np.where(np.isfinite(A), (1 / sd[:, None, :] ** 2).astype(np.float32), np.float32(0))
        R = np.empty_like(A)
        for c in range(2):
            num = NB @ (Wt[..., c] * np.nan_to_num(A[..., c]))
            den = NB @ Wt[..., c]
            with np.errstate(invalid="ignore", divide="ignore"):
                R[..., c] = A[..., c] - (num / np.where(den > 0, den, np.nan)).astype(np.float32)
        if it == 0:
            sd = np.array([[_rsd(R[k, :, c]) for c in range(2)] for k in range(K)])
    return Wt, R


def slab_sources(slab_txt_dir, st_lat, st_lon, min_st=5, st_km=200.0):
    """Point sources on the Slab2 interface at DEPTHS, thinned to SPACING_KM, kept where at least min_st
    stations lie within st_km. Columns: region, lat, lon, depth, strike, dip."""
    out = []
    for f in sorted(glob.glob(f"{slab_txt_dir}/*_slab2_dep_*.xyz")):
        reg = os.path.basename(f).split("_")[0]
        dep = pd.read_csv(f, header=None, names=["lon", "lat", "z"]).dropna()
        stv = pd.read_csv(f.replace("_dep_", "_str_"), header=None, names=["lon", "lat", "v"]).dropna()
        dpv = pd.read_csv(f.replace("_dep_", "_dip_"), header=None, names=["lon", "lat", "v"]).dropna()
        dep = dep.merge(stv, on=["lon", "lat"]).merge(dpv, on=["lon", "lat"], suffixes=("_str", "_dip"))
        for D in DEPTHS:
            band = dep[np.abs(-dep.z - D) <= 2.0].copy()
            if band.empty:
                continue
            band["lon180"] = (band.lon + 180) % 360 - 180
            band = band.sample(frac=1.0, random_state=0)          # fixed order, then greedy thinning
            la, lo = band.lat.to_numpy(), band.lon180.to_numpy()
            taken = []
            for i in range(len(band)):
                if not taken or dist_km(la[i], lo[i], la[taken], lo[taken]).min() >= SPACING_KM:
                    taken.append(i)
            sel = band.iloc[taken]
            for r in sel.itertuples():
                n_st = int((dist_km(r.lat, r.lon180, st_lat, st_lon) <= st_km).sum())
                if n_st >= min_st:
                    out.append((reg, r.lat, r.lon180, D, r.v_str % 360, r.v_dip))
    return pd.DataFrame(out, columns=["region", "lat", "lon", "depth", "strike", "dip"])


def stack_z(Wt, R, st_lat, st_lon, src, okada_point):
    """Robust z (sources x days) of the clipped stack against each source's thrust-slip pattern, over
    stations within NEIGH_KM (the Cascadia detector's stack(), per source)."""
    K, ND, _ = R.shape
    Z = np.full((len(src), ND), np.nan, np.float32)
    sq = np.sqrt(Wt)
    U = np.clip(np.nan_to_num(R) * sq, -CLIP, CLIP)
    for j, s in enumerate(src.itertuples()):
        d = dist_km(s.lat, s.lon, st_lat, st_lon)
        L = np.nonzero(d <= NEIGH_KM)[0]
        if L.size < 5:
            continue
        x = (st_lon[L] - s.lon) * 111.19 * np.cos(np.radians(s.lat))
        y = (st_lat[L] - s.lat) * 111.19
        ue, un, _ = okada_point(x, y, s.depth, s.strike, s.dip, 90.0)
        g = np.stack([ue, un], 1)                                       # |L| x 2
        Wl = Wt[L]
        SW = Wl.sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            gbar = (Wl * g[:, None, :]).sum(0) / np.where(SW > 0, SW, np.nan)
        h = np.nan_to_num((g[:, None, :] - gbar[None]) * sq[L])
        num = (h * U[L]).sum((0, 2))
        Dj = (h * h).sum((0, 2))
        with np.errstate(invalid="ignore", divide="ignore"):
            snr = np.where(Dj > 0, num / np.sqrt(Dj), np.nan)
        if np.isfinite(snr).sum() < 3 * 365:
            continue
        Z[j] = (snr - np.nanmedian(snr)) / _rsd(snr)
    return Z


def detect(Zall, src):
    """Zall: (len(TS), sources, days). Peaks with z >= ZMIN, at least SEP_DAYS or SEP_KM from a stronger one.
    Returns a DataFrame: day (index from 2010-01-01), z, ramp T, source index."""
    Zm = np.nanmax(Zall, 0)
    it = np.nanargmax(np.where(np.isfinite(Zall), Zall, -np.inf), 0)
    js, ds = np.nonzero(np.nan_to_num(Zm, nan=-np.inf) >= ZMIN)
    order = np.argsort(-Zm[js, ds])
    la, lo = src.lat.to_numpy(), src.lon.to_numpy()
    acc = []
    for o in order:
        j, d = js[o], ds[o]
        if any(abs(d - d1) <= SEP_DAYS and dist_km(la[j], lo[j], la[j1], lo[j1]) <= SEP_KM for d1, j1 in acc):
            continue
        acc.append((d, j))
    rows = [(d, float(Zm[j, d]), TS[it[j, d]], j) for d, j in acc]
    return pd.DataFrame(sorted(rows), columns=["day", "z", "T", "src"])
