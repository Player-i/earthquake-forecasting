"""Real-data comparison of the paper's method and the projected matched filter (PMF),
on the 90 earthquakes and 3,026 station series of Bletery & Nocquet (2023).

Stages (each saves its output, so they can be rerun separately):
  parse    NGL 5-minute .kenv annual archives -> one compact array per station-year
  events   per event: 5-minute grid for its stations over its year, check against the
           paper's own extracted windows, the paper's stack for every candidate window
  pmf      per event: PMF score tables (two passes: fit the noise color, then score)
  analyze  null distributions, real-event results, signals planted in real noise

Usage: python -I realpipe.py <stage>
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import datetime as dt
import gzip
import io
import json
import os
import sys
import time
import zipfile
from glob import glob

import numpy as np
import pandas as pd

sys.path.insert(0, REPO_ROOT + "/fastprecursor")
from fastprecursor.core import StackProblem          # noqa: E402
from fastprecursor.pmf import PMF                    # noqa: E402

BYEQ = REPO_ROOT + "/data/byeq/data_byEQ"
CATALOG = REPO_ROOT + "/data/zenodo/scardec_M7_full.txt"
KENV = REPO_ROOT + "/data/kenv"
CACHE = REPO_ROOT + "/data/cache"
WORK = REPO_ROOT + "/fastprecursor/realdata/work"
J2000 = dt.datetime(2000, 1, 1, 12)
L, ND, WD = 576, 288, 22
DAYS = 376                                   # grid: Jan 1 - 10 days ... Dec 31 + 1 day
T = DAYS * 288
G_SCALE = 1e8                                # templates are ~1e-8 m per m of slip
MU_KM2 = 29353000000.0 * 1e6                 # N m per m of slip on the 1 km x 1 km patch
SEED = 20231


# ---------------------------------------------------------------- parsing
def parse_zip(path):
    """Annual NGL archive of daily .kenv.gz files -> (n, 3) [sec-J2000, east, north]."""
    parts = []
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            if not name.endswith(".kenv.gz"):
                continue
            txt = gzip.decompress(z.read(name)).decode()
            if txt.lstrip().startswith("site"):
                txt = txt[txt.find("\n") + 1:]
            if txt and not txt.endswith("\n"):
                txt += "\n"
            parts.append(txt)
    text = "".join(parts)
    if not text.strip():
        return np.zeros((0, 3))
    df = pd.read_csv(io.StringIO(text), sep=r"\s+", header=None, usecols=[1, 8, 9], engine="c")
    return df.to_numpy(dtype=np.float64)


def _parse_one(name):
    out = f"{CACHE}/{name[:-9]}.npy"            # SSSS.YYYY.kenv.zip -> SSSS.YYYY.npy
    if os.path.exists(out):
        return name, "cached"
    try:
        arr = parse_zip(f"{KENV}/{name}")
    except Exception as exc:                     # corrupt or empty archive
        return name, f"error {exc}"
    np.save(out, arr)
    return name, len(arr)


def stage_parse():
    from multiprocessing import Pool
    os.makedirs(CACHE, exist_ok=True)
    names = sorted(os.path.basename(p) for p in glob(f"{KENV}/*.kenv.zip"))
    t = time.perf_counter()
    with Pool(2) as pool:
        res = pool.map(_parse_one, names, chunksize=8)
    bad = [r for r in res if isinstance(r[1], str) and r[1].startswith("error")]
    print(f"parsed {len(names)} archives in {time.perf_counter() - t:.0f} s, {len(bad)} errors")
    for b in bad[:10]:
        print("  ", b)


# ---------------------------------------------------------------- events
def load_events():
    cat = np.genfromtxt(CATALOG)
    out = []
    for d in sorted(os.path.dirname(p) for p in glob(f"{BYEQ}/*/dot_product_stack.txt")):
        name = os.path.basename(d)
        when = dt.datetime.strptime(name.split("_")[0], "%Y%m%dT%H:%M:%S")
        mw = float(name.split("_")[-1])
        row = None
        for r in cat:
            if (int(r[1]), int(r[2]), int(r[3]), int(r[4]), int(r[5]), int(r[6])) == \
                    (when.year, when.month, when.day, when.hour, when.minute, when.second):
                row = r
        codes = np.atleast_1d(np.genfromtxt(f"{d}/station_list.txt", dtype=str, usecols=0))
        ll = np.atleast_2d(np.genfromtxt(f"{d}/station_list.txt", usecols=(1, 2)))
        syn = np.atleast_2d(np.genfromtxt(f"{d}/synthetics.txt"))
        out.append({"name": name, "dir": d, "time": when, "mw": mw, "lat": row[7], "lon": row[8],
                    "depth": row[9], "codes": codes, "lonlat": ll, "g": syn[:, :2]})
    return out


def grid_t0(ev):
    start = dt.datetime(ev["time"].year, 1, 1) - dt.timedelta(days=10)
    return (start - J2000).total_seconds()


def end_index(t_utc, t0):
    """Paper's convention: the window ends (exclusive) at the last epoch before the
    origin time, with UTC origin times compared directly to the GPS-time epochs."""
    q = (t_utc - J2000).total_seconds()
    return int(np.ceil((q - t0) / 300.0)) - 1


QUAKES = REPO_ROOT + "/data/usgs/m6_1999_2021.csv"


def load_quakes():
    q = pd.read_csv(QUAKES)
    t = pd.to_datetime(q["time"]).dt.tz_localize(None)
    return [(tt.to_pydatetime(), la, lo, m) for tt, la, lo, m in
            zip(t, q["latitude"], q["longitude"], q["mag"])]


def step_radius_km(m):
    """Distance within which an M quake can leave a static offset worth correcting."""
    return 10 ** (0.45 * m - 0.9)


def correct_steps(U, t0, ev, quakes, half=12):
    """Remove coseismic steps of M6+ quakes from the stations they reach: each station's
    data from the quake on is shifted by (median of the hour after - median of the hour
    before). Only data at or after each quake changes, so no window before a quake is
    altered; this only keeps the multipath filter's 5-day look-back from carrying steps."""
    lat_s, lon_s = ev["lonlat"][:, 1], ev["lonlat"][:, 0]
    n_fix = 0
    for (tq, la, lo, m) in quakes:
        i_q = int(np.ceil(((tq - J2000).total_seconds() - t0) / 300.0))
        if i_q - half < 0 or i_q + half > T:
            continue
        dlat = np.radians(lat_s - la)
        dlon = np.radians(lon_s - lo)
        a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(la)) * np.cos(np.radians(lat_s)) * np.sin(dlon / 2) ** 2
        dist = 2 * 6371.0 * np.arcsin(np.sqrt(np.minimum(a, 1.0)))
        for k in np.flatnonzero(dist < step_radius_km(m)):
            pre = U[k, i_q - half:i_q].astype(np.float64)
            post = U[k, i_q:i_q + half].astype(np.float64)
            if (~np.isnan(pre[:, 0])).sum() < half // 2 or (~np.isnan(post[:, 0])).sum() < half // 2:
                continue
            U[k, i_q:] -= (np.nanmedian(post, axis=0) - np.nanmedian(pre, axis=0)).astype(np.float32)
            n_fix += 1
    return n_fix


def event_grid(ev, correct=False, quakes=None):
    t0 = grid_t0(ev)
    U = np.full((len(ev["codes"]), T, 2), np.nan, dtype=np.float32)
    years = {ev["time"].year, ev["time"].year - 1}
    for k, code in enumerate(ev["codes"]):
        for y in sorted(years):
            f = f"{CACHE}/{code}.{y}.npy"
            if not os.path.exists(f):
                continue
            a = np.load(f)
            if len(a) == 0:
                continue
            idx = (a[:, 0] - t0) / 300.0
            i = np.rint(idx).astype(np.int64)
            ok = (np.abs(idx - i) < 1e-6) & (i >= 0) & (i < T)
            U[k, i[ok], 0] = a[ok, 1]
            U[k, i[ok], 1] = a[ok, 2]
    if correct:
        correct_steps(U, t0, ev, quakes)
    return U, t0


def paper_stacks(U, g, ends, chunk_elems=40_000_000):
    """The paper's per-window stack: reference = median of the first 24 h, weight =
    g / sj2 with sj2 the squared spread over the first 24 h, stations with a gap skipped.
    Returns S (n, L), S0 (unnormalized, for the offset test), Q = sum |g|^2/sj2,
    V = sum g/sj2 (2), and the number of stations used."""
    n_st = U.shape[0]
    ends = np.asarray(ends, dtype=np.int64)
    S = np.zeros((len(ends), L)); S0 = np.zeros((len(ends), L))
    Q = np.zeros(len(ends)); V = np.zeros((len(ends), 2)); npres = np.zeros(len(ends), np.int64)
    step = max(1, chunk_elems // (n_st * L * 2))
    tt = np.arange(L)
    for i in range(0, len(ends), step):
        e = ends[i:i + step]
        W = U[:, (e[:, None] - L + tt[None, :]), :].astype(np.float64)   # (st, n, L, 2)
        ok = ~np.isnan(W).any(axis=(2, 3))
        ref = np.median(W[:, :, :ND, :], axis=2)                          # (st, n, 2)
        D = W - ref[:, :, None, :]
        sj2 = (D[:, :, :ND, :] ** 2).sum(axis=(2, 3))                    # (st, n)
        dot0 = np.einsum("snlc,sc->snl", np.nan_to_num(D), g)
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.where(ok, 1.0 / sj2, 0.0)
        S[i:i + step] = np.einsum("snl,sn->nl", dot0, w)
        S0[i:i + step] = np.einsum("snl,sn->nl", dot0, ok.astype(float))
        Q[i:i + step] = (w * (g ** 2).sum(1)[:, None]).sum(0)
        V[i:i + step] = np.einsum("sn,sc->nc", w, g)
        npres[i:i + step] = ok.sum(0)
    return S, S0, Q, V, npres


def has_offset(s0, w=12, threshold=10.0):
    """The paper's test for a foreshock-like step in a stack."""
    d = np.abs(np.diff(s0))
    I = np.where(d == d[w - 1:-w - 1].max())[0][0]
    if I - w + 1 < 0:
        return False
    sd = np.std(s0[I - w + 1:I + 1])
    if sd == 0:
        return False
    return abs(np.mean(s0[I + 1:I + w + 1]) - np.mean(s0[I - w + 1:I + 1])) / sd > threshold


def candidate_ends(ev, t0, rng):
    """The paper's null windows: 4 per day (random time in each 6 h slot) through the
    earthquake's year, skipping 2 days before to 90 days after it. Days start at 8 so
    every method has 5 earlier days of data."""
    y = ev["time"].year
    doy0 = (ev["time"].date() - dt.timedelta(days=2)).timetuple().tm_yday
    avoid = set(range(doy0, doy0 + 92))
    ends = []
    for i in range(8, 366):
        if i in avoid:
            continue
        for j in range(0, 24, 6):
            h = rng.uniform(0, 6) + j
            t = dt.datetime(y, 1, 1) + dt.timedelta(days=i - 1, hours=h)
            ends.append(end_index(t, t0))
    return np.array(ends, dtype=np.int64)


def common_mode_level(U, ends, rng, n_win=50, min_st=5):
    """Network-wide noise in raw positions: per 48 h window, the variance of the
    network-mean position beyond what independent station noise explains.
    Returns per-window estimates (m) for east and north."""
    out = []
    if U.shape[0] < min_st or len(ends) == 0:
        return np.zeros((0, 2))
    for end in rng.choice(ends, size=min(n_win, len(ends)), replace=False):
        W = U[:, end - L:end, :].astype(np.float64)
        ok = ~np.isnan(W).any(axis=(1, 2))
        n = ok.sum()
        if n < min_st:
            continue
        X = W[ok] - W[ok].mean(axis=1, keepdims=True)
        var_m = X.mean(axis=0).var(axis=0)
        vbar = X.var(axis=1).mean(axis=0)
        out.append(np.sqrt(np.maximum((var_m - vbar / n) / (1 - 1 / n), 0.0)))
    return np.array(out)


def robust_noise(U):
    """Per-station white-noise level from first differences (robust), per component."""
    d = np.diff(U.astype(np.float64), axis=1)
    med = np.nanmedian(d, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(d - med), axis=1)
    return 1.4826 * mad / np.sqrt(2.0)


def local_xy(ev):
    lon, lat = ev["lonlat"][:, 0], ev["lonlat"][:, 1]
    dlon = (lon - ev["lon"] + 180) % 360 - 180
    return np.stack([6371.0 * np.radians(dlon) * np.cos(np.radians(ev["lat"])),
                     6371.0 * np.radians(lat - ev["lat"])], axis=1)


def stage_events():
    os.makedirs(WORK, exist_ok=True)
    rng = np.random.default_rng(SEED)
    events = load_events()
    report = []
    t_all = time.perf_counter()
    for k, ev in enumerate(events):
        U, t0 = event_grid(ev)
        end = end_index(ev["time"], t0)
        # 1. the gridded real window must equal the paper's extracted window
        mism, missing = 0.0, 0
        for s, code in enumerate(ev["codes"]):
            ts = np.genfromtxt(f"{ev['dir']}/TS_{code}.dat")
            mine = U[s, end - L:end].astype(np.float64)
            if np.isnan(mine).any():               # no NGL archive left: use the paper's window
                missing += 1
                U[s, end - L:end] = ts[:, 7:9]
                continue
            mism = max(mism, np.abs(mine - ts[:, 7:9]).max())
        # 2. the paper's stack for the real window and every candidate window
        cand = candidate_ends(ev, t0, rng)
        S_real, S0_real, Q_real, V_real, n_real = paper_stacks(U, ev["g"], [end])
        S, S0, Q, V, npres = paper_stacks(U, ev["g"], cand)
        saved = np.genfromtxt(f"{ev['dir']}/dot_product_stack.txt")
        keep = (npres >= 0.75 * len(ev["codes"])) & \
            np.array([not has_offset(s0) for s0 in S0])
        np.savez(f"{WORK}/ev{k:02d}_paper.npz", cand=cand[keep], S=S[keep], Q=Q[keep], V=V[keep],
                 npres=npres[keep], S_real=S_real[0], Q_real=Q_real[0], V_real=V_real[0],
                 end=end, t0=t0, noise=robust_noise(U), cm=common_mode_level(U, cand[keep], rng))
        rel = np.abs(S_real[0] - saved).max() / np.abs(saved).max()
        report.append({"event": ev["name"], "stations": len(ev["codes"]),
                       "max_abs_diff_m": float(mism), "missing_in_grid": missing,
                       "stack_rel_diff": float(rel), "candidates": int(len(cand)),
                       "kept": int(keep.sum())})
        print(f"{k:2d} {ev['name']:28s} st={len(ev['codes']):3d} data_diff={mism:.1e} "
              f"missing={missing} stack_diff={rel:.1e} windows={keep.sum()}/{len(cand)}", flush=True)
    json.dump(report, open(f"{WORK}/events_report.json", "w"), indent=1)
    print(f"done in {time.perf_counter() - t_all:.0f} s")


# ---------------------------------------------------------------- PMF
def pmf_for_event(k, ev, ar, nuisance, fixed_ar=None, quakes=None):
    paper = np.load(f"{WORK}/ev{k:02d}_paper.npz")
    U, t0 = event_grid(ev, correct=True, quakes=quakes)
    end = int(paper["end"])
    n = len(ev["codes"])
    prob = StackProblem(U=U, station=np.arange(n), event=np.zeros(n, np.int64),
                        weight=np.zeros((n, 2)), window=L)
    # keep noise-fit windows away from the earthquake and its first 90 days, as the paper
    forbidden = [np.arange(end - 2 * 288, end + 90 * 288, 288)]
    s = np.maximum(paper["noise"], 1e-4)
    det = PMF(prob, ev["g"] * G_SCALE, s, xy=local_xy(ev), nuisance=nuisance, sidereal_days=5,
              ar_order=ar, ar=fixed_ar, forbidden=forbidden, n_ar_windows=600, seed=SEED + k)
    return det, paper, end, s


def stage_pmf():
    events = load_events()
    quakes = load_quakes()
    out = {}
    for nuisance in ("uniform", "none"):
        t = time.perf_counter()
        # pass 1: noise color per event; combine weighted by sensitivity
        phis, wts = [], []
        for k, ev in enumerate(events):
            det, _, _, _ = pmf_for_event(k, ev, 1, nuisance, quakes=quakes)
            if len(det.ar) and np.isfinite(det.ar[0]):
                phis.append(det.ar[0]); wts.append(det.Dend.max())
        phi = float(np.average(phis, weights=wts))
        # pass 2: scores with one shared template set
        for k, ev in enumerate(events):
            det, paper, end, s = pmf_for_event(k, ev, 0, nuisance, fixed_ar=[phi], quakes=quakes)
            cand = paper["cand"]
            Zc = det.Z[0, cand - L, :].copy()
            Dc = det.Dend[0, cand - L].copy()
            Zr = det.Z[0, end - L, :].copy()
            Dr = float(det.Dend[0, end - L])
            y, se, ds = det.estimate(np.array([[end]]))
            # common-mode response of the no-nuisance variant needs sum of W g over the
            # stations present in each window (uniform variant: exactly zero)
            W = 1.0 / s ** 2
            gw = W * ev["g"] * G_SCALE
            pres = present_matrix(det, np.concatenate([cand, [end]]))
            CMc = pres[:-1].astype(float) @ gw
            CMr = pres[-1].astype(float) @ gw
            np.savez(f"{WORK}/ev{k:02d}_pmf_{nuisance}.npz", Z=Zc, D=Dc, Z_real=Zr, D_real=Dr,
                     y_real=y[0], dsum_real=ds[0], CM=CMc, CM_real=CMr,
                     kept=det.kept_share_full[0], H=det.H, taus=det.taus_hours, phi=phi)
        out[nuisance] = {"phi": phi, "seconds": time.perf_counter() - t}
        print(nuisance, out[nuisance], flush=True)
    json.dump(out, open(f"{WORK}/pmf_report.json", "w"), indent=1)


def present_matrix(det, ends):
    """(n_windows, n_stations) True where the station's filtered window has no gap."""
    n_st = det.U.shape[0]
    pres = np.ones((len(ends), n_st), dtype=bool)
    for st in range(n_st):
        a, b = det.run_ptr[st], det.run_ptr[st + 1]
        rs, re = det.run_start[a:b], det.run_end[a:b]
        if len(rs) == 0:
            continue
        i = np.searchsorted(re, ends - L, side="right")        # first run ending after start
        hit = (i < len(rs)) & (rs[np.minimum(i, len(rs) - 1)] < ends)
        pres[hit, st] = False
    return pres


if __name__ == "__main__":
    {"parse": stage_parse, "events": stage_events, "pmf": stage_pmf}[sys.argv[1]]()
