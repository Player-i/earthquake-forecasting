"""FERN / FERN+ (Zlydenko et al. 2023, Sci Rep 13:12350; google-research/google-research, earthquakes_fern/FERN.ipynb,
commit 4f8b1d34, Apache-2.0, cloned to .cache/forecast_v4/ml/fern_repo) adapted to the 57 subduction zones of
forecast v4: ComCat quakes in each zone polygon (depth <= 70 km, zone_m40), targets M >= zone completeness mc.

RUN AS PUBLISHED (the notebook's implementation cells 4-15 are exec'd from the clone, nothing edited):
  cumulative_hazard_model (head: concatenated embeddings -> Dense(64) -> half-positive monotone layers in
  log delta_time -> softplus cumulative hazard per cell), cumulative_hazard_inputs_order,
  hazard_from_cumulative_hazard (hazard = d cumulative / d delta_time), StandardScaler, the loss form
  sum(cumulative - log(1e-20 + hazard) * mask) + regularisation, Adam with per-epoch decay, l2 1e-4 (encoders) and
  1e-8 (head), tanh, encoder sizes of the notebook's example (location 16; recent quakes CNN [16, 8] summed over
  quakes; seismicity CNN [16, 8] + dense [16]).
  The training set is the notebook's EvaluationSpaceTimes: per inter-target interval, history = previous target
  (or period start), delta_time = time to the next target (or period end), a lat-lon lattice shifted to pass through
  the next target (random shift for the closing interval); features at the history time.

CHANGES (each needed by our data, the CPU budget, or both):
  1 Region and projection: one transverse Mercator per zone (centre of the polygon's box) instead of UTM 54; the
    lattice is kept inside the zone polygon (an unbiased Riemann sum of the zone integral) instead of a rectangle.
  2 Pooled training: one model for all 57 zones (about 350 targets per zone and decade are too few for one net per
    zone); the location one-hot spans every 0.5-degree bin of every zone that meets the polygon (16253 bins).
  3 Targets M >= mc (zone's); FERN features: M >= mc in the zone; FERN+ features: M >= 4.0 (sub-mc as features only).
  4 Grid 0.5 deg for training and location bins (paper 0.25 deg on Japan's denser catalog).
  5 Compensator subsampling: each epoch keeps every target cell and a Bernoulli(p = 0.05) sample of the other
    lattice cells with weight 1/p on their cumulative hazard (the notebook uses all 7.7 M cells of 2000-2009 every
    epoch: unaffordable on one CPU thread); the loss is unbiased for the notebook's loss.
  6 Batch 256 and learning rate 1e-3 (notebook example: 32 and 3e-4; sqrt scaling), decay 0.995 per epoch; epochs
    chosen by validation (train 2000-2007, validate 2008-2009, patience 5), then retrained on 2000-2009 for that
    many epochs (the paper's select-then-retrain recipe); the final model is retrained on 2000-2019 the same way.
  7 Feature settings for M4+ quakes in large zones: 80 most recent quakes (paper's value) within 365 days;
    seismicity counts for magnitudes [mc, 5.5, 6.5] (FERN+: [4.0, mc, 5.5, 6.5]), squares [20, 50, 125, 312.5] km,
    lookbacks [1, 10, 100, 1000] days (log-spaced as the paper says; the paper's exact lists are not published).
  8 Both encoders' inputs standardised with the notebook's StandardScaler (the notebook's example scales only the
    recent quakes): our seismicity constants (exp(M) up to 665, counts in the thousands) saturate tanh otherwise.
  9 Negative ComCat depths (251 of 268769) are set to 0 for the notebook's log(1e-3 + depth) feature.
 10 Compact inputs, same maths: the feature functions are evaluated in the graph from (point, table of recent quakes)
    and raw counts (checked bit-identical to the notebook's _catalog_features_limited_earthquakes and
    SeismicityRateDataSet on sample data); the location one-hot -> Dense is a row lookup (checked equal); the two
    Conv2D encoders run as row-wise matmuls with the same kernel shapes, initialisers and regularisers (checked equal
    to the notebook's models with copied weights up to 6e-7, the notebook's own float32 casts in Reshape/Flatten);
    seismicity counts by a C routine (checked identical).
 11 Forecast conversion: rate density per day per km^2 at (t, x) = hazard per cell / cell area, hazard at
    delta_time = t - (last target reported before t - delay); expected M >= mc counts: exact time integrals
    (cumulative-hazard differences, split at block edges and at each new target + delay), zone integral by a
    1-degree lattice with two independent random shifts per history (Monte Carlo mean and variance).
Times: seconds since 1970-01-01 inside FERN (as the notebook); days since 1990-01-01 at the interface."""
import os
import json
import math
import time
import ctypes
import subprocess

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.environ["QUAKE_WORKDIR"]
CACHE = f"{W}/.cache/forecast_v4/ml/fern"
PREP = f"{CACHE}/prep"
NB_PATH = f"{W}/.cache/forecast_v4/ml/fern_repo/earthquakes_fern/FERN.ipynb"
EPOCH_1990_S = 631152000.0          # 1990-01-01T00:00:00Z in seconds since 1970-01-01
DAY_S = 86400.0
KM_PER_DEG = 111.195

BASE_CFG = dict(
    side_deg=0.5,                    # training lattice and location bins (paper: 0.25 deg for Japan)
    max_earthquakes=80,              # RecentEarthquakesDataSet max_earthquakes (paper: "a history of 80")
    recent_window_days=365.0,        # RecentEarthquakesDataSet n_seconds
    seis_mags=["mc", 5.5, 6.5],                  # FERN: thresholds >= mc only
    seis_mags_plus=[4.0, "mc", 5.5, 6.5],        # FERN+: adds M4.0 to mc
    square_km=[20.0, 50.0, 125.0, 312.5],        # log-spaced square sides
    lookback_days=[1.0, 10.0, 100.0, 1000.0],    # log-spaced lookbacks
    loc_units=16, eq_filters=[16, 8], seis_filters=[16, 8], seis_dense=[16], head=[64, 1],
    activation="tanh", l2_enc=1e-4, l2_head=1e-8,
    lr=1e-3, lr_decay=0.995, batch=256, epochs=20,
    normalize=["earthquakes", "seismicity"],
    p_comp=0.05,                     # compensator subsample per epoch (unbiased, weight 1/p)
    p_val=0.05, seed=0,
    eval_side_deg=1.0, eval_shifts=2)


def td(s):
    import pandas as pd
    return (pd.Timestamp(s) - pd.Timestamp("1990-01-01")) / pd.Timedelta(days=1)


# --------------------------------------------------------------------------------------------- TF + notebook
_TF = None


def tf_setup():
    global _TF
    if _TF is None:
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(1)
        tf.config.threading.set_inter_op_parallelism_threads(1)
        _TF = tf
    return _TF


_NS = None


def fern_namespace():
    """The notebook's implementation cells (4 to 15: imports to the training loop), executed as published."""
    global _NS
    if _NS is None:
        tf_setup()
        nb = json.load(open(NB_PATH))
        ns = {"__name__": "fern_notebook"}
        for i in range(4, 16):
            cell = nb["cells"][i]
            if cell["cell_type"] == "code":
                exec(compile("".join(cell["source"]), f"FERN.ipynb cell {i}", "exec"), ns)
        _NS = ns
    return _NS


# --------------------------------------------------------------------------------------------- C counts
_SO = f"{CACHE}/libseiscounts.so"
_lib = None


def _clib():
    global _lib
    if _lib is None:
        src = f"{HERE}/seis_counts.c"
        if not os.path.exists(_SO) or os.path.getmtime(_SO) < os.path.getmtime(src):
            os.makedirs(CACHE, exist_ok=True)
            subprocess.run(["gcc", "-O3", "-shared", "-fPIC", "-o", _SO, src, "-lm"], check=True)
        lib = ctypes.CDLL(_SO)
        dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        ip = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        lib.seis_counts.argtypes = [ctypes.c_long, dp, dp, dp, ctypes.c_long, dp, dp, dp, dp,
                                    ctypes.c_int, dp, ctypes.c_int, dp, ctypes.c_int, dp, ip]
        lib.seis_counts.restype = None
        _lib = lib
    return _lib


def seis_counts(ts, xq, yq, te, xe, ye, me, M_eff, half_m, T_s):
    """int32 counts (nq, len(M), len(half), len(T)); see seis_counts.c."""
    C = lambda a: np.ascontiguousarray(a, dtype=np.float64)
    nq = len(ts)
    out = np.empty((nq, len(M_eff), len(half_m), len(T_s)), np.int32)
    if nq:
        _clib().seis_counts(nq, C(ts), C(xq), C(yq), len(te), C(te), C(xe), C(ye), C(me),
                            len(M_eff), C(M_eff), len(half_m), C(half_m), len(T_s), C(T_s), out)
    return out


# --------------------------------------------------------------------------------------------- zones
class Zone:
    """One zone: polygon (lat, lon in zone-local degrees), projection, catalogs (time-sorted), location bins."""

    def __init__(self, zi, name, meta, cat, plus, cfg, bin_offset):
        import shapely
        import pyproj
        from shapely.geometry import Polygon
        self.zi, self.name, self.plus = zi, name, plus
        self.mc, self.beta = float(meta["ZMC"][name]), float(meta["BETA"][name])
        self.poly = Polygon(meta["coords"][name])
        shapely.prepare(self.poly)
        self.lat_min, self.lon_min, self.lat_max, self.lon_max = self.poly.bounds
        self.lat0, self.lon0 = self.lat_min, self.lon_min
        lat_c, lon_c = 0.5 * (self.lat_min + self.lat_max), 0.5 * (self.lon_min + self.lon_max)
        self.proj = pyproj.Proj(f"+proj=tmerc +lat_0={lat_c:.6f} +lon_0={lon_c:.6f} +k=1 +x_0=0 +y_0=0 "
                                f"+ellps=WGS84 +units=m +no_defs")
        t = cat[f"{zi}_t"]
        o = np.argsort(t, kind="stable")
        self.t = t[o]
        self.lat, self.lon = cat[f"{zi}_latitude"][o], cat[f"{zi}_longitude"][o]
        self.mag, self.depth = cat[f"{zi}_magnitude"][o], cat[f"{zi}_depth"][o]
        self.ts = EPOCH_1990_S + self.t * DAY_S
        self.x, self.y = self.proj(self.lon, self.lat)
        self.is_tgt = self.mag >= self.mc - 0.05
        fe = np.ones(self.t.size, bool) if plus else self.is_tgt
        fe &= self.mag >= 3.95
        # ComCat has a few negative (above sea level) depths; the notebook's log(1e-3 + depth) needs depth >= 0
        self.fe = dict(ts=self.ts[fe], x=self.x[fe], y=self.y[fe], mag=self.mag[fe], depth=np.maximum(self.depth[fe], 0.0))
        self.tg = dict(t=self.t[self.is_tgt], lat=self.lat[self.is_tgt], lon=self.lon[self.is_tgt])
        # seismicity setups (FERN's magnitudes x square sizes x lookbacks, C order)
        mags = cfg["seis_mags_plus"] if plus else cfg["seis_mags"]
        self.M = np.array([self.mc if m == "mc" else float(m) for m in mags])
        self.half = np.array(cfg["square_km"]) * 1000.0 / 2.0
        self.T = np.array(cfg["lookback_days"]) * DAY_S
        # location bins (the notebook's Rectangles grid, kept where a bin meets the polygon)
        s = cfg["side_deg"]
        self.side = s
        nb_lat = int(math.ceil((self.lat_max - self.lat0) / s)) + 1
        nb_lon = int(math.ceil((self.lon_max - self.lon0) / s)) + 1
        I, J = np.meshgrid(np.arange(nb_lat), np.arange(nb_lon), indexing="ij")
        boxes = shapely.box(self.lat0 + I.ravel() * s, self.lon0 + J.ravel() * s, self.lat0 + (I.ravel() + 1) * s,
                            self.lon0 + (J.ravel() + 1) * s)
        hit = shapely.intersects(boxes, self.poly)
        self.bin_map = np.full(nb_lat * nb_lon, -1, np.int64)
        self.bin_map[hit] = bin_offset + np.arange(hit.sum())
        self.bin_map = self.bin_map.reshape(nb_lat, nb_lon)
        self.n_bins = int(hit.sum())

    def bins_of(self, lat, lon):
        i = np.clip(np.floor((lat - self.lat0) / self.side).astype(int), 0, self.bin_map.shape[0] - 1)
        j = np.clip(np.floor((lon - self.lon0) / self.side).astype(int), 0, self.bin_map.shape[1] - 1)
        b = self.bin_map[i, j]
        if (b < 0).any():   # a point on a bin edge outside the polygon's bins: take the nearest kept bin
            bad = np.nonzero(b < 0)[0]
            ii, jj = np.nonzero(self.bin_map >= 0)
            for k in bad:
                d = (ii - i[k]) ** 2 + (jj - j[k]) ** 2
                q = np.argmin(d)
                b[k] = self.bin_map[ii[q], jj[q]]
        return b

    def lattice(self, u_lat, u_lon, side):
        """Points lat0 + u_lat + i side, lon0 + u_lon + j side inside the polygon."""
        import shapely
        ni = int(math.floor((self.lat_max - self.lat0 - u_lat) / side)) + 1
        nj = int(math.floor((self.lon_max - self.lon0 - u_lon) / side)) + 1
        LA = (self.lat0 + u_lat + np.arange(ni) * side)[:, None] * np.ones((1, nj))
        LO = np.ones((ni, 1)) * (self.lon0 + u_lon + np.arange(nj) * side)[None, :]
        LA, LO = LA.ravel(), LO.ravel()
        k = shapely.contains_xy(self.poly, LA, LO)
        return LA[k], LO[k]

    def eq_tables(self, hist_ts, N, window_s):
        """FERN's _catalog_features_limited_earthquakes before the feature functions: for each history time h the
        (at most) N most recent feature quakes with h - window <= t <= h, most recent first, padded with the
        notebook's mock quake. Columns: x, y, magnitude, depth, (h + 1e-3) - t in seconds (the notebook's
        t + 1e-3 - df.time, computed in the same order so that the time features match it bit for bit)."""
        te, xe, ye, me, de = (self.fe[k] for k in ("ts", "x", "y", "mag", "depth"))
        hist_ts = np.asarray(hist_ts, float)
        out = np.empty((hist_ts.size, N, 5))
        hi = np.searchsorted(te, hist_ts, side="right")
        lo = np.searchsorted(te, hist_ts - window_s, side="left")
        for k in range(hist_ts.size):
            a, b = max(lo[k], hi[k] - N), hi[k]
            idx = np.arange(b - 1, a - 1, -1)
            n = idx.size
            h = hist_ts[k]
            if n:
                out[k, :n, 0], out[k, :n, 1], out[k, :n, 2] = xe[idx], ye[idx], me[idx]
                out[k, :n, 3], out[k, :n, 4] = de[idx], (h + 1e-3) - te[idx]
            if n < N:
                if n:
                    mock = (xe[idx].mean(), ye[idx].mean(), -3.0, de[idx].mean(), (h + 1e-3) - te[idx].min())
                else:
                    mock = (0.0, 0.0, -3.0, 100.0, (h + 1e-3) - 0.0)
                out[k, n:, :] = mock
        return out

    def counts(self, hist_ts, x, y):
        return seis_counts(hist_ts, x, y, self.fe["ts"], self.fe["x"], self.fe["y"], self.fe["mag"],
                           self.M - 0.05, self.half, self.T)

    def setup_consts(self):
        """The 6 constant seismicity feature functions per setup, C order (m, s, l): exp(M), 1/exp(M), 1/T, log T,
        1/S, log S (S the square side in metres, T the lookback in seconds), as DEFAULT_SEISMICITY_RATE_FUNCTIONS."""
        rows = []
        for m in self.M:
            for s in self.half * 2.0:
                for T in self.T:
                    rows.append([np.exp(m), 1 / np.exp(m), 1 / T, np.log(T), 1 / s, np.log(s)])
        return np.array(rows)


def load_zones(plus, cfg=BASE_CFG):
    meta = json.load(open(f"{PREP}/zones_meta.json"))
    cat = np.load(f"{PREP}/zone_catalogs.npz")
    zones, off = [], 0
    for zi, z in enumerate(meta["ZN"]):
        zn = Zone(zi, z, meta, cat, plus, cfg, off)
        off += zn.n_bins
        zones.append(zn)
    return zones, off


# --------------------------------------------------------------------------------------------- examples
class Examples:
    """All FERN training examples of a period [Ta, Tb) (days): per zone the intervals between consecutive targets
    (history = previous target or Ta, end = next target or Tb) and, per interval, the lattice of side `side`
    through the next target (random shift for the closing interval), inside the polygon."""

    def __init__(self, zones, Ta, Tb, cfg, seed=0):
        rng = np.random.RandomState(seed)
        side = cfg["side_deg"]
        N, win = cfg["max_earthquakes"], cfg["recent_window_days"] * DAY_S
        iv_z, iv_h, iv_dt, iv_ev, tabs = [], [], [], [], []
        P = dict(iv=[], x=[], y=[], b=[], ev=[])
        n_iv = 0
        for zn in zones:
            tg = zn.tg
            k = (tg["t"] >= Ta) & (tg["t"] < Tb)
            et, ela, elo = tg["t"][k], tg["lat"][k], tg["lon"][k]
            hist = np.r_[Ta, et]
            end = np.r_[et, Tb]
            ev = np.r_[np.ones(et.size, bool), False]
            dt = (end - hist) * DAY_S
            assert (dt > 0).all(), zn.name
            u_lat = np.r_[np.mod(ela - zn.lat0, side), rng.uniform(0, side)]
            u_lon = np.r_[np.mod(elo - zn.lon0, side), rng.uniform(0, side)]
            for j in range(hist.size):
                la, lo = zn.lattice(u_lat[j], u_lon[j], side)
                isev = np.zeros(la.size, bool)
                if ev[j]:
                    d = np.abs(la - ela[j]) + np.abs(lo - elo[j])
                    if la.size and d.min() < 1e-6:
                        q = int(np.argmin(d))
                        la, lo, isev = np.r_[la[q], np.delete(la, q)], np.r_[lo[q], np.delete(lo, q)], np.r_[True, np.zeros(la.size - 1, bool)]
                        la[0], lo[0] = ela[j], elo[j]
                    else:                      # target on the polygon edge: add its own point
                        la, lo, isev = np.r_[ela[j], la], np.r_[elo[j], lo], np.r_[True, isev]
                x, y = zn.proj(lo, la)
                P["iv"].append(np.full(la.size, n_iv + j, np.int32))
                P["x"].append(x); P["y"].append(y); P["b"].append(zn.bins_of(la, lo).astype(np.int32)); P["ev"].append(isev)
            hts = EPOCH_1990_S + hist * DAY_S
            tabs.append(zn.eq_tables(hts, N, win))
            iv_z.append(np.full(hist.size, zn.zi, np.int32)); iv_h.append(hts); iv_dt.append(dt); iv_ev.append(ev)
            n_iv += hist.size
        self.iv_zone, self.iv_hts, self.iv_dt, self.iv_ev = (np.concatenate(a) for a in (iv_z, iv_h, iv_dt, iv_ev))
        self.tables = np.concatenate(tabs)
        self.pt_iv = np.concatenate(P["iv"])
        self.pt_x, self.pt_y = np.concatenate(P["x"]), np.concatenate(P["y"])
        self.pt_bin, self.pt_ev = np.concatenate(P["b"]), np.concatenate(P["ev"])
        self.zones = zones
        self.n_events = int(self.pt_ev.sum())

    def sample(self, p, rng):
        """Indices of the event points and of a Bernoulli(p) sample of the other points, with Lambda weights."""
        keep = self.pt_ev | (rng.random_sample(self.pt_ev.size) < p)
        idx = np.nonzero(keep)[0]
        w = np.where(self.pt_ev[idx], 1.0, 1.0 / p)
        return idx, w

    def arrays(self, idx, w):
        """Model inputs for the chosen points: table index, point xy, counts, bin, delta_time, mask, weight."""
        iv = self.pt_iv[idx]
        cnt = None
        parts = []
        for zn in self.zones:
            k = np.nonzero(self.iv_zone[iv] == zn.zi)[0]
            if k.size:
                c = zn.counts(self.iv_hts[iv[k]], self.pt_x[idx[k]], self.pt_y[idx[k]])
                parts.append((k, c.reshape(k.size, -1)))
        cnt = np.zeros((idx.size, parts[0][1].shape[1]), np.float64)
        for k, c in parts:
            cnt[k] = c
        return dict(ti=iv.astype(np.int64), pt=np.c_[self.pt_x[idx], self.pt_y[idx]], cnt=cnt,
                    lb=self.pt_bin[idx].astype(np.float64), dt=self.iv_dt[iv][:, None], mk=self.pt_ev[idx].astype(np.float64)[:, None],
                    w=np.asarray(w, float)[:, None])


# --------------------------------------------------------------------------------------------- scalers
def eq_feature_np(pt, tab):
    """The notebook's DEFAULT_CATALOG_FUNCTIONS from compact inputs (numpy, for scaler statistics)."""
    dx = pt[:, None, 0] - tab[:, :, 0]
    dy = pt[:, None, 1] - tab[:, :, 1]
    dist = np.sqrt(dx ** 2 + dy ** 2)
    mag, dep, el = tab[:, :, 2], tab[:, :, 3], tab[:, :, 4]
    return np.stack([1 / (dist + 1e-3), np.log(dist + 1e-3), dx, dy, np.exp(mag), 1 / np.exp(mag),
                     np.log(1e-3 + dep), dep, np.log(el), 1 / el], -1)


def seis_feature_np(cnt, consts):
    n = cnt[:, :, None]
    c = np.broadcast_to(consts[None], (cnt.shape[0],) + consts.shape)
    return np.concatenate([n, c], -1)


def fit_scalers(ex, arr, cfg, consts_by_zone):
    """Mean/std per feature function over (examples, setups or quakes), as the notebook's StandardScaler with
    feature_axes (0,1,2) / (0,...,4); delta_time: log, over every lattice point of the period (its full grid)."""
    out = {}
    nonev = np.nonzero(arr["mk"][:, 0] == 0)[0]
    s1, s2, n = np.zeros(10), np.zeros(10), 0
    for a in range(0, nonev.size, 20000):
        q = nonev[a:a + 20000]
        f = eq_feature_np(arr["pt"][q], ex.tables[arr["ti"][q]]).reshape(-1, 10)
        s1 += f.sum(0); s2 += (f ** 2).sum(0); n += f.shape[0]
    mu = s1 / n
    sd = np.sqrt(np.maximum(s2 / n - mu ** 2, 0))
    sd[sd == 0] = 1.0
    out["eq_mean"], out["eq_std"] = mu, sd
    cnt = arr["cnt"][nonev]
    zz = ex.iv_zone[arr["ti"][nonev]]
    s1, s2, n = np.zeros(7), np.zeros(7), 0
    for z in np.unique(zz):
        f = seis_feature_np(cnt[zz == z], consts_by_zone[z]).reshape(-1, 7)
        s1 += f.sum(0); s2 += (f ** 2).sum(0); n += f.shape[0]
    mu = s1 / n
    sd = np.sqrt(np.maximum(s2 / n - mu ** 2, 0))
    sd[sd == 0] = 1.0
    out["seis_mean"], out["seis_std"] = mu, sd
    ldt = np.log(ex.iv_dt[ex.pt_iv])
    out["dt_mean"], out["dt_std"] = float(ldt.mean()), float(ldt.std())
    if "earthquakes" not in cfg["normalize"]:
        out["eq_mean"], out["eq_std"] = np.zeros(10), np.ones(10)
    if "seismicity" not in cfg["normalize"]:
        out["seis_mean"], out["seis_std"] = np.zeros(7), np.ones(7)
    return out


# --------------------------------------------------------------------------------------------- model
def twin_builders():
    """Twins of the notebook's order_invariant_cnn_model and cnn_1d_model for speed on a CPU in float64: each
    Conv2D with kernel (1, F) on a (rows, F, 1) input is the same as a row-wise matmul. The twins keep the
    Conv2D kernel shape (1, F, 1, filters) and its glorot_uniform initializer (same fans), zero bias, the
    activation and the regularizer; outputs are checked equal to the notebook's models with copied weights."""
    tf = tf_setup()

    class RowConv(tf.keras.layers.Layer):
        def __init__(self, filters, activation, reg, **kw):
            super().__init__(dtype="float64", **kw)
            self.filters, self.act, self.reg = filters, tf.keras.activations.get(activation), reg

        def build(self, input_shape):
            F = int(input_shape[-1])
            self.kernel = self.add_weight("kernel", shape=(1, F, 1, self.filters), dtype="float64",
                                          initializer=tf.keras.initializers.GlorotUniform(), regularizer=self.reg)
            self.bias = self.add_weight("bias", shape=(self.filters,), dtype="float64", initializer="zeros")

        def call(self, x):
            return self.act(tf.tensordot(x, self.kernel[0, :, 0, :], axes=[[2], [0]]) + self.bias)

    def order_invariant(name, input_shape, cnn_filters, activation="relu", kernel_regularization=None):
        i = tf.keras.layers.Input(shape=input_shape, name=name, dtype="float64")
        h = i
        for k, f in enumerate(cnn_filters):
            h = RowConv(f, activation, kernel_regularization, name=f"{name}_{k}_cnn")(h)
        out = tf.keras.layers.Lambda(lambda x: tf.reduce_sum(x, axis=1), dtype="float64")(h)
        return tf.keras.models.Model(inputs=i, outputs=out)

    def cnn_1d(name, input_shape, cnn_filters, dense_units, activation="relu", kernel_regularization=None):
        i = tf.keras.layers.Input(shape=input_shape, name=name, dtype="float64")
        h = i
        for k, f in enumerate(cnn_filters):
            h = RowConv(f, activation, kernel_regularization, name=f"{name}_{k}_cnn")(h)
        h = tf.keras.layers.Flatten(dtype="float64")(h)
        for k, u in enumerate(dense_units):
            h = tf.keras.layers.Dense(units=u, name=f"{name}_{k}_dense", dtype="float64", activation=activation,
                                      kernel_regularizer=kernel_regularization)(h)
        return tf.keras.models.Model(inputs=i, outputs=h)

    return order_invariant, cnn_1d


def build_model(cfg, n_bins, n_setups, consts_tab, sc, twins=True):
    """FERN on compact inputs: location one-hot dense (as a lookup), the notebook's recent-earthquakes and
    seismicity encoders (or their checked twins) fed by in-graph feature functions, and the notebook's
    cumulative_hazard_model head. consts_tab: (n_zones, n_setups, 6) constant seismicity functions per zone (mc
    differs by zone), gathered by a zone id appended to the counts input (last column)."""
    tf = tf_setup()
    ns = fern_namespace()
    gin = ns["gin"]
    N = cfg["max_earthquakes"]
    l2e = tf.keras.regularizers.l2(cfg["l2_enc"])
    l2h = tf.keras.regularizers.l2(cfg["l2_head"])
    act = cfg["activation"]
    if twins:
        oi_model, c1_model = twin_builders()
    else:
        oi_model, c1_model = ns["order_invariant_cnn_model"], ns["cnn_1d_model"]

    class OneHotDense(tf.keras.layers.Layer):
        """fully_connected_model(name, n_bins, [16]) on a one-hot location vector, as a row lookup:
        tanh(onehot @ W + b) == tanh(W[bin] + b); W glorot_normal of shape (n_bins, units), l2 on W."""

        def __init__(self, n, units, reg, **kw):
            super().__init__(dtype="float64", **kw)
            self.n, self.units, self.reg = n, units, reg

        def build(self, input_shape):
            self.kernel = self.add_weight("kernel", shape=(self.n, self.units), dtype="float64",
                                          initializer=tf.keras.initializers.glorot_normal(), regularizer=self.reg)
            self.bias = self.add_weight("bias", shape=(self.units,), dtype="float64", initializer="zeros")

        def call(self, x):
            idx = tf.cast(tf.round(x[:, 0]), tf.int32)
            return tf.tanh(tf.gather(self.kernel, idx) + self.bias)

    class EqFeatures(tf.keras.layers.Layer):
        """DEFAULT_CATALOG_FUNCTIONS from (point row + N quake rows), then the StandardScaler."""

        def __init__(self, mean, std, **kw):
            super().__init__(dtype="float64", **kw)
            self.mean = tf.constant(np.asarray(mean, float).reshape(1, 1, -1))
            self.std = tf.constant(np.asarray(std, float).reshape(1, 1, -1))

        def call(self, inp):
            p, e = inp[:, :1, :], inp[:, 1:, :]
            dx, dy = p[..., 0] - e[..., 0], p[..., 1] - e[..., 1]
            dist = tf.sqrt(dx ** 2 + dy ** 2)
            mag, dep, el = e[..., 2], e[..., 3], e[..., 4]
            f = tf.stack([1 / (dist + 1e-3), tf.math.log(dist + 1e-3), dx, dy, tf.exp(mag), 1 / tf.exp(mag),
                          tf.math.log(1e-3 + dep), dep, tf.math.log(el), 1 / el], -1)
            return (f - self.mean) / self.std

    class SeisFeatures(tf.keras.layers.Layer):
        """DEFAULT_SEISMICITY_RATE_FUNCTIONS from raw counts (+ zone id in the last column), then the scaler."""

        def __init__(self, consts, mean, std, **kw):
            super().__init__(dtype="float64", **kw)
            self.consts = tf.constant(np.asarray(consts, float))          # (Z, S, 6)
            self.mean = tf.constant(np.asarray(mean, float).reshape(1, 1, -1))
            self.std = tf.constant(np.asarray(std, float).reshape(1, 1, -1))

        def call(self, inp):
            n = inp[:, :-1]
            z = tf.cast(tf.round(inp[:, -1]), tf.int32)
            c = tf.gather(self.consts, z)                                  # (B, S, 6)
            f = tf.concat([n[:, :, None], c], -1)
            return (f - self.mean) / self.std

    # location
    i_loc = tf.keras.layers.Input(shape=(1,), name="current_location", dtype="float64")
    loc_model = tf.keras.Model(i_loc, OneHotDense(n_bins, cfg["loc_units"], l2e, name="location_onehot_dense")(i_loc))
    # recent earthquakes
    i_eq = tf.keras.layers.Input(shape=(N + 1, 5), name="earthquakes", dtype="float64")
    eq_cnn = oi_model("earthquakes_cnn", (N, 10), cfg["eq_filters"], act, l2e)
    eq_model = tf.keras.Model(i_eq, eq_cnn(EqFeatures(sc["eq_mean"], sc["eq_std"], name="eq_features")(i_eq)))
    # seismicity
    i_se = tf.keras.layers.Input(shape=(n_setups + 1,), name="seismicity", dtype="float64")
    se_cnn = c1_model("seismicity_cnn", (n_setups, 7), cfg["seis_filters"], cfg["seis_dense"], act, l2e)
    se_model = tf.keras.Model(i_se, se_cnn(SeisFeatures(consts_tab, sc["seis_mean"], sc["seis_std"], name="seis_features")(i_se)))
    # head
    dt_scaler = ns["StandardScaler"](feature_axes=(0, 1))
    dt_scaler.mean, dt_scaler.std = np.float64(sc["dt_mean"]), np.float64(sc["dt_std"])
    with gin.unlock_config():
        gin.bind_parameter("cumulative_hazard_model.layer_sizes", list(cfg["head"]))
        gin.bind_parameter("cumulative_hazard_model.kernel_regularization", l2h)
    model = ns["cumulative_hazard_model"]({"current_location": loc_model, "earthquakes": eq_model, "seismicity": se_model},
                                          True, dt_scaler)
    order = list(ns["cumulative_hazard_inputs_order"]([i.name for i in model.inputs]))
    names = [i.name for i in model.inputs]
    assert names == order, (names, order)
    return model, order


def head_parts(model):
    """Weights of the head (for evaluating Lambda at several delta_times from one embedding); checked against the
    full model in tests. Returns (embedding model, numpy head function)."""
    tf = tf_setup()
    ns = fern_namespace()
    concat = model.get_layer("concatenated_embeddings")
    dense = [n.outbound_layer for n in concat._outbound_nodes][0]
    emb_model = tf.keras.Model(model.inputs, dense.output)
    pos = [l for l in model.layers if isinstance(l, tf.keras.layers.Dense) and isinstance(l.kernel_constraint, ns["NonNegativeFloat64"])]
    neg = [l for l in model.layers if isinstance(l, tf.keras.layers.Dense) and isinstance(l.kernel_constraint, ns["NonPositiveFloat64"])]
    assert len(pos) == 2 and len(neg) == 2
    dpos, opos = sorted(pos, key=lambda l: l.kernel.shape[0])      # (1, h) for delta time, (h, 1) output
    dneg, oneg = sorted(neg, key=lambda l: l.kernel.shape[0])
    Wdp, bdp = [w.numpy() for w in dpos.weights]
    Wdn, bdn = [w.numpy() for w in dneg.weights]
    Wop, bop = [w.numpy() for w in opos.weights]
    Won, bon = [w.numpy() for w in oneg.weights]
    half = Wdp.shape[1]
    return emb_model, dict(Wdp=Wdp, bdp=bdp, Wdn=Wdn, bdn=bdn, Wop=Wop, bop=bop, Won=Won, bon=bon, half=half)


def head_np(H, emb, ldt_n):
    """Lambda (cumulative hazard per cell) for embeddings emb (B, 2h) at standardized log delta_times ldt_n (B, K):
    softplus(Wop . tanh(ldt*Wdp + bdp + e1) + bop + Won . tanh(ldt*Wdn + bdn + e2) + bon); also dLambda/d ldt_n."""
    h = H["half"]
    e1, e2 = emb[:, None, :h], emb[:, None, h:]
    a1 = np.tanh(ldt_n[:, :, None] * H["Wdp"][0][None, None, :] + H["bdp"] + e1)
    a2 = np.tanh(ldt_n[:, :, None] * H["Wdn"][0][None, None, :] + H["bdn"] + e2)
    o = a1 @ H["Wop"][:, 0] + H["bop"][0] + a2 @ H["Won"][:, 0] + H["bon"][0]
    lam = np.logaddexp(0.0, o)
    do = ((1 - a1 ** 2) * H["Wdp"][0]) @ H["Wop"][:, 0] + ((1 - a2 ** 2) * H["Wdn"][0]) @ H["Won"][:, 0]
    sig = 1.0 / (1.0 + np.exp(-o))
    return lam, sig * do


# --------------------------------------------------------------------------------------------- training
def make_fns(model, order, area):
    tf = tf_setup()
    ns = fern_namespace()
    f64 = tf.float64
    spec = [tf.TensorSpec([None, None, 5], f64), tf.TensorSpec([None, None], f64), tf.TensorSpec([None, 1], f64),
            tf.TensorSpec([None, 1], f64), tf.TensorSpec([None, 1], f64), tf.TensorSpec([None, 1], f64)]

    def tensors(eq, se, lb, dt, mk):
        d = {"current_location": lb, "delta_time": dt, "earthquakes": eq, "earthquakes_mask": mk, "seismicity": se}
        return [d[n] for n in order]

    opt = tf.keras.optimizers.Adam(learning_rate=1e-3)

    @tf.function(input_signature=spec)
    def train_step(eq, se, lb, dt, mk, wt):
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(dt)
            cum, mask = model(tensors(eq, se, lb, dt, mk), training=True)
            hazard = ns["hazard_from_cumulative_hazard"](cum, tape, dt, area)
            data_loss = tf.reduce_sum(wt * cum - tf.math.log(1e-20 + hazard) * mask)
            loss = data_loss + tf.add_n(model.losses)
        grads = tape.gradient(loss, model.trainable_weights)
        opt.apply_gradients(zip(grads, model.trainable_weights))
        return data_loss

    @tf.function(input_signature=spec)
    def eval_step(eq, se, lb, dt, mk, wt):
        with tf.GradientTape() as tape:
            tape.watch(dt)
            cum, mask = model(tensors(eq, se, lb, dt, mk), training=False)
        hazard = ns["hazard_from_cumulative_hazard"](cum, tape, dt, area)
        return tf.reduce_sum(wt * cum - tf.math.log(1e-20 + hazard) * mask), cum, hazard

    return opt, train_step, eval_step


def batch_inputs(arr, sel, tables, zone_col):
    """eq (B, N+1, 5) with the point row first; seismicity counts with the zone id appended."""
    tab = tables[arr["ti"][sel]]
    pt = arr["pt"][sel]
    prow = np.zeros((pt.shape[0], 1, 5))
    prow[:, 0, :2] = pt
    eq = np.concatenate([prow, tab], 1)
    se = np.c_[arr["cnt"][sel], zone_col[sel]]
    return eq, se, arr["lb"][sel][:, None], arr["dt"][sel], arr["mk"][sel], arr["w"][sel]


def total_loss(eval_step, arr, tables, zone_col, bs=4096):
    tot = 0.0
    n = arr["ti"].size
    for a in range(0, n, bs):
        sel = np.arange(a, min(n, a + bs))
        l, _, _ = eval_step(*batch_inputs(arr, sel, tables, zone_col))
        tot += float(l)
    return tot


def save_weights(model, path):
    np.savez(path, *model.get_weights())


def load_weights(model, path):
    d = np.load(path)
    model.set_weights([d[f"arr_{i}"] for i in range(len(d.files))])


def train_run(variant, Ta, Tb, Va, Vb, cfg, out_dir, log=print, max_epochs=None, keep="best"):
    """Train FERN ('fern') or FERN+ ('fern_plus') on [Ta, Tb) with validation on [Va, Vb) (or none if Va is None).
    keep='best' saves the weights of the epoch with the lowest validation loss; 'last' the final epoch's."""
    tf = tf_setup()
    plus = variant == "fern_plus"
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.RandomState(cfg["seed"])
    tf.random.set_seed(cfg["seed"])
    t0 = time.time()
    zones, n_bins = load_zones(plus, cfg)
    ex = Examples(zones, Ta, Tb, cfg, seed=cfg["seed"])
    log(f"[{variant}] train [{Ta:g},{Tb:g}): {ex.iv_zone.size} intervals, {ex.n_events} targets, {ex.pt_iv.size} lattice points, "
        f"{n_bins} bins, {time.time() - t0:.0f} s")
    vx = None
    if Va is not None:
        vx = Examples(zones, Va, Vb, cfg, seed=cfg["seed"] + 1)
        vi, vw = vx.sample(cfg["p_val"], np.random.RandomState(12345))
        varr = vx.arrays(vi, vw)
        vzone = vx.iv_zone[varr["ti"]].astype(np.float64)
        log(f"[{variant}] valid [{Va:g},{Vb:g}): {vx.n_events} targets, {vi.size} sampled points")
    consts = np.stack([zn.setup_consts() for zn in zones])
    n_setups = consts.shape[1]
    idx, w = ex.sample(cfg["p_comp"], rng)
    arr = ex.arrays(idx, w)
    sc = fit_scalers(ex, arr, cfg, {zn.zi: zn.setup_consts() for zn in zones})
    np.savez(f"{out_dir}/scalers.npz", **{k: np.asarray(v) for k, v in sc.items()})
    model, order = build_model(cfg, n_bins, n_setups, consts, sc)
    area = cfg["side_deg"] ** 2
    opt, train_step, eval_step = make_fns(model, order, area)
    json.dump(dict(cfg=cfg, variant=variant, Ta=Ta, Tb=Tb, Va=Va, Vb=Vb, n_bins=n_bins, n_setups=n_setups, order=order,
                   n_params=int(model.count_params())), open(f"{out_dir}/config.json", "w"), indent=1)
    log(f"[{variant}] model: {model.count_params()} parameters; setup {time.time() - t0:.0f} s")
    hist = []
    best = np.inf
    lr = cfg["lr"]
    E = cfg["epochs"] if max_epochs is None else max_epochs
    for ep in range(E):
        te = time.time()
        if ep > 0:
            idx, w = ex.sample(cfg["p_comp"], rng)
            arr = ex.arrays(idx, w)
        zone_col = ex.iv_zone[arr["ti"]].astype(np.float64)
        opt.learning_rate.assign(lr)
        lr *= cfg["lr_decay"]
        perm = rng.permutation(idx.size)
        bs = cfg["batch"]
        tl = 0.0
        for a in range(0, perm.size, bs):
            sel = perm[a:a + bs]
            tl += float(train_step(*batch_inputs(arr, sel, ex.tables, zone_col)))
        vl = total_loss(eval_step, varr, vx.tables, vzone) if vx is not None else np.nan
        rec = dict(epoch=ep + 1, train_loss_sampled=tl, valid_loss=vl, n_train=int(idx.size), seconds=time.time() - te)
        hist.append(rec)
        if (keep == "best" and vl < best) or vx is None:     # no validation: the chosen weights are the last epoch's
            best = vl
            save_weights(model, f"{out_dir}/weights_best.npz")
        save_weights(model, f"{out_dir}/weights_last.npz")
        json.dump(hist, open(f"{out_dir}/history.json", "w"), indent=1)
        log(f"[{variant}] epoch {ep + 1}: train(sampled) {tl:.1f}  valid {vl:.1f}  per valid target {vl / max(1, vx.n_events) if vx else np.nan:.4f}  "
            f"{rec['seconds']:.0f} s")
    return model, hist


# --------------------------------------------------------------------------------------------- forecasting
class Forecaster:
    """A trained FERN / FERN+ run as forecasts: ln rate density (per day per km^2) of M >= mc quakes at points and
    expected M >= mc counts over the zone, conditioning on the targets (M >= mc) reported more than `delay` before."""

    def __init__(self, run_dir, weights="weights_best.npz"):
        info = json.load(open(f"{run_dir}/config.json"))
        self.cfg, self.variant = info["cfg"], info["variant"]
        self.plus = self.variant == "fern_plus"
        self.zones, n_bins = load_zones(self.plus, self.cfg)
        assert n_bins == info["n_bins"]
        sc = dict(np.load(f"{run_dir}/scalers.npz"))
        sc = {k: (float(v) if v.ndim == 0 else v) for k, v in sc.items()}
        self.sc = sc
        consts = np.stack([zn.setup_consts() for zn in self.zones])
        self.model, self.order = build_model(self.cfg, n_bins, consts.shape[1], consts, sc)
        load_weights(self.model, f"{run_dir}/{weights}")
        self.area = self.cfg["side_deg"] ** 2
        _, _, self.eval_step = make_fns(self.model, self.order, self.area)
        self.emb_model, self.H = head_parts(self.model)
        self.N = self.cfg["max_earthquakes"]
        self.win = self.cfg["recent_window_days"] * DAY_S

    def zone(self, z):
        return self.zones[z] if isinstance(z, (int, np.integer)) else next(zn for zn in self.zones if zn.name == z)

    def _inputs(self, zn, hist_days, lat, lon, tables=None, tab_idx=None):
        hts = EPOCH_1990_S + np.asarray(hist_days, float) * DAY_S
        x, y = zn.proj(lon, lat)
        if tables is None:
            tables, tab_idx = zn.eq_tables(hts, self.N, self.win), np.arange(hts.size)
        pt = np.c_[x, y]
        prow = np.zeros((pt.shape[0], 1, 5))
        prow[:, 0, :2] = pt
        eq = np.concatenate([prow, tables[tab_idx]], 1)
        cnt = zn.counts(hts, x, y).reshape(hts.size, -1).astype(np.float64)
        se = np.c_[cnt, np.full(hts.size, zn.zi, float)]
        lb = zn.bins_of(np.asarray(lat), np.asarray(lon)).astype(np.float64)[:, None]
        return eq, se, lb

    CATALOG_START = -6209.0     # 1973-01-01 in days since 1990-01-01: pseudo-history (as FERN's period-start edge)

    def last_target_before(self, zn, t_days):
        """History time (days) of the last target with time < t (strict); the catalog start if there is none."""
        tt = zn.tg["t"]
        j = np.searchsorted(tt, t_days, side="left") - 1
        return np.where(j >= 0, tt[np.maximum(j, 0)], self.CATALOG_START), j

    def log_rate(self, z, t, la, lo, delay):
        """ln rate density (per day per km^2) at targets (days, zone-local degrees), information up to t - delay."""
        zn = self.zone(z)
        t, la, lo = (np.asarray(a, float) for a in (t, la, lo))
        h, j = self.last_target_before(zn, t - delay)
        assert np.isfinite(h).all()
        eq, se, lb = self._inputs(zn, h, la, lo)
        dt = ((t - h) * DAY_S)[:, None]
        _, cum, hz = self.eval_step(eq, se, lb, dt, np.zeros_like(dt), np.zeros_like(dt))
        haz_per_day_cell = hz.numpy()[:, 0] * self.area             # notebook hazard (per day per deg^2) x cell deg^2
        a_km2 = (self.cfg["side_deg"] * KM_PER_DEG) ** 2 * np.cos(np.radians(la))
        return np.log(haz_per_day_cell / a_km2)

    def expected(self, z, edges, delay, seed=0, n_shifts=None, side=None, chunk=40, return_detail=False):
        """Expected M >= mc count per block [edges[i], edges[i+1]): for each history (the last target known, i.e.
        reported more than `delay` before), the time integral of the hazard is exact (differences of Lambda at the
        piece ends); the zone integral is a lattice sum (spacing `side`) with an independent uniform random shift per
        history and shift draw (an unbiased estimate of the spatial integral). E: mean over the n_shifts draws;
        V: Monte Carlo variance of E, the sum over histories of the between-draw variance of each history's
        per-block contribution divided by n_shifts."""
        zn = self.zone(z)
        side = self.cfg["eval_side_deg"] if side is None else side
        n_shifts = self.cfg["eval_shifts"] if n_shifts is None else n_shifts
        edges = np.asarray(edges, float)
        T1, T2 = edges[0], edges[-1]
        tt = zn.tg["t"]
        j0 = np.searchsorted(tt, T1 - delay, side="left") - 1
        j1 = np.searchsorted(tt, T2 - delay, side="left") - 1
        if j0 < 0:      # no target before the period: the catalog start acts as the first history (FERN's edge)
            tt = np.r_[self.CATALOG_START, tt]
            j0, j1 = j0 + 1, j1 + 1
        hs = tt[j0:j1 + 1]
        starts = np.maximum(hs + delay, T1)
        ends = np.minimum(np.r_[tt[j0 + 1:j1 + 1] + delay, T2], T2)
        nb = edges.size - 1
        contrib = np.zeros((n_shifts, hs.size, nb))
        rng = np.random.RandomState([seed, zn.zi, 7])
        wgt = (side / self.cfg["side_deg"]) ** 2
        for c0 in range(0, hs.size, chunk):
            cs = np.arange(c0, min(hs.size, c0 + chunk))
            hts = EPOCH_1990_S + hs[cs] * DAY_S
            tabs = zn.eq_tables(hts, self.N, self.win)
            for s in range(n_shifts):
                rows_h, LA, LO = [], [], []
                for k, c in enumerate(cs):
                    u = rng.uniform(0, side, 2)
                    la, lo = zn.lattice(u[0], u[1], side)
                    rows_h.append(np.full(la.size, k)); LA.append(la); LO.append(lo)
                rh, LA, LO = np.concatenate(rows_h).astype(int), np.concatenate(LA), np.concatenate(LO)
                if rh.size == 0:
                    continue
                x, y = zn.proj(LO, LA)
                prow = np.zeros((rh.size, 1, 5)); prow[:, 0, 0], prow[:, 0, 1] = x, y
                cnt = zn.counts(hts[rh], x, y).reshape(rh.size, -1).astype(np.float64)
                se = np.c_[cnt, np.full(rh.size, zn.zi, float)]
                lb = zn.bins_of(LA, LO).astype(np.float64)[:, None]
                emb = np.empty((rh.size, 2 * self.H["half"]))
                for a in range(0, rh.size, 4096):
                    sl = slice(a, a + 4096)
                    eq = np.concatenate([prow[sl], tabs[rh[sl]]], 1)
                    d = {"current_location": lb[sl], "delta_time": np.ones((eq.shape[0], 1)), "earthquakes": eq,
                         "earthquakes_mask": np.zeros((eq.shape[0], 1)), "seismicity": se[sl]}
                    emb[sl] = self.emb_model([d[n] for n in self.order], training=False).numpy()
                for k, c in enumerate(cs):
                    a_, b_ = starts[c], ends[c]
                    e = emb[rh == k]
                    if b_ <= a_ or e.shape[0] == 0:
                        continue
                    bnd = np.r_[a_, edges[(edges > a_) & (edges < b_)], b_]
                    ldt = (np.log((bnd - hs[c]) * DAY_S) - self.sc["dt_mean"]) / self.sc["dt_std"]
                    lam, _ = head_np(self.H, e, np.broadcast_to(ldt, (e.shape[0], ldt.size)))
                    seg = np.diff(lam, axis=1).sum(0) * wgt
                    bi = np.clip(np.searchsorted(edges, bnd[:-1], side="right") - 1, 0, nb - 1)
                    np.add.at(contrib[s, c], bi, seg)
        E = contrib.mean(0).sum(0)
        V = (contrib.var(0, ddof=1).sum(0) / n_shifts) if n_shifts > 1 else np.zeros(nb)
        if return_detail:
            return E, V, contrib, hs
        return E, V


# --------------------------------------------------------------------------------------------- delay-trained FERN
class DelayExamples:
    """Training examples for the forecast's information set (quakes reported at least `delay` days before t): the
    intensity at t is FERN's hazard from history s = the last target before t - delay, at delta_time t - s (exactly
    as Forecaster uses it). Per history s_j the piece (t_j + delay, t_{j+1} + delay] within [Ta, Tb) contributes the
    compensator Lambda(b - s) - Lambda(a - s) on a lattice with a uniform random shift (unbiased zone integral), and
    every target t_i in [Ta, Tb) contributes log hazard at its point and delta_time t_i - s_h(i). The network,
    features, head and loss form are FERN's; only the conditioning time and the delta_time range change."""

    def __init__(self, zones, Ta, Tb, cfg, delay, seed=0):
        rng = np.random.RandomState(seed)
        side = cfg["side_deg"]
        N, win = cfg["max_earthquakes"], cfg["recent_window_days"] * DAY_S
        H = dict(z=[], hts=[], dta=[], dtb=[])
        P = dict(h=[], x=[], y=[], b=[])
        Q = dict(h=[], x=[], y=[], b=[], dt=[])
        tabs = []
        nh = 0
        for zn in zones:
            tt, tla, tlo = zn.tg["t"], zn.tg["lat"], zn.tg["lon"]
            j0 = int(np.searchsorted(tt, Ta - delay, side="left")) - 1
            j1 = int(np.searchsorted(tt, Tb - delay, side="left")) - 1
            assert j0 >= 0, zn.name
            hs = tt[j0:j1 + 1]
            a = np.maximum(hs + delay, Ta)
            b = np.minimum(np.r_[tt[j0 + 1:j1 + 1] + delay, Tb], Tb)
            ok = b > a
            for k in np.nonzero(ok)[0]:
                u = rng.uniform(0, side, 2)
                la, lo = zn.lattice(u[0], u[1], side)
                x, y = zn.proj(lo, la)
                P["h"].append(np.full(la.size, nh + k, np.int32)); P["x"].append(x); P["y"].append(y)
                P["b"].append(zn.bins_of(la, lo).astype(np.int32))
            ev = np.nonzero((tt >= Ta) & (tt < Tb))[0]
            hi = np.searchsorted(tt, tt[ev] - delay, side="left") - 1
            assert (hi >= j0).all() and (hi <= j1).all()
            ex_, ey_ = zn.proj(tlo[ev], tla[ev])
            Q["h"].append((nh + hi - j0).astype(np.int32)); Q["x"].append(ex_); Q["y"].append(ey_)
            Q["b"].append(zn.bins_of(tla[ev], tlo[ev]).astype(np.int32)); Q["dt"].append((tt[ev] - tt[hi]) * DAY_S)
            hts = EPOCH_1990_S + hs * DAY_S
            tabs.append(zn.eq_tables(hts, N, win))
            H["z"].append(np.full(hs.size, zn.zi, np.int32)); H["hts"].append(hts)
            H["dta"].append((a - hs) * DAY_S); H["dtb"].append((np.maximum(b, a) - hs) * DAY_S)
            nh += hs.size
        self.h_zone, self.h_hts, self.h_dta, self.h_dtb = (np.concatenate(H[k]) for k in ("z", "hts", "dta", "dtb"))
        self.tables = np.concatenate(tabs)
        self.pt_h, self.pt_x, self.pt_y, self.pt_bin = (np.concatenate(P[k]) for k in ("h", "x", "y", "b"))
        self.ev_h, self.ev_x, self.ev_y, self.ev_bin, self.ev_dt = (np.concatenate(Q[k]) for k in ("h", "x", "y", "b", "dt"))
        self.zones = zones
        self.n_events = int(self.ev_h.size)

    def sample(self, p, rng):
        return np.nonzero(rng.random_sample(self.pt_h.size) < p)[0]

    def arrays(self, idx, p):
        h = np.r_[self.ev_h, self.pt_h[idx]].astype(np.int64)
        x, y = np.r_[self.ev_x, self.pt_x[idx]], np.r_[self.ev_y, self.pt_y[idx]]
        ne = self.ev_h.size
        cnt = None
        for zn in self.zones:
            k = np.nonzero(self.h_zone[h] == zn.zi)[0]
            if k.size:
                c = zn.counts(self.h_hts[h[k]], x[k], y[k]).reshape(k.size, -1)
                if cnt is None:
                    cnt = np.zeros((h.size, c.shape[1]))
                cnt[k] = c
        dta = np.r_[self.ev_dt, self.h_dta[self.pt_h[idx]]][:, None]
        dtb = np.r_[self.ev_dt, self.h_dtb[self.pt_h[idx]]][:, None]
        mk = np.r_[np.ones(ne), np.zeros(idx.size)][:, None]
        w = np.r_[np.zeros(ne), np.full(idx.size, 1.0 / p)][:, None]
        return dict(ti=h, pt=np.c_[x, y], cnt=cnt, lb=np.r_[self.ev_bin, self.pt_bin[idx]].astype(np.float64),
                    dta=dta, dtb=dtb, mk=mk, w=w)


def make_delay_fns(model, order, area):
    tf = tf_setup()
    ns = fern_namespace()
    f64 = tf.float64
    spec = [tf.TensorSpec([None, None, 5], f64), tf.TensorSpec([None, None], f64), tf.TensorSpec([None, 1], f64),
            tf.TensorSpec([None, 1], f64), tf.TensorSpec([None, 1], f64), tf.TensorSpec([None, 1], f64),
            tf.TensorSpec([None, 1], f64)]

    def tensors(eq, se, lb, dt, mk):
        d = {"current_location": lb, "delta_time": dt, "earthquakes": eq, "earthquakes_mask": mk, "seismicity": se}
        return [d[n] for n in order]

    opt = tf.keras.optimizers.Adam(learning_rate=1e-3)

    def loss_of(eq, se, lb, dta, dtb, mk, wt, training):
        with tf.GradientTape() as t2:
            t2.watch(dtb)
            cum_b, _ = model(tensors(eq, se, lb, dtb, mk), training=training)
        hazard = ns["hazard_from_cumulative_hazard"](cum_b, t2, dtb, area)
        cum_a, _ = model(tensors(eq, se, lb, dta, mk), training=training)
        return tf.reduce_sum(wt * (cum_b - cum_a) - tf.math.log(1e-20 + hazard) * mk)

    @tf.function(input_signature=spec)
    def train_step(eq, se, lb, dta, dtb, mk, wt):
        with tf.GradientTape() as tape:
            data_loss = loss_of(eq, se, lb, dta, dtb, mk, wt, True)
            loss = data_loss + tf.add_n(model.losses)
        grads = tape.gradient(loss, model.trainable_weights)
        opt.apply_gradients(zip(grads, model.trainable_weights))
        return data_loss

    @tf.function(input_signature=spec)
    def eval_step(eq, se, lb, dta, dtb, mk, wt):
        return loss_of(eq, se, lb, dta, dtb, mk, wt, False)

    return opt, train_step, eval_step


def delay_batch(arr, sel, tables, zone_col):
    tab = tables[arr["ti"][sel]]
    pt = arr["pt"][sel]
    prow = np.zeros((pt.shape[0], 1, 5))
    prow[:, 0, :2] = pt
    eq = np.concatenate([prow, tab], 1)
    se = np.c_[arr["cnt"][sel], zone_col[sel]]
    return eq, se, arr["lb"][sel][:, None], arr["dta"][sel], arr["dtb"][sel], arr["mk"][sel], arr["w"][sel]


def train_run_delay(variant, Ta, Tb, Va, Vb, cfg, out_dir, delay=1 / 24, log=print, max_epochs=None):
    """As train_run, with DelayExamples and the delayed-information loss (Lambda(b) - Lambda(a) per lattice cell,
    log hazard at each target's own history). Scalers: the notebook's, fitted on this period's compensator sample."""
    tf = tf_setup()
    plus = variant == "fern_plus"
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.RandomState(cfg["seed"])
    tf.random.set_seed(cfg["seed"])
    t0 = time.time()
    zones, n_bins = load_zones(plus, cfg)
    ex = DelayExamples(zones, Ta, Tb, cfg, delay, seed=cfg["seed"])
    log(f"[{variant}-d] train [{Ta:g},{Tb:g}) delay {delay:.4g} d: {ex.h_zone.size} histories, {ex.n_events} targets, "
        f"{ex.pt_h.size} lattice points, {time.time() - t0:.0f} s")
    vx = None
    if Va is not None:
        vx = DelayExamples(zones, Va, Vb, cfg, delay, seed=cfg["seed"] + 1)
        varr = vx.arrays(vx.sample(cfg["p_val"], np.random.RandomState(12345)), cfg["p_val"])
        vzone = vx.h_zone[varr["ti"]].astype(np.float64)
        log(f"[{variant}-d] valid [{Va:g},{Vb:g}): {vx.n_events} targets, {varr['ti'].size} examples")
    consts = np.stack([zn.setup_consts() for zn in zones])
    p = cfg["p_comp"]
    arr = ex.arrays(ex.sample(p, rng), p)
    # scalers as fit_scalers, on the compensator part of the sample; delta_time over every lattice point's dtb
    comp = np.nonzero(arr["mk"][:, 0] == 0)[0]
    s1, s2, n = np.zeros(10), np.zeros(10), 0
    for a in range(0, comp.size, 20000):
        q = comp[a:a + 20000]
        f = eq_feature_np(arr["pt"][q], ex.tables[arr["ti"][q]]).reshape(-1, 10)
        s1 += f.sum(0); s2 += (f ** 2).sum(0); n += f.shape[0]
    sc = {}
    sc["eq_mean"] = s1 / n
    sd = np.sqrt(np.maximum(s2 / n - sc["eq_mean"] ** 2, 0)); sd[sd == 0] = 1.0; sc["eq_std"] = sd
    zz = ex.h_zone[arr["ti"][comp]]
    s1, s2, n = np.zeros(7), np.zeros(7), 0
    for z in np.unique(zz):
        f = seis_feature_np(arr["cnt"][comp][zz == z], consts[z]).reshape(-1, 7)
        s1 += f.sum(0); s2 += (f ** 2).sum(0); n += f.shape[0]
    sc["seis_mean"] = s1 / n
    sd = np.sqrt(np.maximum(s2 / n - sc["seis_mean"] ** 2, 0)); sd[sd == 0] = 1.0; sc["seis_std"] = sd
    ldt = np.log(ex.h_dtb[ex.pt_h])
    sc["dt_mean"], sc["dt_std"] = float(ldt.mean()), float(ldt.std())
    np.savez(f"{out_dir}/scalers.npz", **{k: np.asarray(v) for k, v in sc.items()})
    model, order = build_model(cfg, n_bins, consts.shape[1], consts, sc)
    opt, train_step, eval_step = make_delay_fns(model, order, cfg["side_deg"] ** 2)
    json.dump(dict(cfg=cfg, variant=variant, objective="delayed", delay=delay, Ta=Ta, Tb=Tb, Va=Va, Vb=Vb, n_bins=n_bins,
                   n_setups=int(consts.shape[1]), order=order, n_params=int(model.count_params())),
              open(f"{out_dir}/config.json", "w"), indent=1)
    hist, best, lr = [], np.inf, cfg["lr"]
    E = cfg["epochs"] if max_epochs is None else max_epochs
    for ep in range(E):
        te = time.time()
        if ep > 0:
            arr = ex.arrays(ex.sample(p, rng), p)
        zone_col = ex.h_zone[arr["ti"]].astype(np.float64)
        opt.learning_rate.assign(lr)
        lr *= cfg["lr_decay"]
        perm = rng.permutation(arr["ti"].size)
        tl = 0.0
        for a in range(0, perm.size, cfg["batch"]):
            tl += float(train_step(*delay_batch(arr, perm[a:a + cfg["batch"]], ex.tables, zone_col)))
        vl = np.nan
        if vx is not None:
            vl = 0.0
            for a in range(0, varr["ti"].size, 4096):
                vl += float(eval_step(*delay_batch(varr, np.arange(a, min(varr["ti"].size, a + 4096)), vx.tables, vzone)))
        hist.append(dict(epoch=ep + 1, train_loss_sampled=tl, valid_loss=vl, n_train=int(arr["ti"].size), seconds=time.time() - te))
        if vx is None or vl < best:
            best = vl
            save_weights(model, f"{out_dir}/weights_best.npz")
        save_weights(model, f"{out_dir}/weights_last.npz")
        json.dump(hist, open(f"{out_dir}/history.json", "w"), indent=1)
        log(f"[{variant}-d] epoch {ep + 1}: train(sampled) {tl:.1f}  valid {vl:.1f}  per valid target "
            f"{vl / vx.n_events if vx is not None else np.nan:.4f}  {hist[-1]['seconds']:.0f} s")
    return model, hist
