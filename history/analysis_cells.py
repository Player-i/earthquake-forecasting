"""Chronological archive of the analysis cells behind this project (the most recent 398).

Each block is one cell, in the order it ran, with the one-line description it ran under.
Many are exploratory or superseded; the maintained code lives in the package folders.
Cells ran in long-lived Python sessions, so a block may rely on names defined in earlier blocks.
"""

# %% [1] 2026-12-10 22:29 UTC | Fetch remaining test helpers and data named by the suite, then rerun the fast tests
gs_txt = open(os.path.join(SRC, "tests/generate_snapshots.py")).read()
print([l for l in gs_txt.splitlines() if "GOLDEN" in l and "=" in l][:6])
for it in range(6):
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-m", "not slow", "-p", "no:cacheprovider", "tests"],
                       cwd=SRC, capture_output=True, text=True, timeout=1800)
    out = r.stdout + r.stderr
    mods = set(re.findall(r"No module named 'tests\.(\w+)'", out))
    files = set(re.findall(r"No such file or directory: '([^']+)'", out))
    if not mods and not files:
        break
    for m in mods:
        d = raw(f"tests/{m}.py", "main"); print("module", m, len(d)); open(os.path.join(SRC, "tests", f"{m}.py"), "wb").write(d)
    for f in files:
        rel = os.path.relpath(f, SRC) if f.startswith(SRC) else f
        d = raw(rel, "main"); print("file", rel, len(d), d[:30] if d.startswith(b"HTTP") else "")
        if not d.startswith(b"HTTP "):
            os.makedirs(os.path.dirname(os.path.join(SRC, rel)), exist_ok=True); open(os.path.join(SRC, rel), "wb").write(d)
print(out[-3000:])

# %% [2] 2026-12-10 22:31 UTC | Build fixed subduction zones: 300 km buffers around Bird (2003) subduction boundaries, split by plate pair and gaps, one polygon per zone
import os, json, numpy as np, pandas as pd, glob, time
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import shapely
from shapely.geometry import box, Polygon
from shapely.ops import unary_union
G = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "global"); Z = f"{G}/zones"; os.makedirs(Z, exist_ok=True)
R_E, BUF = 6371.0, 300.0
def hav(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * R_E * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
def xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
chord = lambda km: 2 * np.sin(km / (2 * R_E))

# 1) subduction boundary points (10 km spacing) with their plate pair
pts, grp = [], []
for f in json.load(open(f"{G}/PB2002_steps.json"))["features"]:
    if f["properties"]["STEPCLASS"] != "SUB":
        continue
    c = np.array(f["geometry"]["coordinates"], float)
    for (x0, y0), (x1, y1) in zip(c[:-1], c[1:]):
        if x1 - x0 > 180: x1 -= 360
        if x0 - x1 > 180: x1 += 360
        n = int(np.ceil(hav(y0, x0, y1, x1) / 10)) + 1; s = np.linspace(0, 1, n)
        pts.append(np.c_[y0 + s * (y1 - y0), (x0 + s * (x1 - x0) + 180) % 360 - 180]); grp += [f["properties"]["PLATEBOUND"]] * n
pts, grp = np.vstack(pts), np.array(grp)
# 2) zones: per plate pair, connected stretches (points closer than 300 km are linked)
label = np.empty(len(pts), object)
for g in np.unique(grp):
    ix = np.where(grp == g)[0]; tr = cKDTree(xyz(*pts[ix].T))
    pr = np.array(list(tr.query_pairs(chord(BUF))))
    A = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(ix), len(ix))) if len(pr) else coo_matrix((len(ix), len(ix)))
    _, comp = connected_components(A, directed=False)
    for k in np.unique(comp):
        label[ix[comp == k]] = f"{g}#{k}"
print("plate pairs:", len(np.unique(grp)), "| zones:", len(np.unique(label)))
# 3) 0.2-degree raster of the 300 km buffer, each cell given to the zone of its nearest boundary point (no overlaps)
step = 0.2
la_c = np.arange(-80 + step / 2, 80, step); lo_c = np.arange(-180 + step / 2, 180, step)
LA, LO = np.meshgrid(la_c, lo_c, indexing="ij"); LA, LO = LA.ravel(), LO.ravel()
d, nn = cKDTree(xyz(*pts.T)).query(xyz(LA, LO), distance_upper_bound=chord(BUF))
inside = np.isfinite(d)
cells = pd.DataFrame(dict(lat=LA[inside], lon=LO[inside], zone=label[nn[inside]]))
print("raster cells in the domain:", len(cells))
# 4) one polygon per zone, in longitudes shifted so the zone is centred on 0 (no dateline crossing)
zones = {}
for zname, cz in cells.groupby("zone"):
    L0 = np.degrees(np.arctan2(np.sin(np.radians(cz.lon)).mean(), np.cos(np.radians(cz.lon)).mean()))
    lon_s = (cz.lon.to_numpy() - L0 + 180) % 360 - 180
    geom = unary_union([box(a - step / 2, b - step / 2, a + step / 2, b + step / 2) for a, b in zip(cz.lat.to_numpy(), lon_s)])
    parts = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
    for i, pg in enumerate(sorted(parts, key=lambda p: -p.area)):
        pg = Polygon(pg.exterior).simplify(0.05, preserve_topology=True)
        name = zname if i == 0 else f"{zname}.{i}"
        zones[name] = dict(L0=float(L0), coords=[[float(a), float(b)] for a, b in pg.exterior.coords], n_cells=int(len(cz)) if i == 0 else 0,
                           plate_pair=zname.split("#")[0])
print("zone polygons:", len(zones), "| multipart extras:", sum(1 for k in zones if "." in k.split("#")[1]))
json.dump(zones, open(f"{Z}/zones.json", "w"))
np.savez_compressed(f"{Z}/domain_raster.npz", lat=cells.lat.to_numpy(), lon=cells.lon.to_numpy(), zone=cells.zone.to_numpy().astype(str), step=step)
np.savez_compressed(f"{Z}/boundary_points.npz", pts=pts, label=label.astype(str))

# %% [3] 2026-12-10 22:32 UTC | Rebuild zone polygons with grid-snapped cells (integer grid indices), keep real disconnected parts only
import os, json, numpy as np, pandas as pd
from shapely.geometry import box, Polygon
from shapely.ops import unary_union
G = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "global"); Z = f"{G}/zones"
r = np.load(f"{Z}/domain_raster.npz", allow_pickle=False)
step = float(r["step"]); lat, lon, zone = r["lat"], r["lon"], r["zone"]
ilat = np.rint((lat + 80) / step - 0.5).astype(int); ilon = np.rint((lon + 180) / step - 0.5).astype(int)
nlon = int(round(360 / step))
zones, dropped = {}, 0
for zname in np.unique(zone):
    k = zone == zname
    a, b = ilat[k], ilon[k]
    L0i = int(np.rint(np.degrees(np.arctan2(np.sin(np.radians(lon[k])).mean(), np.cos(np.radians(lon[k])).mean())) / step))  # centre, in grid steps
    bs = (b - (L0i + nlon // 2)) % nlon - nlon // 2 + 0          # shifted integer longitude index, zone centred near 0
    geom = unary_union([box(i * step - 80, j * step - (nlon // 2) * step * 0 , (i + 1) * step - 80, (j + 1) * step) for i, j in zip(a, bs)])
    parts = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
    parts = sorted(parts, key=lambda p: -p.area)
    for pi, pg in enumerate(parts):
        ncell = int(round(pg.area / step ** 2))
        if ncell < 25:
            dropped += ncell; continue
        pg = Polygon(pg.exterior).simplify(0.05, preserve_topology=True)
        name = zname if pi == 0 else f"{zname}.{pi}"
        zones[name] = dict(L0=float(L0i * step), coords=[[round(float(y), 6), round(float(x), 6)] for y, x in pg.exterior.coords],
                           n_cells=ncell, plate_pair=zname.split("#")[0])
print(f"zones: {len(zones)}; cells dropped as slivers: {dropped} of {len(lat)}")
print("largest:", sorted(((v['n_cells'], k) for k, v in zones.items()), reverse=True)[:8])
json.dump(zones, open(f"{Z}/zones.json", "w"))

# %% [4] 2026-12-10 22:33 UTC | Fix the longitude shift (zone centre at 0, not at the wrap edge) and rebuild zone polygons
zones, dropped = {}, 0
for zname in np.unique(zone):
    k = zone == zname
    a, b = ilat[k], ilon[k]
    L0i = int(np.rint(np.degrees(np.arctan2(np.sin(np.radians(lon[k])).mean(), np.cos(np.radians(lon[k])).mean())) / step))
    centre = L0i + nlon // 2
    rel = ((b - centre) + nlon // 2) % nlon - nlon // 2      # zone centre maps to 0
    geom = unary_union([box(i * step - 80, j * step, (i + 1) * step - 80, (j + 1) * step) for i, j in zip(a, rel)])
    parts = sorted(list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom], key=lambda p: -p.area)
    for pi, pg in enumerate(parts):
        ncell = int(round(pg.area / step ** 2))
        if ncell < 25:
            dropped += ncell; continue
        pg = Polygon(pg.exterior).simplify(0.05, preserve_topology=True)
        name = zname if pi == 0 else f"{zname}.{pi}"
        zones[name] = dict(L0=float(L0i * step), coords=[[round(float(y), 6), round(float(x), 6)] for y, x in pg.exterior.coords],
                           n_cells=ncell, plate_pair=zname.split("#")[0])
print(f"zones: {len(zones)}; cells dropped as slivers: {dropped} of {len(lat)}")
print("largest:", sorted(((v['n_cells'], k) for k, v in zones.items()), reverse=True)[:10])
print("multipart extras kept:", [k for k in zones if "." in k.split("#")[1]])
json.dump(zones, open(f"{Z}/zones.json", "w"))

# %% [5] 2026-12-10 22:33 UTC | Per-zone catalogues (M4.5+, depth <= 70 km, 1990-2026, shifted longitudes), completeness per zone, event and target counts
import glob
safe = lambda z: z.replace("/", "-").replace("\\", "_").replace("#", "_")
cat = pd.concat([pd.read_csv(f, usecols=["time", "latitude", "longitude", "depth", "mag", "id", "type"])
                 for f in sorted(glob.glob(f"{G}/comcat_m45/*.csv")) if os.path.getsize(f) > 100], ignore_index=True)
cat = cat[(cat.type == "earthquake")].drop_duplicates("id").dropna(subset=["mag", "latitude", "longitude", "depth"])
cat = cat[(cat.depth <= 70) & (cat.mag >= 4.5)].copy()
cat["time"] = pd.to_datetime(cat.time, format="ISO8601", utc=True).dt.tz_localize(None)
cat = cat.sort_values("time").reset_index(drop=True)
lut = {(i, j): z for i, j, z in zip(ilat, ilon, zone)}
ci = np.floor((cat.latitude.to_numpy() + 80) / step).astype(int); cj = np.floor((cat.longitude.to_numpy() + 180) / step).astype(int) % nlon
cat["zone"] = [lut.get((i, j)) for i, j in zip(ci, cj)]
cat = cat[cat.zone.notna()].copy()
print(f"events M4.5+ depth<=70 km in the domain, 1990-2026: {len(cat):,}")
# multipart extra zone: assign by polygon
rows = []
for zname, zinfo in zones.items():
    base = zname.split(".")[0] if zname.count(".") and "#" in zname else zname
    s = cat[cat.zone == base].copy()
    s["longitude"] = (s.longitude - zinfo["L0"] + 180) % 360 - 180          # shifted to the zone's frame
    poly = Polygon(zinfo["coords"])
    import shapely
    inside = shapely.contains_xy(poly, s.latitude.to_numpy(), s.longitude.to_numpy())
    s = s[inside]
    tr = s[(s.time >= "2000-01-01") & (s.time < "2015-01-01")]
    m = np.round(tr.mag.to_numpy(), 1); v, cnt = np.unique(m, return_counts=True)
    mc = max(4.5, round(float(v[np.argmax(cnt)]) + 0.2, 1)) if len(v) else np.nan
    out = s.rename(columns={"mag": "magnitude"})[["id", "latitude", "longitude", "time", "magnitude", "depth"]]
    out.to_csv(f"{Z}/cat_{safe(zname)}.csv", index=False)
    n_mc = lambda a, b: int(((s.time >= a) & (s.time < b) & (s.mag >= mc - 1e-9)).sum())
    rows.append(dict(zone=zname, mc=mc, n_9014=n_mc("1990-01-01", "2015-01-01"), n_train=n_mc("2000-01-01", "2015-01-01"),
                     n_val=n_mc("2015-01-01", "2020-01-01"), n_test=n_mc("2020-01-01", "2026-12-11"),
                     m7=int(((s.time >= "2010-01-01") & (s.mag >= 7)).sum()), m6=int(((s.time >= "2010-01-01") & (s.mag >= 6)).sum()),
                     area_cells=zinfo["n_cells"]))
zt = pd.DataFrame(rows).sort_values("n_train", ascending=False).reset_index(drop=True)
zt.to_csv(f"{Z}/zone_table.csv", index=False)
print(zt.head(12).to_string()); print("...")
print(f"mc: median {zt.mc.median():.1f}, range {zt.mc.min():.1f}-{zt.mc.max():.1f}")
print(f"zones with >= 200 training events: {(zt.n_train >= 200).sum()}, 50-199: {((zt.n_train >= 50) & (zt.n_train < 200)).sum()}, < 50: {(zt.n_train < 50).sum()}")
print(f"targets in the domain 2010-2026: M7+ {zt.m7.sum()}, M6+ {zt.m6.sum()}")

# %% [6] 2026-12-10 22:34 UTC | Time one ETH ETAS inversion (standard variant) on the Nazca-South America zone, 2000-2014 with history from 1990
import logging, time, warnings
from etas.inversion import ETASParameterCalculation
logging.getLogger("etas").setLevel(logging.WARNING); logging.getLogger().setLevel(logging.WARNING)
FITS = f"{Z}/fits"; os.makedirs(FITS, exist_ok=True)
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5,
          "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
def load_zone_cat(zname):
    c = pd.read_csv(f"{Z}/cat_{safe(zname)}.csv"); c["time"] = pd.to_datetime(c.time)
    return c[["id", "latitude", "longitude", "time", "magnitude"]].reset_index(drop=True)
def make_cfg(zname, variant, t_end="2015-01-01 00:00:00", max_iter=500):
    zi = zones[zname]; mc = float(zt.set_index("zone").loc[zname, "mc"])
    cfg = dict(catalog=load_zone_cat(zname), shape_coords=zi["coords"], auxiliary_start="1990-01-01 00:00:00",
               timewindow_start="2000-01-01 00:00:00", timewindow_end=t_end, delta_m=0.1, coppersmith_multiplier=100,
               theta_0=dict(THETA0), max_iterations=max_iter, id=f"{safe(zname)}_{variant}", name=f"{zname} {variant}")
    if variant in ("standard", "freebg"):
        cfg["mc"] = mc
    else:                                  # "positive", "positive_freebg"
        cfg["mc"] = "positive"; cfg["m_ref"] = mc; cfg["beta"] = "positive"
    if "freebg" in variant:
        cfg["free_background"] = True; cfg["bw_sq"] = 30.0 ** 2     # 30 km Gaussian bandwidth (my pick)
    return cfg
t0 = time.time()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    calc = ETASParameterCalculation(make_cfg("NZ\\SA#0", "standard"))
    calc.prepare(); par = calc.invert()
print(f"fit time {time.time() - t0:.0f} s; iterations {calc.i if hasattr(calc, 'i') else '?'}")
print({k: round(float(v), 3) for k, v in par.items()} if isinstance(par, dict) else par)
print("beta", getattr(calc, "beta", None), "n_hat", getattr(calc, "n_hat", None), "area km2", round(calc.area))

# %% [7] 2026-12-10 22:35 UTC | Inspect the test fit's parameters and branching ratio
from etas.inversion import branching_ratio, parameter_dict2array
print({k: (None if v is None else round(float(v), 3)) for k, v in par.items()})
print("beta", round(float(calc.beta), 3), "(b =", round(float(calc.beta) / np.log(10), 3), ") n_hat", round(float(calc.n_hat), 1),
      "area km2", round(calc.area), "| targets", len(calc.target_events), "sources", len(calc.source_events))
th = parameter_dict2array(par)
print("branching ratio:", round(float(branching_ratio(th, calc.beta)), 3))
print([a for a in dir(calc) if not a.startswith("_")][:80])

# %% [8] 2026-12-10 22:35 UTC | Background worker 1 of 2: fit 4 ETAS variants for half the zones on 2000-2014 (saved per fit, resumable)
import os, json, time, logging, warnings, numpy as np, pandas as pd
from etas.inversion import ETASParameterCalculation
logging.getLogger().setLevel(logging.ERROR); logging.getLogger("etas").setLevel(logging.ERROR)
WORKER = 0
G = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "global"); Z = f"{G}/zones"; FITS = f"{Z}/fits"; os.makedirs(FITS, exist_ok=True)
zones = json.load(open(f"{Z}/zones.json")); zt = pd.read_csv(f"{Z}/zone_table.csv")
safe = lambda z: z.replace("/", "-").replace("\\", "_").replace("#", "_")
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5,
          "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
def load_zone_cat(zname):
    c = pd.read_csv(f"{Z}/cat_{safe(zname)}.csv"); c["time"] = pd.to_datetime(c.time)
    return c[["id", "latitude", "longitude", "time", "magnitude"]].reset_index(drop=True)
def make_cfg(zname, variant, t_end="2015-01-01 00:00:00", tag="", max_iter=500):
    zi = zones[zname]; mc = float(zt.set_index("zone").loc[zname, "mc"])
    cfg = dict(catalog=load_zone_cat(zname), shape_coords=zi["coords"], auxiliary_start="1990-01-01 00:00:00",
               timewindow_start="2000-01-01 00:00:00", timewindow_end=t_end, delta_m=0.1, coppersmith_multiplier=100,
               theta_0=dict(THETA0), max_iterations=max_iter, id=f"{safe(zname)}_{variant}{tag}", name=f"{zname} {variant}{tag}")
    if variant in ("standard", "freebg"):
        cfg["mc"] = mc
    else:
        cfg["mc"] = "positive"; cfg["m_ref"] = mc; cfg["beta"] = "positive"
    if "freebg" in variant:
        cfg["free_background"] = True; cfg["bw_sq"] = 30.0 ** 2
    return cfg
VARIANTS = ["standard", "positive", "freebg", "positive_freebg"]
order = zt.sort_values("n_train", ascending=False).zone.tolist()
todo = [(z, v) for i, z in enumerate(order) if i % 2 == WORKER for v in VARIANTS]
t_all = time.time()
for z, v in todo:
    fid = f"{safe(z)}_{v}"
    if os.path.exists(f"{FITS}/parameters_{fid}.json") or os.path.exists(f"{FITS}/failed_{fid}.txt"):
        continue
    t0 = time.time()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            calc = ETASParameterCalculation(make_cfg(z, v)); calc.prepare(); calc.invert()
            calc.store_results(FITS + "/", store_pij=False)
        print(f"{z:12s} {v:16s} ok  {time.time() - t0:6.0f} s  it {calc.i}", flush=True)
    except Exception as e:
        open(f"{FITS}/failed_{fid}.txt", "w").write(repr(e))
        print(f"{z:12s} {v:16s} FAILED {type(e).__name__}: {str(e)[:120]}", flush=True)
print(f"worker {WORKER} done in {time.time() - t_all:.0f} s")

# %% [9] 2026-12-10 22:36 UTC | Background worker 2 of 2: fit 4 ETAS variants for the other half of the zones on 2000-2014 (saved per fit, resumable)
import os, json, time, logging, warnings, numpy as np, pandas as pd
from etas.inversion import ETASParameterCalculation
logging.getLogger().setLevel(logging.ERROR); logging.getLogger("etas").setLevel(logging.ERROR)
WORKER = 1
G = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "global"); Z = f"{G}/zones"; FITS = f"{Z}/fits"; os.makedirs(FITS, exist_ok=True)
zones = json.load(open(f"{Z}/zones.json")); zt = pd.read_csv(f"{Z}/zone_table.csv")
safe = lambda z: z.replace("/", "-").replace("\\", "_").replace("#", "_")
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5,
          "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
def load_zone_cat(zname):
    c = pd.read_csv(f"{Z}/cat_{safe(zname)}.csv"); c["time"] = pd.to_datetime(c.time)
    return c[["id", "latitude", "longitude", "time", "magnitude"]].reset_index(drop=True)
def make_cfg(zname, variant, t_end="2015-01-01 00:00:00", tag="", max_iter=500):
    zi = zones[zname]; mc = float(zt.set_index("zone").loc[zname, "mc"])
    cfg = dict(catalog=load_zone_cat(zname), shape_coords=zi["coords"], auxiliary_start="1990-01-01 00:00:00",
               timewindow_start="2000-01-01 00:00:00", timewindow_end=t_end, delta_m=0.1, coppersmith_multiplier=100,
               theta_0=dict(THETA0), max_iterations=max_iter, id=f"{safe(zname)}_{variant}{tag}", name=f"{zname} {variant}{tag}")
    if variant in ("standard", "freebg"):
        cfg["mc"] = mc
    else:
        cfg["mc"] = "positive"; cfg["m_ref"] = mc; cfg["beta"] = "positive"
    if "freebg" in variant:
        cfg["free_background"] = True; cfg["bw_sq"] = 30.0 ** 2
    return cfg
VARIANTS = ["standard", "positive", "freebg", "positive_freebg"]
order = zt.sort_values("n_train", ascending=False).zone.tolist()
todo = [(z, v) for i, z in enumerate(order) if i % 2 == WORKER for v in VARIANTS]
t_all = time.time()
for z, v in todo:
    fid = f"{safe(z)}_{v}"
    if os.path.exists(f"{FITS}/parameters_{fid}.json") or os.path.exists(f"{FITS}/failed_{fid}.txt"):
        continue
    t0 = time.time()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            calc = ETASParameterCalculation(make_cfg(z, v)); calc.prepare(); calc.invert()
            calc.store_results(FITS + "/", store_pij=False)
        print(f"{z:12s} {v:16s} ok  {time.time() - t0:6.0f} s  it {calc.i}", flush=True)
    except Exception as e:
        open(f"{FITS}/failed_{fid}.txt", "w").write(repr(e))
        print(f"{z:12s} {v:16s} FAILED {type(e).__name__}: {str(e)[:120]}", flush=True)
print(f"worker {WORKER} done in {time.time() - t_all:.0f} s")

# %% [10] 2026-12-10 22:36 UTC | Compile the space-time C engine; check it against the package's triggering kernel and time integral
import ctypes, subprocess
from etas.inversion import triggering_kernel, _time_integral, haversine
E_DIR = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas")
r = subprocess.run(["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-o", f"{E_DIR}/libst.so", f"{E_DIR}/st_etas.c", "-lm"],
                   capture_output=True, text=True); print("gcc", r.returncode, r.stderr[:300])
st = ctypes.CDLL(f"{E_DIR}/libst.so")
dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"); ci, cd = ctypes.c_int, ctypes.c_double
st.st_rate.argtypes = [ci, dp, dp, dp, ci, dp, dp, dp, dp] + [cd] * 9 + [dp]
st.st_window.argtypes = [ci, dp, cd, dp, dp, ci, dp, dp, dp, dp] + [cd] * 9 + [dp]
st.gauss_density.argtypes = [ci, dp, dp, ci, dp, dp, dp, cd, cd, dp]
REARTH = 6.3781e3
C_ = lambda x: np.ascontiguousarray(x, dtype=np.float64)
def P(par):
    return (10 ** par["log10_k0"], par["a"], 10 ** par["log10_c"], par["omega"], 10 ** par["log10_tau"],
            10 ** par["log10_d"], par["gamma"], par["rho"])
def rate(qt, qla, qlo, t, la, lo, mp, par):
    out = np.empty(len(qt)); st.st_rate(len(qt), C_(qt), C_(np.radians(qla)), C_(np.radians(qlo)), len(t), C_(t),
                                        C_(np.radians(la)), C_(np.radians(lo)), C_(mp), *P(par), REARTH, out); return out
def window(t0, h, qla, qlo, t, la, lo, mp, par):
    out = np.empty(len(t0)); st.st_window(len(t0), C_(t0), h, C_(np.radians(qla)), C_(np.radians(qlo)), len(t), C_(t),
                                          C_(np.radians(la)), C_(np.radians(lo)), C_(mp), *P(par), REARTH, out); return out
# 1) one source, many targets: C engine vs the package's triggering_kernel
rng = np.random.default_rng(0); n = 2000
src = dict(t=np.array([100.0]), la=np.array([-30.0]), lo=np.array([0.5]), m=np.array([6.3]))
qt = 100 + 10 ** rng.uniform(-3, 3.5, n); qla = -30 + rng.normal(0, 1, n); qlo = 0.5 + rng.normal(0, 1, n)
mc_min = 4.7 - 0.05
mine = rate(qt, qla, qlo, src["t"], src["la"], src["lo"], src["m"] - mc_min, par)
th = [par[k] if par[k] is not None else 0.0 for k in ("log10_mu", "log10_iota", "log10_k0", "a", "log10_c", "omega", "log10_tau", "log10_d", "gamma", "rho")]
r_km = haversine(np.radians(src["la"][0]), np.radians(qla), np.radians(src["lo"][0]), np.radians(qlo), REARTH)
pkg = triggering_kernel([qt - 100, r_km ** 2, src["m"][0], None], [th, mc_min])
print("kernel: max relative difference C vs package:", float(np.max(np.abs(mine - pkg) / pkg)))
# 2) window integral vs package time integral (same location as source: r = 0)
t0s = 100 + np.array([0.001, 0.1, 1, 10, 100, 1000]); h = 7.0
w = window(t0s, h, np.full(6, -30.0), np.full(6, 0.5), src["t"], src["la"], src["lo"], src["m"] - mc_min, par)
k0, a_, c_, om, tau, d_, gm, rh = P(par)
ref = k0 * np.exp(a_ * (src["m"][0] - mc_min)) * (d_ * np.exp(gm * (src["m"][0] - mc_min))) ** (-(1 + rh)) * \
      _time_integral(c_, om, tau, t0s - 100, t0s - 100 + h)
print("window integral: max relative difference vs package:", float(np.max(np.abs(w - ref) / ref)))

# %% [11] 2026-12-10 22:36 UTC | Write the test fit's outputs to a scratch folder to see the package's file formats
TMPF = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "fmt_check"); os.makedirs(TMPF, exist_ok=True)
calc.store_results(TMPF + "/", store_pij=False)
pj = json.load(open(glob.glob(f"{TMPF}/parameters_*.json")[0]))
print(sorted(pj.keys()))
print({k: pj[k] for k in ("m_ref", "delta_m", "beta", "area", "timewindow_start", "timewindow_end", "auxiliary_start", "mc", "n_hat") if k in pj})
tb = pd.read_csv(glob.glob(f"{TMPF}/trig_and_bg_probs_*.csv")[0]); print(tb.columns.tolist(), len(tb)); print(tb.head(3).to_string())
sr = pd.read_csv(glob.glob(f"{TMPF}/sources_*.csv")[0]); print(sr.columns.tolist(), len(sr))

# %% [12] 2026-12-10 22:37 UTC | Validation log-likelihood for a fitted variant on held-out years (space-time, with in-zone kernel fractions); test on the scratch fit
import shapely
from shapely.geometry import Polygon
D0 = pd.Timestamp("1990-01-01")
tday = lambda s: (pd.Timestamp(s) - D0) / pd.Timedelta(days=1)
ZMC = zt.set_index("zone").mc.to_dict()
_ev_cache = {}
def zone_events(zname):
    if zname not in _ev_cache:
        c = pd.read_csv(f"{Z}/cat_{safe(zname)}.csv", parse_dates=["time"])
        c["magnitude"] = np.round(c.magnitude, 1)
        c = c[c.magnitude >= ZMC[zname] - 1e-9].copy()
        c["t"] = (c.time - D0) / pd.Timedelta(days=1)
        _ev_cache[zname] = c.sort_values("t").reset_index(drop=True)
    return _ev_cache[zname]
def fin_kernel(la, lo, D2, rho, poly, K=64, seed=0):
    """fraction of each source's spatial kernel (r^2 + D2)^-(1+rho) inside the zone polygon"""
    rng = np.random.default_rng(seed); n = len(la)
    u = rng.random((n, K)); th = rng.random((n, K)) * 2 * np.pi
    r = np.sqrt(D2[:, None] * ((1 - u) ** (-1 / rho) - 1))
    pla = la[:, None] + r * np.cos(th) / 111.195
    plo = lo[:, None] + r * np.sin(th) / (111.195 * np.cos(np.radians(la[:, None])))
    return shapely.contains_xy(poly, pla.ravel(), plo.ravel()).reshape(n, K).mean(1)
def fin_gauss(la, lo, bw, poly, K=64, seed=1):
    rng = np.random.default_rng(seed); n = len(la)
    pla = la[:, None] + rng.normal(0, bw, (n, K)) / 111.195
    plo = lo[:, None] + rng.normal(0, bw, (n, K)) / (111.195 * np.cos(np.radians(la[:, None])))
    return shapely.contains_xy(poly, pla.ravel(), plo.ravel()).reshape(n, K).mean(1)
def load_fit(fid):
    pj = json.load(open(f"{FITS}/parameters_{fid}.json")) if os.path.exists(f"{FITS}/parameters_{fid}.json") else None
    return pj
def background_model(pj, fit_dir):
    """constant mu, or free background: weights and locations of the training background events"""
    if not pj.get("free_background"):
        return dict(kind="const", mu=10 ** pj["final_parameters"]["log10_mu"])
    tb = pd.read_csv(f"{fit_dir}/trig_and_bg_probs_{pj['id']}.csv")
    w = tb.P_background.to_numpy() * tb.zeta_plus_1.to_numpy() / pj["timewindow_length"]
    return dict(kind="free", la=tb.latitude.to_numpy(), lo=tb.longitude.to_numpy(), w=w, bw_sq=pj["bw_sq"])
def bg_density(bm, qla, qlo):
    if bm["kind"] == "const":
        return np.full(len(qla), bm["mu"])
    out = np.empty(len(qla))
    st.gauss_density(len(qla), C_(np.radians(qla)), C_(np.radians(qlo)), len(bm["la"]), C_(np.radians(bm["la"])),
                     C_(np.radians(bm["lo"])), C_(bm["w"]), bm["bw_sq"], REARTH, out)
    return out
def bg_integral(bm, poly, area, dt):
    if bm["kind"] == "const":
        return bm["mu"] * area * dt
    return np.sum(bm["w"] * fin_gauss(bm["la"], bm["lo"], np.sqrt(bm["bw_sq"]), poly)) * dt
def heldout_ll(zname, pj, fit_dir, T1d, T2d):
    par = pj["final_parameters"]; mc_min = pj["m_ref"] - pj["delta_m"] / 2
    ev = zone_events(zname); poly = Polygon(zones[zname]["coords"])
    mp = ev.magnitude.to_numpy() - mc_min
    test = ev[(ev.t >= T1d) & (ev.t < T2d)]
    bm = background_model(pj, fit_dir)
    trig = rate(test.t.to_numpy(), test.latitude.to_numpy(), test.longitude.to_numpy(),
                ev.t.to_numpy(), ev.latitude.to_numpy(), ev.longitude.to_numpy(), mp, par)
    lam = bg_density(bm, test.latitude.to_numpy(), test.longitude.to_numpy()) + trig
    k0, a_, c_, om, tau, d_, gm, rh = P(par)
    s = ev.t.to_numpy() < T2d
    D2 = d_ * np.exp(gm * mp[s])
    fin = fin_kernel(ev.latitude.to_numpy()[s], ev.longitude.to_numpy()[s], D2, rh, poly)
    tint = _time_integral(c_, om, tau, np.maximum(T1d - ev.t.to_numpy()[s], 0), T2d - ev.t.to_numpy()[s])
    I_tr = k0 * np.sum(np.exp(a_ * mp[s]) * np.pi * D2 ** (-rh) / rh * fin * tint)
    I_bg = bg_integral(bm, poly, pj["area"], T2d - T1d)
    return dict(ll=float(np.sum(np.log(lam)) - I_bg - I_tr), n=len(test), n_exp=float(I_bg + I_tr))
t0 = time.time()
res = heldout_ll("NZ\\SA#0", pj, TMPF, tday("2015-01-01"), tday("2020-01-01"))
print(res, f"{time.time() - t0:.1f} s")

# %% [13] 2026-12-10 22:38 UTC | Basic temporal ETAS per zone (shared triggering, own background), fitted on 2000-2019; smoothed-seismicity maps and b-values per zone
from scipy.optimize import minimize
lib = ctypes.CDLL(f"{E_DIR}/libetas.so")
lib.etas_sums.argtypes = [ci, ci, dp, dp, dp, cd, cd, dp, dp, dp, dp]
lib.etas_window.argtypes = [ci, dp, cd, ci, dp, dp, cd, cd, dp]
def F_all(x, c, p):
    q = p - 1.0; L1, L0 = np.log(x + c), np.log(c)
    if abs(q) < 1e-6:
        F = L1 - L0; Fp = -(L1 ** 2 - L0 ** 2) / 2
    else:
        F = (np.exp(-q * L0) - np.exp(-q * L1)) / q; Fp = (-L0 * np.exp(-q * L0) + L1 * np.exp(-q * L1)) / q - F / q
    return F, np.exp(-p * L1) - np.exp(-p * L0), Fp
class Region:
    def __init__(self, t, m, T0, T1):
        o = np.argsort(t, kind="stable"); t, m = np.asarray(t, float)[o], np.asarray(m, float)[o]
        k = t < T1; self.t, self.m = C_(t[k]), C_(m[k]); self.T0, self.T1, self.n = T0, T1, int(k.sum())
        self.i0 = int(np.searchsorted(self.t, T0)); self.A, self.B = T1 - self.t, np.maximum(T0 - self.t, 0.0)
    def nll(self, mu, K, alpha, c, p):
        w = np.exp(alpha * self.m); ne = self.n - self.i0; S = [np.empty(ne) for _ in range(4)]
        lib.etas_sums(self.n, self.i0, self.t, self.m, w, c, p, *S); lam = mu + K * S[0]
        FA, FcA, FpA = F_all(self.A, c, p); FB, FcB, FpB = F_all(self.B, c, p); dF = FA - FB
        I = K * np.sum(w * dF) + mu * (self.T1 - self.T0); LL = np.sum(np.log(lam)) - I
        g = np.array([np.sum(1 / lam) - (self.T1 - self.T0), np.sum(S[0] / lam) - np.sum(w * dF),
                      np.sum(K * S[1] / lam) - K * np.sum(self.m * w * dF), np.sum(-p * K * S[2] / lam) - K * np.sum(w * (FcA - FcB)),
                      np.sum(-K * S[3] / lam) - K * np.sum(w * (FpA - FpB))])
        return -LL, -g, ne
def fit_joint(regions, x0_shared=(np.log(0.02), 1.5, np.log(0.01), 1.1)):
    R = len(regions); x0 = np.r_[x0_shared, [np.log(max(rg.n - rg.i0, 1) / (rg.T1 - rg.T0) * 0.5) for rg in regions]]
    def f(th):
        K, a, c, p = np.exp(th[0]), th[1], np.exp(th[2]), th[3]; tot, g = 0.0, np.zeros_like(th)
        for r_, rg in enumerate(regions):
            mu = np.exp(th[4 + r_]); v, gr_, _ = rg.nll(mu, K, a, c, p)
            tot += v; g[0] += gr_[1] * K; g[1] += gr_[2]; g[2] += gr_[3] * c; g[3] += gr_[4]; g[4 + r_] = gr_[0] * mu
        return tot, g
    res = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=[(-12, 3), (0.05, 4.0), (np.log(1e-5), np.log(5.0)), (0.8, 2.5)] + [(-16, 4)] * R,
                   options=dict(maxiter=3000, maxfun=6000, ftol=1e-12, gtol=1e-6))
    th = res.x
    return dict(K=np.exp(th[0]), alpha=th[1], c=np.exp(th[2]), p=th[3], mu=np.exp(th[4:]), nll=res.fun, msg=str(res.message)[:50])
ZN = list(zones.keys())
T0d, T1d_, T2d_ = tday("2000-01-01"), tday("2015-01-01"), tday("2020-01-01")
basic = {}
for tag, tend in (("val", T1d_), ("full", T2d_)):
    regs = []
    for z in ZN:
        ev = zone_events(z); regs.append(Region(ev.t.to_numpy(), ev.magnitude.to_numpy() - (ZMC[z] - 0.05), T0d, tend))
    t0 = time.time(); basic[tag] = fit_joint(regs)
    b_ = basic[tag]
    print(f"basic temporal ETAS fit to {tag} ({time.time() - t0:.0f} s, {b_['msg']}): K {b_['K']:.4f} alpha {b_['alpha']:.3f} c {b_['c']:.4f} p {b_['p']:.3f}")
# common magnitude model per zone (Aki-Utsu b on 2000-2019 events above mc) and smoothed-seismicity map inputs
BETA, SMOOTH = {}, {}
for z in ZN:
    ev = zone_events(z); trn = ev[(ev.t >= T0d) & (ev.t < T2d_)]
    BETA[z] = 1.0 / (trn.magnitude.mean() - (ZMC[z] - 0.05)) if len(trn) > 20 else np.log(10)
    SMOOTH[z] = dict(la=trn.latitude.to_numpy(), lo=trn.longitude.to_numpy(), n=len(trn))
print("b-values: median", round(np.median(list(BETA.values())) / np.log(10), 3), "range", round(min(BETA.values()) / np.log(10), 2), "-", round(max(BETA.values()) / np.log(10), 2))
json.dump(dict(basic={k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()} for k, v in basic.items()},
               beta=BETA, zones=ZN), open(f"{Z}/basic_etas_and_beta.json", "w"))

# %% [14] 2026-12-10 23:06 UTC | Held-out 2015-2019 log-likelihood for every finished variant fit, and for basic ETAS on the same space-time footing
lib.etas_rate.argtypes = [ci, dp, ci, dp, dp, cd, cd, dp]
SEL_CSV = f"{Z}/heldout_ll.csv"
sel = pd.read_csv(SEL_CSV) if os.path.exists(SEL_CSV) else pd.DataFrame(columns=["zone", "variant", "ll", "n", "n_exp"])
def smooth_map(z, t_end_d, bw=30.0):
    ev = zone_events(z); trn = ev[(ev.t >= T0d) & (ev.t < t_end_d)]
    poly = Polygon(zones[z]["coords"])
    norm = np.sum(fin_gauss(trn.latitude.to_numpy(), trn.longitude.to_numpy(), bw, poly))
    return dict(kind="free", la=trn.latitude.to_numpy(), lo=trn.longitude.to_numpy(), w=np.full(len(trn), 1.0 / max(norm, 1e-9)), bw_sq=bw ** 2)
def heldout_ll_basic(z, T1d, T2d, b, t_train_end):
    ev = zone_events(z); zi = ZN.index(z)
    m_ = C_(ev.magnitude.to_numpy() - (ZMC[z] - 0.05)); t_ = C_(ev.t.to_numpy()); w = C_(np.exp(b["alpha"] * m_))
    test = ev[(ev.t >= T1d) & (ev.t < T2d)]
    out = np.empty(len(test)); lib.etas_rate(len(test), C_(test.t.to_numpy()), len(t_), t_, w, b["c"], b["p"], out)
    lam_t = b["mu"][zi] + b["K"] * out
    s = t_ < T2d
    FA = F_all(T2d - t_[s], b["c"], b["p"])[0]; FB = F_all(np.maximum(T1d - t_[s], 0.0), b["c"], b["p"])[0]
    I = b["mu"][zi] * (T2d - T1d) + b["K"] * np.sum(w[s] * (FA - FB))
    u = bg_density(smooth_map(z, t_train_end), test.latitude.to_numpy(), test.longitude.to_numpy())
    return dict(ll=float(np.sum(np.log(lam_t * u)) - I), n=len(test), n_exp=float(I))
done = set(zip(sel.zone, sel.variant)); rows = []
for z in ZN:
    if (z, "basic") not in done:
        rows.append(dict(zone=z, variant="basic", **heldout_ll_basic(z, T1d_, T2d_, basic["val"], T1d_)))
    for v in ("standard", "positive", "freebg", "positive_freebg"):
        fid = f"{safe(z)}_{v}"
        if (z, v) in done or not os.path.exists(f"{FITS}/parameters_{fid}.json"):
            continue
        pj_ = json.load(open(f"{FITS}/parameters_{fid}.json"))
        rows.append(dict(zone=z, variant=v, **heldout_ll(z, pj_, FITS, T1d_, T2d_)))
sel = pd.concat([sel, pd.DataFrame(rows)], ignore_index=True); sel.to_csv(SEL_CSV, index=False)
piv = sel.pivot_table(index="zone", columns="variant", values="ll")
full4 = piv.dropna(subset=[c for c in ("standard", "positive", "freebg", "positive_freebg") if c in piv]) if piv.shape[1] >= 5 else piv.iloc[:0]
print("zones with all four variants scored:", len(full4))
if len(full4):
    nev = sel[sel.variant == "basic"].set_index("zone").n.loc[full4.index].sum()
    for v in ("basic", "standard", "positive", "freebg", "positive_freebg"):
        print(f"  {v:16s} total held-out log-likelihood {full4[v].sum():10.1f}  per event vs basic {(full4[v].sum() - full4['basic'].sum()) / nev:+.3f}")
print(sel[sel.zone.isin(full4.index)].pivot_table(index="zone", columns="variant", values="ll").round(1).to_string())

# %% [15] 2026-12-10 23:12 UTC | Weekly forecasts and scoring for one zone (strong ETAS with mean-field cascade, basic ETAS, smoothed-seismicity reference); test on a finished zone
S0w = tday("2010-01-01"); W = int((tday("2026-12-10") - S0w) // 7); sw = S0w + 7 * np.arange(W)
def EG(beta_, x, Mp):
    dB = beta_ - x
    return beta_ / dB * (1 - np.exp(-dB * Mp)) / (1 - np.exp(-beta_ * Mp)) if abs(dB) > 1e-9 else beta_ * Mp / (1 - np.exp(-beta_ * Mp))
def tbar(fn, h=7.0):
    s = np.linspace(0, h, 1401)[1:]
    return np.trapezoid(np.r_[0, fn(s)], np.r_[0, s]) / h
def score_zone(z, pj, fit_dir, Mts=(6.0, 7.0)):
    par = pj["final_parameters"]; mc_min = pj["m_ref"] - pj["delta_m"] / 2
    ev = zone_events(z); poly = Polygon(zones[z]["coords"])
    tj, la, lo = ev.t.to_numpy(), ev.latitude.to_numpy(), ev.longitude.to_numpy(); mp = ev.magnitude.to_numpy() - mc_min
    k0, a_, c_, om, tau, d_, gm, rh = P(par)
    D2 = d_ * np.exp(gm * mp); fin = fin_kernel(la, lo, D2, rh, poly)
    prod = k0 * np.exp(a_ * mp) * np.pi * D2 ** (-rh) / rh * fin
    bm = background_model(pj, fit_dir); bgw = bg_integral(bm, poly, pj["area"], 7.0)
    idx = np.searchsorted(tj, sw); Ctr = np.zeros(W)
    for w in range(W):
        n = idx[w]
        if n:
            Ctr[w] = np.sum(prod[:n] * _time_integral(c_, om, tau, sw[w] - tj[:n], sw[w] - tj[:n] + 7))
    n_w = k0 * EG(pj["beta"], a_ - rh * gm, 9.5 - mc_min) * np.pi * d_ ** (-rh) / rh * np.mean(fin) * \
          tbar(lambda s: _time_integral(c_, om, tau, np.zeros_like(s), s))
    CF = 1 / (1 - n_w); C_strong = (bgw + Ctr) * CF
    zi = ZN.index(z); b = basic["full"]
    wb = C_(np.exp(b["alpha"] * (ev.magnitude.to_numpy() - (ZMC[z] - 0.05))))
    outb = np.empty(W); lib.etas_window(W, C_(sw), 7.0, len(tj), C_(tj), wb, b["c"], b["p"], outb)
    n_wb = b["K"] * EG(BETA[z], b["alpha"], 9.5 - (ZMC[z] - 0.05)) * tbar(lambda s: F_all(s, b["c"], b["p"])[0])
    CFb = 1 / (1 - n_wb); C_basic = (b["mu"][zi] * 7 + b["K"] * outb) * CFb
    C_ref = np.full(W, SMOOTH[z]["n"] / (T2d_ - T0d) * 7)
    smap = smooth_map(z, T2d_)
    rows, det = [], []
    for Mt in Mts:
        tg = ev[(ev.magnitude >= Mt) & (ev.t >= S0w) & (ev.t < S0w + 7 * W)]
        wk = ((tg.t.to_numpy() - S0w) // 7).astype(int)
        trig = window(sw[wk], 7.0, tg.latitude.to_numpy(), tg.longitude.to_numpy(), tj, la, lo, mp, par) if len(tg) else np.array([])
        bgd = bg_density(bm, tg.latitude.to_numpy(), tg.longitude.to_numpy()) * 7 if len(tg) else np.array([])
        L_s = (bgd + trig) * CF
        u = bg_density(smap, tg.latitude.to_numpy(), tg.longitude.to_numpy()) if len(tg) else np.array([])
        L_b, L_r = C_basic[wk] * u, C_ref[wk] * u
        Pt = np.exp(-BETA[z] * (Mt - ZMC[z]))
        for per, wsel in (("train", sw < T2d_), ("test", sw >= T2d_)):
            kk = wsel[wk]
            rows.append(dict(zone=z, Mt=Mt, period=per, n=int(kk.sum()),
                             ll_strong=float(np.sum(np.log(L_s[kk] / L_r[kk])) - Pt * np.sum(C_strong[wsel] - C_ref[wsel])),
                             ll_basic=float(np.sum(np.log(L_b[kk] / L_r[kk])) - Pt * np.sum(C_basic[wsel] - C_ref[wsel]))))
        for i in range(len(tg)):
            det.append(dict(zone=z, Mt=Mt, id=tg.id.iloc[i], time=tg.time.iloc[i], mag=tg.magnitude.iloc[i],
                            lat=tg.latitude.iloc[i], lon_shifted=tg.longitude.iloc[i], week=int(wk[i]),
                            gain_strong=float(L_s[i] / L_r[i]), gain_basic=float(L_b[i] / L_r[i])))
    return rows, det, dict(zone=z, CF=CF, CFb=CFb, n_w=n_w, n_wb=n_wb)
t0 = time.time()
pj_test = json.load(open(f"{FITS}/parameters_SU-AU_0_freebg.json"))
rows_t, det_t, cf_t = score_zone("SU/AU#0", pj_test, FITS)
print(f"{time.time() - t0:.1f} s; cascade factors {cf_t}")
print(pd.DataFrame(rows_t).round(2).to_string())

# %% [16] 2026-12-10 23:18 UTC | Check weekly expected counts (C engine + mean-field cascade) against the package's continuation simulator on sample weeks
from etas.simulation import simulate_catalog_continuation
def weekly_counts_engine(z, pj, weeks):
    par = pj["final_parameters"]; mc_min = pj["m_ref"] - pj["delta_m"] / 2
    ev = zone_events(z); poly = Polygon(zones[z]["coords"])
    tj, la, lo = ev.t.to_numpy(), ev.latitude.to_numpy(), ev.longitude.to_numpy(); mp = ev.magnitude.to_numpy() - mc_min
    k0, a_, c_, om, tau, d_, gm, rh = P(par)
    D2 = d_ * np.exp(gm * mp); fin = fin_kernel(la, lo, D2, rh, poly, K=256)
    prod = k0 * np.exp(a_ * mp) * np.pi * D2 ** (-rh) / rh * fin
    bgw = 10 ** par["log10_mu"] * pj["area"] * 7
    n_w = k0 * EG(pj["beta"], a_ - rh * gm, 9.5 - mc_min) * np.pi * d_ ** (-rh) / rh * np.mean(fin) * \
          tbar(lambda s: _time_integral(c_, om, tau, np.zeros_like(s), s))
    out = []
    for s0 in weeks:
        n = np.searchsorted(tj, s0)
        direct = bgw + np.sum(prod[:n] * _time_integral(c_, om, tau, s0 - tj[:n], s0 - tj[:n] + 7))
        out.append((direct, direct / (1 - n_w)))
    return np.array(out), n_w
def weekly_counts_sim(z, pj, s0, nsim, seed):
    par = dict(pj["final_parameters"]); mc_ref = pj["m_ref"]
    ev = zone_events(z); poly = Polygon(zones[z]["coords"])
    hist = ev[ev.t < s0][["latitude", "longitude", "time", "magnitude"]].copy(); hist["xi_plus_1"] = 1.0
    t_start = D0 + pd.Timedelta(days=float(s0)); t_end = t_start + pd.Timedelta(days=7)
    np.random.seed(seed); cnt = []
    for i in range(nsim):
        c = simulate_catalog_continuation(hist, auxiliary_start=pd.Timestamp("1990-01-01"), auxiliary_end=t_start, polygon=poly,
                                          simulation_end=t_end, parameters=par, mc=mc_ref - 0.05, beta_main=pj["beta"],
                                          delta_m=0.1, m_max=9.5, filter_polygon=True)
        new = c[(c.time >= t_start) & (c.time < t_end)]
        cnt.append(len(new))
    return np.array(cnt)
rng = np.random.default_rng(5); chk = []
t0 = time.time()
for z in ("SU/AU#0", "NH/AU#0"):
    pj_ = json.load(open(f"{FITS}/parameters_{safe(z)}_standard.json"))
    ev = zone_events(z); big = ev[(ev.magnitude >= 7.0) & (ev.t >= S0w)].t.to_numpy()
    weeks = list(sw[np.searchsorted(sw, big[:3], side="right")]) if len(big) else []      # weeks right after M7+ events
    weeks += list(rng.choice(sw, 5 - min(len(weeks), 2), replace=False)) if True else []
    eng, n_w = weekly_counts_engine(z, pj_, weeks)
    for k, s0 in enumerate(weeks):
        sims = weekly_counts_sim(z, pj_, s0, 100, seed=k)
        chk.append(dict(zone=z, week=str((D0 + pd.Timedelta(days=float(s0))).date()), engine_direct=eng[k, 0], engine_cascade=eng[k, 1],
                        sim_mean=sims.mean(), sim_se=sims.std(ddof=1) / np.sqrt(len(sims))))
        print(chk[-1], f"{time.time() - t0:.0f} s", flush=True)
chk = pd.DataFrame(chk); chk.to_csv(f"{Z}/sim_check.csv", index=False)
print(chk.round(2).to_string())

# %% [17] 2026-12-10 23:23 UTC | Time-resolved within-week cascade (renewal equation on 6-hour bins); re-check against the package simulations
NB = 28; DELTA = 7.0 / NB
def cascade_matrix(c_, om, tau, Eprod):
    """A[k, i]: expected in-zone offspring in bin k of one event placed uniformly in bin i (k >= i)"""
    A = np.zeros((NB, NB)); us = (np.arange(16) + 0.5) / 16 * DELTA          # source times within a bin
    for i in range(NB):
        for k in range(i, NB):
            lo_ = np.maximum(k * DELTA - (i * DELTA + us), 0.0); hi_ = (k + 1) * DELTA - (i * DELTA + us)
            A[k, i] = Eprod * np.mean(_time_integral(c_, om, tau, lo_, hi_))
    return A
class StrongZone:
    """weekly expected counts and densities for a fitted space-time ETAS zone, with an exact mean within-week cascade"""
    def __init__(self, z, pj, fit_dir):
        self.z, self.pj = z, pj; par = pj["final_parameters"]; self.par = par
        mc_min = pj["m_ref"] - pj["delta_m"] / 2
        ev = zone_events(z); self.poly = Polygon(zones[z]["coords"])
        self.tj, self.la, self.lo = ev.t.to_numpy(), ev.latitude.to_numpy(), ev.longitude.to_numpy()
        self.mp = ev.magnitude.to_numpy() - mc_min
        k0, a_, c_, om, tau, d_, gm, rh = P(par); self.tp = (c_, om, tau)
        D2 = d_ * np.exp(gm * self.mp); self.fin = fin_kernel(self.la, self.lo, D2, rh, self.poly, K=128)
        self.prod = k0 * np.exp(a_ * self.mp) * np.pi * D2 ** (-rh) / rh * self.fin
        self.bm = background_model(pj, fit_dir); self.bg_day = bg_integral(self.bm, self.poly, pj["area"], 1.0)
        Eprod = k0 * EG(pj["beta"], a_ - rh * gm, 9.5 - mc_min) * np.pi * d_ ** (-rh) / rh * np.mean(self.fin)
        self.A = cascade_matrix(c_, om, tau, Eprod); self.IA = np.linalg.inv(np.eye(NB) - self.A)
    def week(self, s0, recent=60.0):
        """direct counts per bin, cascade factor, total expected count"""
        c_, om, tau = self.tp; n = np.searchsorted(self.tj, s0); r0 = np.searchsorted(self.tj, s0 - recent)
        old = np.sum(self.prod[:r0] * _time_integral(c_, om, tau, s0 - self.tj[:r0], s0 - self.tj[:r0] + 7)) if r0 else 0.0
        Dd = np.full(NB, self.bg_day * DELTA + old / NB)
        if n > r0:
            dt = s0 - self.tj[r0:n]
            for b in range(NB):
                Dd[b] += np.sum(self.prod[r0:n] * _time_integral(c_, om, tau, dt + b * DELTA, dt + (b + 1) * DELTA))
        N = self.IA @ Dd
        return N.sum() / Dd.sum(), N.sum()
# re-check on the same weeks, standard-variant fits
rows = []
for z in ("SU/AU#0", "NH/AU#0"):
    szn = StrongZone(z, json.load(open(f"{FITS}/parameters_{safe(z)}_standard.json")), FITS)
    for r in chk[chk.zone == z].itertuples():
        s0 = tday(r.week); cf, tot = szn.week(s0)
        rows.append(dict(zone=z, week=r.week, renewal=tot, cascade_factor=cf, sim_mean=r.sim_mean, sim_se=r.sim_se))
rc = pd.DataFrame(rows); rc["z_score"] = (rc.renewal - rc.sim_mean) / rc.sim_se
print(rc.round(2).to_string())
print(f"mean ratio renewal/sim {np.mean(rc.renewal / rc.sim_mean):.3f}; mean ratio simple/sim {np.mean(chk.engine_cascade / chk.sim_mean):.3f}; "
      f"|z| <= 2 in {int((rc.z_score.abs() <= 2).sum())} of {len(rc)}")
rc.to_csv(f"{Z}/sim_check_renewal.csv", index=False)

# %% [18] 2026-12-10 23:23 UTC | Diagnose the 10% gap: simulated weekly events inside vs outside the zone, against the engine with and without the in-zone fraction
z = "SU/AU#0"; pj_ = json.load(open(f"{FITS}/parameters_{safe(z)}_standard.json")); par = dict(pj_["final_parameters"])
szn = StrongZone(z, pj_, FITS); poly = szn.poly
s0 = tday("2023-04-28"); ev = zone_events(z)
hist = ev[ev.t < s0][["latitude", "longitude", "time", "magnitude"]].copy(); hist["xi_plus_1"] = 1.0
t_start = D0 + pd.Timedelta(days=float(s0)); t_end = t_start + pd.Timedelta(days=7)
np.random.seed(11); ins, outs, gens = [], [], []
for i in range(200):
    c = simulate_catalog_continuation(hist, auxiliary_start=pd.Timestamp("1990-01-01"), auxiliary_end=t_start, polygon=poly,
                                      simulation_end=t_end, parameters=par, mc=pj_["m_ref"] - 0.05, beta_main=pj_["beta"],
                                      delta_m=0.1, m_max=9.5, filter_polygon=False)
    new = c[(c.time >= t_start) & (c.time < t_end)]
    inside = shapely.contains_xy(poly, new.latitude.to_numpy(), new.longitude.to_numpy())
    ins.append(inside.sum()); outs.append((~inside).sum())
    if i == 0:
        print("simulated catalog columns:", list(c.columns))
ins, outs = np.array(ins), np.array(outs)
c_, om, tau = szn.tp; n = np.searchsorted(szn.tj, s0)
k0, a_, cc, om_, tau_, d_, gm, rh = P(par)
prod_full = szn.prod / np.maximum(szn.fin, 1e-12)
direct_full = szn.bg_day * 7 + np.sum(prod_full[:n] * _time_integral(c_, om, tau, s0 - szn.tj[:n], s0 - szn.tj[:n] + 7))
direct_in = szn.bg_day * 7 + np.sum(szn.prod[:n] * _time_integral(c_, om, tau, s0 - szn.tj[:n], s0 - szn.tj[:n] + 7))
cf, tot = szn.week(s0)
print(f"simulated per week: inside {ins.mean():.2f} +- {ins.std(ddof=1) / np.sqrt(len(ins)):.2f}, outside {outs.mean():.2f}, all {(ins + outs).mean():.2f}")
print(f"engine: direct inside {direct_in:.2f}, direct anywhere {direct_full:.2f}; with cascade inside {tot:.2f}")
print(f"engine in-zone fraction of direct triggering (weighted): {(direct_in - szn.bg_day * 7) / (direct_full - szn.bg_day * 7):.3f}")

# %% [19] 2026-12-10 23:23 UTC | Check the magnitudes the simulator generates against the completeness cut
np.random.seed(3); mags = []
for i in range(100):
    c = simulate_catalog_continuation(hist, auxiliary_start=pd.Timestamp("1990-01-01"), auxiliary_end=t_start, polygon=poly,
                                      simulation_end=t_end, parameters=par, mc=pj_["m_ref"] - 0.05, beta_main=pj_["beta"],
                                      delta_m=0.1, m_max=9.5, filter_polygon=True)
    new = c[(c.time >= t_start) & (c.time < t_end)]; mags.append(new.magnitude.to_numpy())
mags = np.concatenate(mags)
print("m_ref", pj_["m_ref"], "| simulated new events:", len(mags), "| min", mags.min(), "| distinct lowest values", np.unique(np.round(mags, 3))[:5])
print("share below m_ref - 0.05:", round(float(np.mean(mags < pj_["m_ref"] - 0.05 - 1e-9)), 3), "| mean count per week at M >= m_ref:",
      round(float(np.sum(mags >= pj_["m_ref"] - 1e-9)) / 100, 2), "(all:", round(len(mags) / 100, 2), ")")

# %% [20] 2026-12-10 23:24 UTC | Re-run the simulator check with the package's own forecast settings (continuous magnitudes above m_ref - 0.05), 11 weeks x 200 runs
def weekly_counts_sim2(z, pj, s0, nsim, seed):
    par = dict(pj["final_parameters"]); ev = zone_events(z); poly = Polygon(zones[z]["coords"])
    hist = ev[ev.t < s0][["latitude", "longitude", "time", "magnitude"]].copy(); hist["xi_plus_1"] = 1.0
    t_start = D0 + pd.Timedelta(days=float(s0)); t_end = t_start + pd.Timedelta(days=7)
    np.random.seed(seed); cnt = []
    for i in range(nsim):     # as ETASSimulation calls it: mc = m_ref - delta_m/2, no delta_m, m_max + delta_m/2
        c = simulate_catalog_continuation(hist, auxiliary_start=pd.Timestamp("1990-01-01"), auxiliary_end=t_start, polygon=poly,
                                          simulation_end=t_end, parameters=par, mc=pj["m_ref"] - pj["delta_m"] / 2,
                                          beta_main=pj["beta"], m_max=9.5 + 0.05, filter_polygon=True)
        cnt.append(int(((c.time >= t_start) & (c.time < t_end)).sum()))
    return np.array(cnt)
rows = []; t0 = time.time()
for z in ("SU/AU#0", "NH/AU#0"):
    pj_ = json.load(open(f"{FITS}/parameters_{safe(z)}_standard.json")); szn = StrongZone(z, pj_, FITS)
    for k, r in enumerate(chk[chk.zone == z].itertuples()):
        s0 = tday(r.week); cf, tot = szn.week(s0); sims = weekly_counts_sim2(z, pj_, s0, 200, seed=100 + k)
        rows.append(dict(zone=z, week=r.week, engine=tot, cascade_factor=cf, sim_mean=sims.mean(), sim_se=sims.std(ddof=1) / np.sqrt(len(sims))))
rc2 = pd.DataFrame(rows); rc2["z_score"] = (rc2.engine - rc2.sim_mean) / rc2.sim_se
print(rc2.round(2).to_string())
print(f"{time.time() - t0:.0f} s | mean ratio engine/sim {np.mean(rc2.engine / rc2.sim_mean):.3f} | pooled z {rc2.z_score.sum() / np.sqrt(len(rc2)):.2f} | "
      f"|z| <= 2 in {int((rc2.z_score.abs() <= 2).sum())} of {len(rc2)}")
rc2.to_csv(f"{Z}/sim_check_final.csv", index=False)

# %% [21] 2026-12-10 23:27 UTC | Update held-out 2015-2019 scores with the newly finished fits
done = set(zip(sel.zone, sel.variant)); rows = []
for z in ZN:
    for v in ("standard", "positive", "freebg", "positive_freebg"):
        fid = f"{safe(z)}_{v}"
        if (z, v) in done or not os.path.exists(f"{FITS}/parameters_{fid}.json"):
            continue
        rows.append(dict(zone=z, variant=v, **heldout_ll(z, json.load(open(f"{FITS}/parameters_{fid}.json")), FITS, T1d_, T2d_)))
sel = pd.concat([sel, pd.DataFrame(rows)], ignore_index=True); sel.to_csv(SEL_CSV, index=False)
piv = sel.pivot_table(index="zone", columns="variant", values="ll")
V4 = ["standard", "positive", "freebg", "positive_freebg"]
full4 = piv.dropna(subset=[v for v in V4 if v in piv.columns]) if all(v in piv.columns for v in V4) else piv.iloc[:0]
nev = sel[sel.variant == "basic"].set_index("zone").n
print("zones with all four variants scored:", len(full4), "| held-out events in them:", int(nev.loc[full4.index].sum()))
for v in ["basic"] + V4:
    print(f"  {v:16s} per held-out event vs standard {(full4[v].sum() - full4['standard'].sum()) / nev.loc[full4.index].sum():+.4f}  "
          f"best in {int((full4[V4].idxmax(axis=1) == v).sum()) if v in V4 else '-'} zones")

# %% [22] 2026-12-10 23:37 UTC | Define final scoring: exact within-week cascade for both ETAS versions, per-target gains, zone-level log-likelihood ratios
def cascade_matrix_fn(tint, Eprod):
    A = np.zeros((NB, NB)); us = (np.arange(16) + 0.5) / 16 * DELTA
    for i in range(NB):
        for k in range(i, NB):
            lo_ = np.maximum(k * DELTA - (i * DELTA + us), 0.0); hi_ = (k + 1) * DELTA - (i * DELTA + us)
            A[k, i] = Eprod * np.mean(tint(lo_, hi_))
    return A
class BasicZone:
    """temporal ETAS (shared triggering, zone background) with the same exact within-week cascade"""
    def __init__(self, z, b):
        ev = zone_events(z); zi = ZN.index(z); self.b = b
        self.tj = ev.t.to_numpy(); self.w = np.exp(b["alpha"] * (ev.magnitude.to_numpy() - (ZMC[z] - 0.05)))
        self.mu = b["mu"][zi]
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
            det.append(dict(zone=z, Mt=Mt, id=tg.id.iloc[i], time=tg.time.iloc[i], magnitude=tg.magnitude.iloc[i],
                            latitude=tg.latitude.iloc[i], longitude=((tg.longitude.iloc[i] + zones[z]["L0"] + 180) % 360) - 180,
                            week_start=str((D0 + pd.Timedelta(days=float(sw[wk[i]]))).date()),
                            gain_strong=float(L_s[i] / L_r[i]), gain_basic=float(L_b[i] / L_r[i])))
    return rows, det
print("scoring functions ready; weeks:", W, "from", (D0 + pd.Timedelta(days=float(sw[0]))).date(), "to", (D0 + pd.Timedelta(days=float(sw[-1] + 7))).date())

# %% [23] 2026-12-10 23:52 UTC | Parameter recovery: simulate 1990-2015 catalogues with the package at fitted values for two zones, refit with the same setup, compare
from etas.simulation import generate_catalog
from etas.inversion import branching_ratio, parameter_dict2array
rec = []
for z in ("NA/PA#0", "IN\\BU#0"):
    pj_ = json.load(open(f"{FITS}/parameters_{safe(z)}_standard.json")); truth = pj_["final_parameters"]
    poly = Polygon(zones[z]["coords"])
    for seed in (1, 2):
        np.random.seed(seed)
        simc = generate_catalog(polygon=poly, timewindow_start=pd.Timestamp("1990-01-01"), timewindow_end=pd.Timestamp("2015-01-01"),
                                parameters=truth, mc=pj_["m_ref"], beta_main=pj_["beta"], delta_m=0.1, m_max=9.5)
        simc = simc.reset_index(drop=True); simc["id"] = np.arange(len(simc)); simc["time"] = pd.to_datetime(simc.time)
        cfg = dict(catalog=simc[["id", "latitude", "longitude", "time", "magnitude"]], shape_coords=zones[z]["coords"],
                   auxiliary_start="1990-01-01 00:00:00", timewindow_start="2000-01-01 00:00:00", timewindow_end="2015-01-01 00:00:00",
                   mc=pj_["m_ref"], delta_m=0.1, coppersmith_multiplier=100, theta_0=dict(THETA0), max_iterations=500,
                   id=f"recovery_{safe(z)}_{seed}")
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cc = ETASParameterCalculation(cfg); cc.prepare(); fit = cc.invert()
        row = dict(zone=z, seed=seed, n_sim=len(simc), secs=round(time.time() - t0))
        for k in ("log10_mu", "log10_k0", "a", "log10_c", "omega", "log10_tau", "log10_d", "gamma", "rho"):
            row[f"{k}_true"], row[f"{k}_fit"] = truth[k], fit[k]
        row["branching_true"] = float(branching_ratio(parameter_dict2array(truth), pj_["beta"]))
        row["branching_fit"] = float(branching_ratio(parameter_dict2array(fit), cc.beta))
        rec.append(row); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
rec = pd.DataFrame(rec); rec.to_csv(f"{Z}/recovery.csv", index=False)

# %% [24] 2026-12-11 00:03 UTC | Held-out scores for all finished fits; how much of the held-out data the complete zones cover, and how consistent the ranking is
done = set(zip(sel.zone, sel.variant)); rows = []
for z in ZN:
    for v in V4:
        fid = f"{safe(z)}_{v}"
        if (z, v) in done or not os.path.exists(f"{FITS}/parameters_{fid}.json"):
            continue
        rows.append(dict(zone=z, variant=v, **heldout_ll(z, json.load(open(f"{FITS}/parameters_{fid}.json")), FITS, T1d_, T2d_)))
sel = pd.concat([sel, pd.DataFrame(rows)], ignore_index=True); sel.to_csv(SEL_CSV, index=False)
piv = sel.pivot_table(index="zone", columns="variant", values="ll"); full4 = piv.dropna(subset=V4)
nev = sel[sel.variant == "basic"].set_index("zone").n
cov = nev.loc[full4.index].sum() / nev.sum()
print(f"zones with all four variants: {len(full4)} of {len(ZN)}, holding {nev.loc[full4.index].sum()} of {nev.sum()} held-out events ({cov:.0%})")
for v in ["basic"] + V4:
    d = (full4[v] - full4["standard"]) / nev.loc[full4.index]
    print(f"  {v:16s} total vs standard {(full4[v].sum() - full4['standard'].sum()):+9.1f}  per event {(full4[v].sum() - full4['standard'].sum()) / nev.loc[full4.index].sum():+.4f}"
          + (f"  best in {int((full4[V4].idxmax(axis=1) == v).sum())} zones" if v in V4 else ""))
best = full4[V4].idxmax(axis=1); print("winner by zone:", best.value_counts().to_dict())
# paired check: zone-by-zone difference freebg - standard
dd = full4["freebg"] - full4["standard"]; print(f"freebg - standard by zone: positive in {int((dd > 0).sum())} of {len(dd)}, median {dd.median():+.1f}")

# %% [25] 2026-12-11 00:03 UTC | Background refit worker 1 of 2: winner (free background) on 2000-2019, warm-started, all zones
import os, json, time, logging, warnings, numpy as np, pandas as pd
from etas.inversion import ETASParameterCalculation
logging.getLogger().setLevel(logging.ERROR); logging.getLogger("etas").setLevel(logging.ERROR)
WORKER, V = 0, "freebg"
G = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "global"); Z = f"{G}/zones"; FITS = f"{Z}/fits"
zones = json.load(open(f"{Z}/zones.json")); zt = pd.read_csv(f"{Z}/zone_table.csv")
safe = lambda z: z.replace("/", "-").replace("\\", "_").replace("#", "_")
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
def load_zone_cat(zname):
    c = pd.read_csv(f"{Z}/cat_{safe(zname)}.csv"); c["time"] = pd.to_datetime(c.time)
    return c[["id", "latitude", "longitude", "time", "magnitude"]].reset_index(drop=True)
def warm(z):
    for v in (V, "standard"):
        f = f"{FITS}/parameters_{safe(z)}_{v}.json"
        if os.path.exists(f):
            with open(f) as fh:
                fp = json.load(fh)["final_parameters"]
            return {k: fp[k] for k in THETA0}, v
    return dict(THETA0), "default"
order = zt.sort_values("n_train", ascending=False).zone.tolist()
t_all = time.time()
for i, z in enumerate(order):
    if i % 2 != WORKER:
        continue
    fid = f"{safe(z)}_{V}_full"
    if os.path.exists(f"{FITS}/parameters_{fid}.json") or os.path.exists(f"{FITS}/failed_{fid}.txt"):
        continue
    th0, src = warm(z); t0 = time.time()
    cfg = dict(catalog=load_zone_cat(z), shape_coords=zones[z]["coords"], auxiliary_start="1990-01-01 00:00:00",
               timewindow_start="2000-01-01 00:00:00", timewindow_end="2020-01-01 00:00:00", delta_m=0.1, coppersmith_multiplier=100,
               theta_0=th0, max_iterations=500, id=fid, name=f"{z} {V} 2000-2019", mc=float(zt.set_index("zone").loc[z, "mc"]),
               free_background=True, bw_sq=30.0 ** 2)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            calc = ETASParameterCalculation(cfg); calc.prepare(); calc.invert(); calc.store_results(FITS + "/", store_pij=False)
        print(f"{z:12s} ok {time.time() - t0:6.0f} s it {calc.i} (start: {src})", flush=True)
    except Exception as e:
        open(f"{FITS}/failed_{fid}.txt", "w").write(repr(e)); print(f"{z:12s} FAILED {type(e).__name__}: {str(e)[:120]}", flush=True)
print(f"worker {WORKER} done in {time.time() - t_all:.0f} s")

# %% [26] 2026-12-11 00:03 UTC | Background refit worker 2 of 2: winner (free background) on 2000-2019, warm-started, all zones
import os, json, time, logging, warnings, numpy as np, pandas as pd
from etas.inversion import ETASParameterCalculation
logging.getLogger().setLevel(logging.ERROR); logging.getLogger("etas").setLevel(logging.ERROR)
WORKER, V = 1, "freebg"
G = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "global"); Z = f"{G}/zones"; FITS = f"{Z}/fits"
zones = json.load(open(f"{Z}/zones.json")); zt = pd.read_csv(f"{Z}/zone_table.csv")
safe = lambda z: z.replace("/", "-").replace("\\", "_").replace("#", "_")
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
def load_zone_cat(zname):
    c = pd.read_csv(f"{Z}/cat_{safe(zname)}.csv"); c["time"] = pd.to_datetime(c.time)
    return c[["id", "latitude", "longitude", "time", "magnitude"]].reset_index(drop=True)
def warm(z):
    for v in (V, "standard"):
        f = f"{FITS}/parameters_{safe(z)}_{v}.json"
        if os.path.exists(f):
            with open(f) as fh:
                fp = json.load(fh)["final_parameters"]
            return {k: fp[k] for k in THETA0}, v
    return dict(THETA0), "default"
order = zt.sort_values("n_train", ascending=False).zone.tolist()
t_all = time.time()
for i, z in enumerate(order):
    if i % 2 != WORKER:
        continue
    fid = f"{safe(z)}_{V}_full"
    if os.path.exists(f"{FITS}/parameters_{fid}.json") or os.path.exists(f"{FITS}/failed_{fid}.txt"):
        continue
    th0, src = warm(z); t0 = time.time()
    cfg = dict(catalog=load_zone_cat(z), shape_coords=zones[z]["coords"], auxiliary_start="1990-01-01 00:00:00",
               timewindow_start="2000-01-01 00:00:00", timewindow_end="2020-01-01 00:00:00", delta_m=0.1, coppersmith_multiplier=100,
               theta_0=th0, max_iterations=500, id=fid, name=f"{z} {V} 2000-2019", mc=float(zt.set_index("zone").loc[z, "mc"]),
               free_background=True, bw_sq=30.0 ** 2)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            calc = ETASParameterCalculation(cfg); calc.prepare(); calc.invert(); calc.store_results(FITS + "/", store_pij=False)
        print(f"{z:12s} ok {time.time() - t0:6.0f} s it {calc.i} (start: {src})", flush=True)
    except Exception as e:
        open(f"{FITS}/failed_{fid}.txt", "w").write(repr(e)); print(f"{z:12s} FAILED {type(e).__name__}: {str(e)[:120]}", flush=True)
print(f"worker {WORKER} done in {time.time() - t_all:.0f} s")

# %% [27] 2026-12-11 00:04 UTC | Score every zone whose final refit is done (weekly forecasts 2010-2026, M6+ and M7+), saving per zone
SC = f"{Z}/scores"; os.makedirs(SC, exist_ok=True)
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
            json.dump(dict(rows=rows_z, det=[{**d, "time": str(d["time"])} for d in det_z]), fh)
        new += 1; print(f"scored {z} in {time.time() - t0:.0f} s", flush=True)
    return new
print("newly scored:", score_ready(), "| total scored:", len(glob.glob(f"{SC}/*.json")))

# %% [28] 2026-12-11 00:08 UTC | Score zones whose final refit is done
print("newly scored:", score_ready(), "| total scored:", len(glob.glob(f"{SC}/*.json")))
with open(f"{SC}/{safe('SU/AU#0')}.json") as fh:
    print(pd.DataFrame(json.load(fh)["rows"]).round(2).to_string())

# %% [29] 2026-12-11 00:14 UTC | Score zones whose final refit is done
print("newly scored:", score_ready(), "| total scored:", len(glob.glob(f"{SC}/*.json")))

# %% [30] 2026-12-11 00:19 UTC | Score zones whose final refit is done
print("newly scored:", score_ready(), "| total scored:", len(glob.glob(f"{SC}/*.json")))

# %% [31] 2026-12-11 00:25 UTC | Score zones whose final refit is done
print("newly scored:", score_ready(), "| total scored:", len(glob.glob(f"{SC}/*.json")))

# %% [32] 2026-12-11 00:29 UTC | Restart refit worker 1 of 2 (skips the 18 zones already refitted)
import os, json, time, logging, warnings, numpy as np, pandas as pd
from etas.inversion import ETASParameterCalculation
logging.getLogger().setLevel(logging.ERROR); logging.getLogger("etas").setLevel(logging.ERROR)
WORKER, V = 0, "freebg"
G = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "global"); Z = f"{G}/zones"; FITS = f"{Z}/fits"
zones = json.load(open(f"{Z}/zones.json")); zt = pd.read_csv(f"{Z}/zone_table.csv")
safe = lambda z: z.replace("/", "-").replace("\\", "_").replace("#", "_")
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
def load_zone_cat(zname):
    c = pd.read_csv(f"{Z}/cat_{safe(zname)}.csv"); c["time"] = pd.to_datetime(c.time)
    return c[["id", "latitude", "longitude", "time", "magnitude"]].reset_index(drop=True)
def warm(z):
    for v in (V, "standard"):
        f = f"{FITS}/parameters_{safe(z)}_{v}.json"
        if os.path.exists(f):
            with open(f) as fh:
                fp = json.load(fh)["final_parameters"]
            return {k: fp[k] for k in THETA0}, v
    return dict(THETA0), "default"
order = zt.sort_values("n_train", ascending=False).zone.tolist()
t_all = time.time()
for i, z in enumerate(order):
    if i % 2 != WORKER:
        continue
    fid = f"{safe(z)}_{V}_full"
    if os.path.exists(f"{FITS}/parameters_{fid}.json") or os.path.exists(f"{FITS}/failed_{fid}.txt"):
        continue
    th0, src = warm(z); t0 = time.time()
    cfg = dict(catalog=load_zone_cat(z), shape_coords=zones[z]["coords"], auxiliary_start="1990-01-01 00:00:00",
               timewindow_start="2000-01-01 00:00:00", timewindow_end="2020-01-01 00:00:00", delta_m=0.1, coppersmith_multiplier=100,
               theta_0=th0, max_iterations=500, id=fid, name=f"{z} {V} 2000-2019", mc=float(zt.set_index("zone").loc[z, "mc"]),
               free_background=True, bw_sq=30.0 ** 2)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            calc = ETASParameterCalculation(cfg); calc.prepare(); calc.invert(); calc.store_results(FITS + "/", store_pij=False)
        print(f"{z:12s} ok {time.time() - t0:6.0f} s it {calc.i} (start: {src})", flush=True)
    except Exception as e:
        open(f"{FITS}/failed_{fid}.txt", "w").write(repr(e)); print(f"{z:12s} FAILED {type(e).__name__}: {str(e)[:120]}", flush=True)
print(f"worker {WORKER} done in {time.time() - t_all:.0f} s")

# %% [33] 2026-12-11 00:29 UTC | Restart refit worker 2 of 2 (skips the 18 zones already refitted)
import os, json, time, logging, warnings, numpy as np, pandas as pd
from etas.inversion import ETASParameterCalculation
logging.getLogger().setLevel(logging.ERROR); logging.getLogger("etas").setLevel(logging.ERROR)
WORKER, V = 1, "freebg"
G = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "global"); Z = f"{G}/zones"; FITS = f"{Z}/fits"
zones = json.load(open(f"{Z}/zones.json")); zt = pd.read_csv(f"{Z}/zone_table.csv")
safe = lambda z: z.replace("/", "-").replace("\\", "_").replace("#", "_")
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
def load_zone_cat(zname):
    c = pd.read_csv(f"{Z}/cat_{safe(zname)}.csv"); c["time"] = pd.to_datetime(c.time)
    return c[["id", "latitude", "longitude", "time", "magnitude"]].reset_index(drop=True)
def warm(z):
    for v in (V, "standard"):
        f = f"{FITS}/parameters_{safe(z)}_{v}.json"
        if os.path.exists(f):
            with open(f) as fh:
                fp = json.load(fh)["final_parameters"]
            return {k: fp[k] for k in THETA0}, v
    return dict(THETA0), "default"
order = zt.sort_values("n_train", ascending=False).zone.tolist()
t_all = time.time()
for i, z in enumerate(order):
    if i % 2 != WORKER:
        continue
    fid = f"{safe(z)}_{V}_full"
    if os.path.exists(f"{FITS}/parameters_{fid}.json") or os.path.exists(f"{FITS}/failed_{fid}.txt"):
        continue
    th0, src = warm(z); t0 = time.time()
    cfg = dict(catalog=load_zone_cat(z), shape_coords=zones[z]["coords"], auxiliary_start="1990-01-01 00:00:00",
               timewindow_start="2000-01-01 00:00:00", timewindow_end="2020-01-01 00:00:00", delta_m=0.1, coppersmith_multiplier=100,
               theta_0=th0, max_iterations=500, id=fid, name=f"{z} {V} 2000-2019", mc=float(zt.set_index("zone").loc[z, "mc"]),
               free_background=True, bw_sq=30.0 ** 2)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            calc = ETASParameterCalculation(cfg); calc.prepare(); calc.invert(); calc.store_results(FITS + "/", store_pij=False)
        print(f"{z:12s} ok {time.time() - t0:6.0f} s it {calc.i} (start: {src})", flush=True)
    except Exception as e:
        open(f"{FITS}/failed_{fid}.txt", "w").write(repr(e)); print(f"{z:12s} FAILED {type(e).__name__}: {str(e)[:120]}", flush=True)
print(f"worker {WORKER} done in {time.time() - t_all:.0f} s")

# %% [34] 2026-12-11 00:30 UTC | Rebuild the scoring session after the restart: write all scoring code to a module and load it
import os
LIB_SRC = r'''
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
'''
LIB = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")
open(LIB, "w").write(LIB_SRC)
exec(compile(LIB_SRC, LIB, "exec"))
print("session rebuilt:", len(ZN), "zones; weeks", W, "| newly scored:", score_ready(), "| total scored:", len(glob.glob(f"{SC}/*.json")))

# %% [35] 2026-12-11 00:35 UTC | Score zones whose final refit is done
print("newly scored:", score_ready(), "| total scored:", len(glob.glob(f"{SC}/*.json")))

# %% [36] 2026-12-11 00:44 UTC | Score zones whose final refit is done
print("newly scored:", score_ready(), "| total scored:", len(glob.glob(f"{SC}/*.json")))

# %% [37] 2026-12-11 00:54 UTC | Score zones whose final refit is done
print("newly scored:", score_ready(), "| total scored:", len(glob.glob(f"{SC}/*.json")))

# %% [38] 2026-12-11 00:54 UTC | Refit the BH/CL zone with its northernmost vertex nudged 0.01 degrees (package projection rejects latitude bounds symmetric about the equator), then score it
import warnings, logging
from etas.inversion import ETASParameterCalculation
logging.getLogger().setLevel(logging.ERROR); logging.getLogger("etas").setLevel(logging.ERROR)
zb = "BH/CL#0"; co = np.array(zones[zb]["coords"]); print("latitude bounds before:", co[:, 0].min(), co[:, 0].max())
imax = np.argmax(co[:, 0]); co[imax, 0] += 0.01
if np.allclose(co[0], co[-1]) is False or imax in (0, len(co) - 1):
    co[0], co[-1] = co[0], co[0]          # keep the ring closed
zones[zb]["coords"] = co.tolist(); print("latitude bounds after:", co[:, 0].min(), co[:, 0].max())
with open(f"{Z}/zones.json", "w") as fh:
    json.dump(zones, fh)
_ev_cache.pop(zb, None)
cz = pd.read_csv(f"{Z}/cat_{safe(zb)}.csv"); cz["time"] = pd.to_datetime(cz.time)
fid = f"{safe(zb)}_freebg_full"
cfg = dict(catalog=cz[["id", "latitude", "longitude", "time", "magnitude"]], shape_coords=zones[zb]["coords"], auxiliary_start="1990-01-01 00:00:00",
           timewindow_start="2000-01-01 00:00:00", timewindow_end="2020-01-01 00:00:00", delta_m=0.1, coppersmith_multiplier=100,
           theta_0={"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6},
           max_iterations=500, id=fid, name=f"{zb} freebg 2000-2019", mc=float(ZMC[zb]), free_background=True, bw_sq=30.0 ** 2)
t0 = time.time()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    cb = ETASParameterCalculation(cfg); cb.prepare(); cb.invert(); cb.store_results(FITS + "/", store_pij=False)
if os.path.exists(f"{FITS}/failed_{fid}.txt"):
    os.remove(f"{FITS}/failed_{fid}.txt")
print(f"refit ok in {time.time() - t0:.0f} s, {cb.i} iterations | newly scored:", score_ready())

# %% [39] 2026-12-11 00:57 UTC | Aggregate scores over all 57 zones: gain per earthquake for basic and strong ETAS vs smoothed seismicity, zone bootstrap, calibration
rows, det = [], []
for f in sorted(glob.glob(f"{SC}/*.json")):
    with open(f) as fh:
        d = json.load(fh)
    rows += d["rows"]; det += d["det"]
R = pd.DataFrame(rows); D = pd.DataFrame(det)
rng = np.random.default_rng(0); out = []
for (Mt, per), g in R.groupby(["Mt", "period"]):
    N = g.n.sum(); Ls, Lb = g.ll_strong.sum(), g.ll_basic.sum()
    zs = g.zone.to_numpy(); bs = []
    for _ in range(2000):
        s = g.iloc[rng.integers(0, len(g), len(g))]
        n_ = s.n.sum()
        if n_ > 0:
            bs.append((s.ll_strong.sum() / n_, s.ll_basic.sum() / n_, (s.ll_strong.sum() - s.ll_basic.sum()) / n_))
    bs = np.exp(np.array(bs)); lo, hi = np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
    out.append(dict(target=f"M{Mt:.0f}+", period=per, earthquakes=int(N),
                    strong=np.exp(Ls / N), strong_lo=lo[0], strong_hi=hi[0], basic=np.exp(Lb / N), basic_lo=lo[1], basic_hi=hi[1],
                    strong_vs_basic=np.exp((Ls - Lb) / N), svb_lo=lo[2], svb_hi=hi[2],
                    expected_strong=g.exp_strong.sum(), expected_basic=g.exp_basic.sum(), expected_ref=g.exp_ref.sum()))
S = pd.DataFrame(out)
pd.set_option("display.width", 200)
print(S.round(2).to_string(index=False))
d7 = D[D.Mt == 7.0].copy()
print(f"\nM7+ targets: {len(d7)}; strong ETAS odds above basic ETAS for {int((d7.gain_strong > d7.gain_basic).sum())}; "
      f"strong odds > 1 for {int((d7.gain_strong > 1).sum())}, > 10 for {int((d7.gain_strong > 10).sum())}; "
      f"median strong {d7.gain_strong.median():.2f}, median basic {d7.gain_basic.median():.2f}")
S.to_csv(f"{Z}/final_scores.csv", index=False); D.to_csv(f"{Z}/final_targets.csv", index=False)

# %% [40] 2026-12-11 00:58 UTC | Diagnostic: rescore 2010-2019 with the smoothed map and reference rate built from 2000-2009 only (removes hindsight from the map)
T10 = tday("2010-01-01"); nw_tr = int((sw < T2d_).sum())
rows9 = []
for z in ZN:
    ev = zone_events(z)
    n19 = SMOOTH[z]["n"]; n09 = int(((ev.t >= T0d) & (ev.t < T10)).sum())
    C19, C09 = n19 / (T2d_ - T0d) * 7, max(n09, 1) / (T10 - T0d) * 7
    m19, m09 = smooth_map(z, T2d_), smooth_map(z, T10)
    for Mt in (6.0, 7.0):
        dz = D[(D.zone == z) & (D.Mt == Mt)].copy()
        dz = dz[pd.to_datetime(dz.time) < pd.Timestamp("2020-01-01")]
        g = R[(R.zone == z) & (R.Mt == Mt) & (R.period == "2010-2019")].iloc[0]
        Pt = np.exp(-BETA[z] * (Mt - ZMC[z]))
        exp_ref09 = Pt * C09 * nw_tr
        if len(dz):
            la_s = dz.latitude.to_numpy(); lo_s = ((dz.longitude.to_numpy() - zones[z]["L0"] + 180) % 360) - 180
            u19 = bg_density(m19, la_s, lo_s); u09 = np.maximum(bg_density(m09, la_s, lo_s), 1e-12)
            gs9 = dz.gain_strong.to_numpy() * (C19 * u19) / (C09 * u09); gb9 = dz.gain_basic.to_numpy() * C19 / C09
        else:
            gs9 = gb9 = np.array([])
        rows9.append(dict(zone=z, Mt=Mt, n=len(dz), ll_s=float(np.sum(np.log(gs9)) - (g.exp_strong - exp_ref09)),
                          ll_b=float(np.sum(np.log(gb9)) - (g.exp_basic - exp_ref09))))
R9 = pd.DataFrame(rows9)
for Mt, g in R9.groupby("Mt"):
    N = g.n.sum()
    print(f"M{Mt:.0f}+ 2010-2019, map from 2000-2009: n {N}; strong {np.exp(g.ll_s.sum() / N):.2f}, basic {np.exp(g.ll_b.sum() / N):.2f}, "
          f"strong vs basic {np.exp((g.ll_s.sum() - g.ll_b.sum()) / N):.2f}")

# %% [41] 2026-12-11 00:58 UTC | Same diagnostic, parsing the mixed time formats
D["t_parsed"] = pd.to_datetime(D.time, format="mixed")
rows9 = []
for z in ZN:
    ev = zone_events(z)
    n19 = SMOOTH[z]["n"]; n09 = int(((ev.t >= T0d) & (ev.t < T10)).sum())
    C19, C09 = n19 / (T2d_ - T0d) * 7, max(n09, 1) / (T10 - T0d) * 7
    m19, m09 = smooth_map(z, T2d_), smooth_map(z, T10)
    for Mt in (6.0, 7.0):
        dz = D[(D.zone == z) & (D.Mt == Mt) & (D.t_parsed < pd.Timestamp("2020-01-01"))]
        g = R[(R.zone == z) & (R.Mt == Mt) & (R.period == "2010-2019")].iloc[0]
        Pt = np.exp(-BETA[z] * (Mt - ZMC[z])); exp_ref09 = Pt * C09 * nw_tr
        if len(dz):
            la_s = dz.latitude.to_numpy(); lo_s = ((dz.longitude.to_numpy() - zones[z]["L0"] + 180) % 360) - 180
            u19 = bg_density(m19, la_s, lo_s); u09 = np.maximum(bg_density(m09, la_s, lo_s), 1e-12)
            gs9 = dz.gain_strong.to_numpy() * (C19 * u19) / (C09 * u09); gb9 = dz.gain_basic.to_numpy() * C19 / C09
        else:
            gs9 = gb9 = np.array([])
        rows9.append(dict(zone=z, Mt=Mt, n=len(dz), ll_s=float(np.sum(np.log(gs9)) - (g.exp_strong - exp_ref09)),
                          ll_b=float(np.sum(np.log(gb9)) - (g.exp_basic - exp_ref09))))
R9 = pd.DataFrame(rows9)
for Mt, g in R9.groupby("Mt"):
    N = g.n.sum()
    print(f"M{Mt:.0f}+ 2010-2019, map from 2000-2009: n {N}; strong {np.exp(g.ll_s.sum() / N):.2f}, basic {np.exp(g.ll_b.sum() / N):.2f}, "
          f"strong vs basic {np.exp((g.ll_s.sum() - g.ll_b.sum()) / N):.2f}")

# %% [42] 2026-12-11 00:58 UTC | Assemble per-target results with place names; unseen-year M7+ summary for the figure
m7 = pd.read_csv(f"{G}/m7_events.csv")[["id", "place", "mag"]]
D = D.merge(m7.rename(columns={"mag": "mag_comcat"}), on="id", how="left")
old94 = set(pd.read_csv(f"{G}/targets.csv").id)
D["in_earlier_94"] = D.id.isin(old94)
D["period"] = np.where(D.t_parsed < pd.Timestamp("2020-01-01"), "2010-2019", "2020-2026")
u7 = D[(D.Mt == 7.0) & (D.period == "2020-2026")].copy()
u7["ratio"] = u7.gain_strong / u7.gain_basic
print(f"unseen-year M7+: {len(u7)} quakes; strong above basic for {int((u7.ratio > 1).sum())}; strong odds > 10x for {int((u7.gain_strong > 10).sum())}")
print(u7.sort_values("gain_strong", ascending=False)[["time", "magnitude", "place", "gain_strong", "gain_basic"]].head(8).round(2).to_string(index=False))
print(u7.sort_values("gain_strong")[["time", "magnitude", "place", "gain_strong", "gain_basic"]].head(4).round(3).to_string(index=False))
out_cols = ["time", "magnitude", "place", "latitude", "longitude", "zone", "period", "Mt", "week_start", "gain_basic", "gain_strong", "in_earlier_94", "id"]
tab = D[out_cols].rename(columns={"Mt": "target_threshold", "gain_basic": "odds_basic_etas", "gain_strong": "odds_strong_etas",
                                  "in_earlier_94": "in_earlier_94_target_list"}).sort_values(["target_threshold", "time"])
tab.to_csv("strong_etas_targets.csv", index=False); print("rows written:", len(tab))

# %% [43] 2026-12-11 01:03 UTC | Fit-year test without hindsight: all maps (reference, basic, strong background) from 2000-2009 quakes, rates unchanged; rescore 2010-2019
D["period"] = np.where(pd.to_datetime(D.week_start) < pd.Timestamp("2020-01-01"), "2010-2019", "2020-2026")
print("targets whose period changes when split by week start:", int((D.period != np.where(D.t_parsed < pd.Timestamp("2020-01-01"), "2010-2019", "2020-2026")).sum()))
T10 = tday("2010-01-01"); out_h, cf_all, nzero = [], [], 0
t0 = time.time()
for z in ZN:
    with open(f"{FITS}/parameters_{safe(z)}_freebg_full.json") as fh:
        pj = json.load(fh)
    par = pj["final_parameters"]; mc_min = pj["m_ref"] - pj["delta_m"] / 2
    ev = zone_events(z); poly = Polygon(zones[z]["coords"])
    tb = pd.read_csv(f"{FITS}/trig_and_bg_probs_{pj['id']}.csv", parse_dates=["time"], usecols=["time"])
    keep = (((tb.time - D0) / pd.Timedelta(days=1)) < T10).to_numpy()
    bm19 = background_model(pj, FITS)
    bm09 = dict(kind="free", la=bm19["la"][keep], lo=bm19["lo"][keep], w=bm19["w"][keep], bw_sq=bm19["bw_sq"])
    bd19 = bg_integral(bm19, poly, pj["area"], 1.0); bd09 = bg_integral(bm09, poly, pj["area"], 1.0)
    scale = bd19 / bd09 if bd09 > 0 else 0.0
    m19, m09 = smooth_map(z, T2d_), smooth_map(z, T10); C_ref = SMOOTH[z]["n"] / (T2d_ - T0d) * 7
    for Mt in (6.0, 7.0):
        dz = D[(D.zone == z) & (D.Mt == Mt) & (D.period == "2010-2019")]
        rz = R[(R.zone == z) & (R.Mt == Mt) & (R.period == "2010-2019")].iloc[0]
        if len(dz) != rz.n:
            print("count mismatch", z, Mt, len(dz), rz.n)
        if len(dz) == 0:
            out_h.append(dict(zone=z, Mt=Mt, n=0, ll_s09=float(rz.ll_strong), ll_b=float(rz.ll_basic), ll_s19=float(rz.ll_strong))); continue
        la_s = dz.latitude.to_numpy(); lo_s = ((dz.longitude.to_numpy() - zones[z]["L0"] + 180) % 360) - 180
        s0 = ((pd.to_datetime(dz.week_start) - D0) / pd.Timedelta(days=1)).to_numpy()
        trig = window(s0, 7.0, la_s, lo_s, ev.t.to_numpy(), ev.latitude.to_numpy(), ev.longitude.to_numpy(), ev.magnitude.to_numpy() - mc_min, par)
        u19, u09 = bg_density(m19, la_s, lo_s), bg_density(m09, la_s, lo_s); nzero += int((u09 <= 0).sum())
        L_s = dz.gain_strong.to_numpy() * C_ref * u19
        b19, b09 = bg_density(bm19, la_s, lo_s), bg_density(bm09, la_s, lo_s) * scale
        CF = L_s / (b19 * 7 + trig); cf_all += list(CF)
        gs09 = (b09 * 7 + trig) * CF / (C_ref * np.maximum(u09, 1e-300))
        pen = np.sum(np.log(dz.gain_strong.to_numpy())) - rz.ll_strong
        out_h.append(dict(zone=z, Mt=Mt, n=len(dz), ll_s09=float(np.sum(np.log(gs09)) - pen), ll_b=float(rz.ll_basic), ll_s19=float(rz.ll_strong)))
H = pd.DataFrame(out_h); cf_all = np.array(cf_all)
print(f"{time.time() - t0:.0f} s; targets with zero 2000-2009 map density: {nzero}")
print(f"recovered within-week cascade factors: min {cf_all.min():.3f}, median {np.median(cf_all):.3f}, max {cf_all.max():.3f}")
rng = np.random.default_rng(1)
for Mt, g in H.groupby("Mt"):
    N = g.n.sum(); a = g.ll_s09.sum(); b = g.ll_b.sum(); c = g.ll_s19.sum()
    bs = []
    for _ in range(2000):
        s = g.iloc[rng.integers(0, len(g), len(g))]
        if s.n.sum() > 0:
            bs.append((s.ll_s09.sum() - s.ll_b.sum()) / s.n.sum())
    lo, hi = np.exp(np.percentile(bs, [2.5, 97.5]))
    print(f"M{Mt:.0f}+ fit years, n {N}: all maps from 2000-2009 -> strong vs basic {np.exp((a - b) / N):.2f} ({lo:.2f}-{hi:.2f}); "
          f"with the 2000-2019 maps it was {np.exp((c - b) / N):.2f}; strong vs reference {np.exp(a / N):.2f}, basic vs reference {np.exp(b / N):.2f}")
H.to_csv(f"{Z}/fit_years_2009_maps.csv", index=False)

# %% [44] 2026-12-11 01:06 UTC | Independent check: package simulator vs my engine, triggered part, near 5 unseen-year M7+ targets (300 simulated weeks each)
import os, json, time, numpy as np, pandas as pd, shapely
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
from etas.simulation import simulate_catalog_continuation
Dt = pd.read_csv(f"{Z}/final_targets.csv")
picks = ["2025-07-29 23:24", "2021-08-22 21:33", "2024-06-28 05:36", "2021-02-10 13:19", "2021-03-04 19:28"]
KMDEG = np.pi * REARTH / 180.0
def hav(la1, lo1, la2, lo2):
    p1, p2, l1, l2 = map(np.radians, (la1, la2, lo1, lo2))
    return 2 * REARTH * np.arcsin(np.sqrt(np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin((l2 - l1) / 2) ** 2))
rows = []; t_all = time.time()
for k, pre in enumerate(picks):
    r = Dt[(Dt.Mt == 7.0) & Dt.time.str.startswith(pre)].iloc[0]; z = r.zone
    la0 = r.latitude; lo0 = ((r.longitude - zones[z]["L0"] + 180) % 360) - 180; s0 = tday(r.week_start)
    with open(f"{FITS}/parameters_{safe(z)}_freebg_full.json") as fh:
        pj = json.load(fh)
    szn = StrongZone(z, pj, FITS); szn.bg_day = 0.0
    cf, tot = szn.week(s0)                                   # engine, triggered part only, whole zone
    h = 2.5; g = np.arange(-100 + h / 2, 100, h); DX, DY = np.meshgrid(g, g)
    gla = la0 + DY.ravel() / KMDEG; glo = lo0 + DX.ravel() / (KMDEG * np.cos(np.radians(gla)))
    m = (hav(la0, lo0, gla, glo) <= 100.0) & shapely.contains_xy(szn.poly, gla, glo)
    dens = window(np.full(m.sum(), s0), 7.0, gla[m], glo[m], szn.tj, szn.la, szn.lo, szn.mp, szn.par)
    eng_disk = dens.sum() * h * h * cf
    par = dict(pj["final_parameters"]); par["log10_mu"] = -30.0      # background off in the simulator too
    ev = zone_events(z); hist = ev[ev.t < s0][["latitude", "longitude", "time", "magnitude"]].copy(); hist["xi_plus_1"] = 1.0
    t_start = D0 + pd.Timedelta(days=float(s0)); t_end = t_start + pd.Timedelta(days=7)
    np.random.seed(500 + k); n_zone, n_disk = [], []; t0 = time.time()
    for i in range(300):
        c = simulate_catalog_continuation(hist, auxiliary_start=pd.Timestamp("1990-01-01"), auxiliary_end=t_start, polygon=szn.poly,
                                          simulation_end=t_end, parameters=par, mc=pj["m_ref"] - pj["delta_m"] / 2,
                                          beta_main=pj["beta"], m_max=9.5 + 0.05, filter_polygon=True)
        c = c[(c.time >= t_start) & (c.time < t_end)]
        n_zone.append(len(c)); n_disk.append(int((hav(la0, lo0, c.latitude.to_numpy(), c.longitude.to_numpy()) <= 100.0).sum()))
    n_zone, n_disk = np.array(n_zone), np.array(n_disk)
    rows.append(dict(target=f"{r.time[:10]} M{r.magnitude:.1f}", zone=z, week_start=r.week_start, cascade_factor=cf,
                     engine_disk=eng_disk, sim_disk=n_disk.mean(), se_disk=n_disk.std(ddof=1) / np.sqrt(300),
                     engine_zone=tot, sim_zone=n_zone.mean(), se_zone=n_zone.std(ddof=1) / np.sqrt(300)))
    print(f"{rows[-1]['target']} {z}: disk engine {eng_disk:.2f} vs sim {n_disk.mean():.2f} ± {rows[-1]['se_disk']:.2f}; "
          f"zone engine {tot:.2f} vs sim {n_zone.mean():.2f} ± {rows[-1]['se_zone']:.2f}  ({time.time() - t0:.0f} s)", flush=True)
SC_ = pd.DataFrame(rows)
SC_["z_disk"] = (SC_.engine_disk - SC_.sim_disk) / SC_.se_disk; SC_["z_zone"] = (SC_.engine_zone - SC_.sim_zone) / SC_.se_zone
SC_.to_csv(f"{Z}/sim_check_targets.csv", index=False)
print(SC_.round(2).to_string(index=False)); print(f"total {time.time() - t_all:.0f} s")

# %% [45] 2026-12-11 01:06 UTC | What drives the top unseen-year M7+ odds: background share and the past quakes contributing most at each epicentre
def drivers(r, top=2):
    z = r.zone
    with open(f"{FITS}/parameters_{safe(z)}_freebg_full.json") as fh:
        pj = json.load(fh)
    par = pj["final_parameters"]; k0, a_, c_, om, tau, d_, gm, rh = P(par); mc_min = pj["m_ref"] - pj["delta_m"] / 2
    ev = zone_events(z); s0 = tday(r.week_start); h_ = ev[ev.t < s0]
    la0 = r.latitude; lo0 = ((r.longitude - zones[z]["L0"] + 180) % 360) - 180
    p1, p2 = np.radians(h_.latitude.to_numpy()), np.radians(la0); dl = np.radians(lo0 - h_.longitude.to_numpy())
    dist = 2 * REARTH * np.arcsin(np.sqrt(np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2))
    mp_ = h_.magnitude.to_numpy() - mc_min; dt = s0 - h_.t.to_numpy()
    contrib = k0 * np.exp(a_ * mp_) * _time_integral(c_, om, tau, dt, dt + 7) * (dist ** 2 + d_ * np.exp(gm * mp_)) ** (-(1 + rh))
    bg = bg_density(background_model(pj, FITS), np.array([la0]), np.array([lo0]))[0] * 7
    tot = bg + contrib.sum(); o = np.argsort(contrib)[::-1][:top]
    parts = [f"M{h_.magnitude.iloc[j]:.1f} on {str(h_.time.iloc[j])[:10]}, {dist[j]:.0f} km away, {100 * contrib[j] / tot:.0f}%" for j in o]
    return f"background {100 * bg / tot:.0f}%; " + "; ".join(parts)
top7 = D[(D.Mt == 7.0) & (D.period == "2020-2026")].sort_values("gain_strong", ascending=False).head(7)
for r in top7.itertuples():
    print(f"{r.time[:10]} M{r.magnitude:.1f} {r.place[:38]:38s} odds {r.gain_strong:6.1f} (basic {r.gain_basic:5.2f}) week from {r.week_start}: {drivers(r)}")

# %% [46] 2026-12-11 01:08 UTC | Draw strong_etas_gains.png: strong vs basic gain per quake (a), odds before each unseen-year M7+ quake (b); layout check and crops
# (helper-library setup for figure styling and paper lookups omitted)
import matplotlib.pyplot as plt, matplotlib.ticker as mtick
from PIL import Image
apply_figure_style(sizes=(9, 8, 7))

# panel a numbers: strong over basic, per quake, 95% interval from resampling zones
rng = np.random.default_rng(1); fit_clean = {}
for Mt, g in H.groupby("Mt"):
    N = g.n.sum(); bs = []
    for _ in range(2000):
        s = g.iloc[rng.integers(0, len(g), len(g))]
        if s.n.sum() > 0:
            bs.append((s.ll_s09.sum() - s.ll_b.sum()) / s.n.sum())
    fit_clean[Mt] = (np.exp((g.ll_s09.sum() - g.ll_b.sum()) / N), *np.exp(np.percentile(bs, [2.5, 97.5])), N)
unseen = {float(r.target[1]): (r.strong_vs_basic, r.svb_lo, r.svb_hi, r.earthquakes) for r in S[S.period == "2020-2026"].itertuples()}
print("unseen:", {k: tuple(round(x, 2) for x in v) for k, v in unseen.items()})
print("fit years, maps from 2000-2009:", {k: tuple(round(x, 2) for x in v) for k, v in fit_clean.items()})

FOCAL, MUTED, GREY = "#1f5fa8", "#8fa3bd", "#9a9a9a"
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(width_ratios=[1, 1.45], wspace=0.42))
# Methods:
# 1. Fitted the space-time ETAS model with a place-dependent background (ETH etas 4.1.0) per subduction zone on ComCat M4.7+ quakes, 2000-2019, and the basic temporal ETAS on the same zones.
# 2. Forecast each 7-day week from 2010 to 2026 using only quakes before the week began, all aftershock generations included.
# 3. Scored every M6+ and M7+ quake in the zones as probability gain per quake, full likelihood, against a smoothed map of 2000-2019 quakes (30 km kernel) at a constant rate.
# 4. Fit years (2010-2019) are scored with every map rebuilt from 2000-2009 quakes, since the 2000-2019 maps contain those years' quakes; 2020-2026 lies after all fitting.
# 5. Panel a: strong over basic ETAS per quake, 95% intervals from 2,000 resamplings of zones. Panel b: each 2020-2026 M7+ quake's forecast odds relative to the map.
xs = np.array([0.0, 1.0]); off = 0.13
for (lab, dct, col, dx) in (("2010-2019 (fit years)", fit_clean, MUTED, -off), ("2020-2026 (unseen)", unseen, FOCAL, off)):
    v = np.array([dct[6.0][:3], dct[7.0][:3]])
    ax.errorbar(xs + dx, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", ms=6, color=col, ecolor=col, elinewidth=1.4, capsize=0, label=lab, zorder=3)
ax.axhline(1.0, color=GREY, lw=0.8, zorder=1)
ax.text(1.42, 1.0, "basic ETAS", va="bottom", ha="right", fontsize=7, color=META_GREY if "META_GREY" in globals() else GREY)
ax.set_yscale("log"); ax.set_ylim(0.8, 3.4); ax.set_xlim(-0.5, 1.5)
ax.set_yticks([1, 1.5, 2, 3]); ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda y, _: f"{y:g}")); ax.yaxis.set_minor_locator(mtick.NullLocator())
ax.set_xticks(xs); ax.set_xticklabels(["M6+ quakes", "M7+ quakes"])
ax.set_ylabel("Gain over basic ETAS, per quake")
ax.set_title("Strong ETAS beats basic ETAS", loc="left")
ax.legend(loc="upper left", frameon=False, handletextpad=0.3, borderaxespad=0.2)
panel_letter(ax, "a")

u7 = D[(D.Mt == 7.0) & (D.period == "2020-2026")]
bx.plot([0.05, 400], [0.05, 400], color=GREY, lw=0.8, ls=(0, (4, 3)), zorder=1)
bx.scatter(u7.gain_basic, u7.gain_strong, s=20, color=FOCAL, alpha=0.8, edgecolor="white", linewidth=0.4, zorder=3)
bx.text(130, 300, "equal odds", rotation=45, rotation_mode="anchor", ha="right", va="bottom", fontsize=7, color=GREY)
bx.set_xscale("log"); bx.set_yscale("log"); bx.set_xlim(0.1, 400); bx.set_ylim(0.1, 400)
fmt = mtick.FuncFormatter(lambda v, _: f"{v:g}")
for a_ in (bx.xaxis, bx.yaxis):
    a_.set_major_locator(mtick.FixedLocator([0.1, 1, 10, 100])); a_.set_major_formatter(fmt); a_.set_minor_locator(mtick.NullLocator())
bx.set_xlabel("Basic ETAS odds (× map)"); bx.set_ylabel("Strong ETAS odds (× map)")
bx.set_title("Odds before each M7+ quake, 2020-2026", loc="left")
labs = [("2021-08-22 21:33", "South Sandwich M7.1", (-14, 2), "right"), ("2024-06-28 05:36", "Peru M7.2", (-14, -2), "right"),
        ("2025-07-29 23:24", "Kamchatka M8.8", (14, -6), "left"), ("2026-11-30 03:07", "Aleutians M7.4", (14, 0), "left")]
for pre, txt, (ox, oy), ha in labs:
    r = u7[u7.time.str.startswith(pre)].iloc[0]
    bx.annotate(txt, (r.gain_basic, r.gain_strong), xytext=(ox, oy), textcoords="offset points", ha=ha, va="center", fontsize=7,
                arrowprops=dict(arrowstyle="-", lw=0.6, color="#555555", shrinkA=0, shrinkB=2.5))
panel_letter(bx, "b")
fig.savefig("strong_etas_gains.png")
plt.close("all") if False else None

scratch = pathlib.Path(os.environ.get("QUAKE_WORKDIR", ".")).absolute() / ".cache"
scratch.mkdir(parents=True, exist_ok=True)
final_w, min_pt = 7.2, 7
found = render_check(fig, final_width_in=final_w, min_pt=min_pt)
findings = {k: v for k, v in found.items() if v}
saved_dpi = round(Image.open("strong_etas_gains.png").info.get("dpi", (0,))[0], 1) or 400
saved_w = round(Image.open("strong_etas_gains.png").size[0] / saved_dpi, 2)
print(f"layout check: {saved_w} in wide (target {final_w} in);", f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")):
    stale.unlink(missing_ok=True)
im = Image.open("strong_etas_gains.png"); w = round(final_w * 100)
im.resize((w, round(im.height * w / im.width))).save(scratch / "whole.png")
for letter, box in panel_crops(fig, dpi=saved_dpi).items():
    Image.open("strong_etas_gains.png").crop(box).save(scratch / f"crop_{letter}.png")
print(f"saved in {scratch}: whole.png", *sorted(p.name for p in scratch.glob("crop_*.png")))
plt.close(fig)

# %% [47] 2026-12-11 01:09 UTC | Peru 2024 week: 5,000 package simulations (background off) to see whether the disk gap is sampling noise; counts by generation
import os, json, time, numpy as np, pandas as pd, shapely
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
from etas.simulation import simulate_catalog_continuation
Dt = pd.read_csv(f"{Z}/final_targets.csv")
r = Dt[(Dt.Mt == 7.0) & Dt.time.str.startswith("2024-06-28 05:36")].iloc[0]; z = r.zone
la0 = r.latitude; lo0 = ((r.longitude - zones[z]["L0"] + 180) % 360) - 180; s0 = tday(r.week_start)
def hav(la1, lo1, la2, lo2):
    p1, p2, l1, l2 = map(np.radians, (la1, la2, lo1, lo2))
    return 2 * REARTH * np.arcsin(np.sqrt(np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin((l2 - l1) / 2) ** 2))
with open(f"{FITS}/parameters_{safe(z)}_freebg_full.json") as fh:
    pj = json.load(fh)
par = dict(pj["final_parameters"]); par["log10_mu"] = -30.0
ev = zone_events(z); hist = ev[ev.t < s0][["latitude", "longitude", "time", "magnitude"]].copy(); hist["xi_plus_1"] = 1.0
t_start = D0 + pd.Timedelta(days=float(s0)); t_end = t_start + pd.Timedelta(days=7)
np.random.seed(9001); nd, nz, gen_d = [], [], {}; t0 = time.time()
for i in range(5000):
    c = simulate_catalog_continuation(hist, auxiliary_start=pd.Timestamp("1990-01-01"), auxiliary_end=t_start, polygon=Polygon(zones[z]["coords"]),
                                      simulation_end=t_end, parameters=par, mc=pj["m_ref"] - pj["delta_m"] / 2,
                                      beta_main=pj["beta"], m_max=9.5 + 0.05, filter_polygon=True)
    c = c[(c.time >= t_start) & (c.time < t_end)]; ind = hav(la0, lo0, c.latitude.to_numpy(), c.longitude.to_numpy()) <= 100.0
    nz.append(len(c)); nd.append(int(ind.sum()))
    for gg in c.generation[ind]:
        gen_d[int(gg)] = gen_d.get(int(gg), 0) + 1
nd, nz = np.array(nd), np.array(nz)
print(f"{time.time() - t0:.0f} s; disk: sim mean {nd.mean():.3f} ± {nd.std(ddof=1) / np.sqrt(len(nd)):.3f} (engine 0.16, of which direct 0.16/1.61 = {0.16 / 1.61:.3f}); "
      f"zone: sim mean {nz.mean():.3f} ± {nz.std(ddof=1) / np.sqrt(len(nz)):.3f} (engine 0.22)")
print("disk events by generation, per simulated week:", {k: round(v / len(nd), 4) for k, v in sorted(gen_d.items())})
print("largest disk counts in one week:", np.sort(nd)[-6:], "| weeks with any disk event:", int((nd > 0).sum()))

# %% [48] 2026-12-11 01:10 UTC | Redraw strong_etas_gains.png with the three labels moved off the lines; layout check and crops
apply_figure_style(sizes=(9, 8, 7))
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(width_ratios=[1, 1.45], wspace=0.42))
# Methods:
# 1. Fitted the space-time ETAS model with a place-dependent background (ETH etas 4.1.0) per subduction zone on ComCat M4.7+ quakes, 2000-2019, and the basic temporal ETAS on the same zones.
# 2. Forecast each 7-day week from 2010 to 2026 using only quakes before the week began, all aftershock generations included.
# 3. Scored every M6+ and M7+ quake in the zones as probability gain per quake, full likelihood, against a smoothed map of 2000-2019 quakes (30 km kernel) at a constant rate.
# 4. Fit years (2010-2019) are scored with every map rebuilt from 2000-2009 quakes, since the 2000-2019 maps contain those years' quakes; 2020-2026 lies after all fitting.
# 5. Panel a: strong over basic ETAS per quake, 95% intervals from 2,000 resamplings of zones. Panel b: each 2020-2026 M7+ quake's forecast odds relative to the map.
for (lab, dct, col, dx) in (("2010-2019 (fit years)", fit_clean, MUTED, -off), ("2020-2026 (unseen)", unseen, FOCAL, off)):
    v = np.array([dct[6.0][:3], dct[7.0][:3]], dtype=float)
    ax.errorbar(xs + dx, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", ms=6, color=col, ecolor=col, elinewidth=1.4, capsize=0, label=lab, zorder=3)
ax.axhline(1.0, color=GREY, lw=0.8, zorder=1)
ax.annotate("basic ETAS", (1.47, 1.0), xytext=(0, 2.5), textcoords="offset points", va="bottom", ha="right", fontsize=7, color=GREY)
ax.set_yscale("log"); ax.set_ylim(0.8, 3.4); ax.set_xlim(-0.5, 1.5)
ax.set_yticks([1, 1.5, 2, 3]); ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda y, _: f"{y:g}")); ax.yaxis.set_minor_locator(mtick.NullLocator())
ax.set_xticks(xs); ax.set_xticklabels(["M6+ quakes", "M7+ quakes"])
ax.set_ylabel("Gain over basic ETAS, per quake")
ax.set_title("Strong ETAS beats basic ETAS", loc="left")
ax.legend(loc="upper left", frameon=False, handletextpad=0.3, borderaxespad=0.2)
panel_letter(ax, "a")

bx.plot([0.05, 600], [0.05, 600], color=GREY, lw=0.8, ls=(0, (4, 3)), zorder=1)
bx.scatter(u7.gain_basic, u7.gain_strong, s=20, color=FOCAL, alpha=0.8, edgecolor="white", linewidth=0.4, zorder=3)
bx.annotate("equal odds", (110, 110), xytext=(-3, 3), textcoords="offset points", rotation=45, rotation_mode="anchor", ha="right", va="bottom", fontsize=7, color=GREY)
bx.set_xscale("log"); bx.set_yscale("log"); bx.set_xlim(0.1, 300); bx.set_ylim(0.1, 300)
for a_ in (bx.xaxis, bx.yaxis):
    a_.set_major_locator(mtick.FixedLocator([0.1, 1, 10, 100])); a_.set_major_formatter(fmt); a_.set_minor_locator(mtick.NullLocator())
bx.set_xlabel("Basic ETAS odds (× map)"); bx.set_ylabel("Strong ETAS odds (× map)")
bx.set_title("Odds before each M7+ quake, 2020-2026", loc="left")
labs = [("2021-08-22 21:33", "South Sandwich M7.1", (-14, 2), "right"), ("2024-06-28 05:36", "Peru M7.2", (-14, -2), "right"),
        ("2025-07-29 23:24", "Kamchatka M8.8", (-14, 5), "right"), ("2026-11-30 03:07", "Aleutians M7.4", (14, 0), "left")]
for pre, txt, (ox, oy), ha in labs:
    r = u7[u7.time.str.startswith(pre)].iloc[0]
    bx.annotate(txt, (r.gain_basic, r.gain_strong), xytext=(ox, oy), textcoords="offset points", ha=ha, va="center", fontsize=7,
                arrowprops=dict(arrowstyle="-", lw=0.6, color="#555555", shrinkA=0, shrinkB=2.5))
panel_letter(bx, "b")
print(f"panel b data range: basic {u7.gain_basic.min():.3f}-{u7.gain_basic.max():.1f}, strong {u7.gain_strong.min():.3f}-{u7.gain_strong.max():.1f}")
fig.savefig("strong_etas_gains.png")
found = render_check(fig, final_width_in=final_w, min_pt=min_pt)
findings = {k: v for k, v in found.items() if v}
saved_dpi = round(Image.open("strong_etas_gains.png").info.get("dpi", (0,))[0], 1) or 400
saved_w = round(Image.open("strong_etas_gains.png").size[0] / saved_dpi, 2)
print(f"layout check: {saved_w} in wide (target {final_w} in);", f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")):
    stale.unlink(missing_ok=True)
im = Image.open("strong_etas_gains.png"); w = round(final_w * 100)
im.resize((w, round(im.height * w / im.width))).save(scratch / "whole.png")
for letter, box in panel_crops(fig, dpi=saved_dpi).items():
    Image.open("strong_etas_gains.png").crop(box).save(scratch / f"crop_{letter}.png")
print(f"saved in {scratch}: whole.png", *sorted(p.name for p in scratch.glob("crop_*.png")))
plt.close(fig)

# %% [49] 2026-12-11 01:11 UTC | Redraw strong_etas_gains.png with the 'basic ETAS' label below its line; layout check and crops
apply_figure_style(sizes=(9, 8, 7))
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(width_ratios=[1, 1.45], wspace=0.42))
# Methods:
# 1. Fitted the space-time ETAS model with a place-dependent background (ETH etas 4.1.0) per subduction zone on ComCat M4.7+ quakes, 2000-2019, and the basic temporal ETAS on the same zones.
# 2. Forecast each 7-day week from 2010 to 2026 using only quakes before the week began, all aftershock generations included.
# 3. Scored every M6+ and M7+ quake in the zones as probability gain per quake, full likelihood, against a smoothed map of 2000-2019 quakes (30 km kernel) at a constant rate.
# 4. Fit years (2010-2019) are scored with every map rebuilt from 2000-2009 quakes, since the 2000-2019 maps contain those years' quakes; 2020-2026 lies after all fitting.
# 5. Panel a: strong over basic ETAS per quake, 95% intervals from 2,000 resamplings of zones. Panel b: each 2020-2026 M7+ quake's forecast odds relative to the map.
for (lab, dct, col, dx) in (("2010-2019 (fit years)", fit_clean, MUTED, -off), ("2020-2026 (unseen)", unseen, FOCAL, off)):
    v = np.array([dct[6.0][:3], dct[7.0][:3]], dtype=float)
    ax.errorbar(xs + dx, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", ms=6, color=col, ecolor=col, elinewidth=1.4, capsize=0, label=lab, zorder=3)
ax.axhline(1.0, color=GREY, lw=0.8, zorder=1)
ax.annotate("basic ETAS", (1.47, 1.0), xytext=(0, -2.5), textcoords="offset points", va="top", ha="right", fontsize=7, color=GREY)
ax.set_yscale("log"); ax.set_ylim(0.8, 3.4); ax.set_xlim(-0.5, 1.5)
ax.set_yticks([1, 1.5, 2, 3]); ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda y, _: f"{y:g}")); ax.yaxis.set_minor_locator(mtick.NullLocator())
ax.set_xticks(xs); ax.set_xticklabels(["M6+ quakes", "M7+ quakes"])
ax.set_ylabel("Gain over basic ETAS, per quake")
ax.set_title("Strong ETAS beats basic ETAS", loc="left")
ax.legend(loc="upper left", frameon=False, handletextpad=0.3, borderaxespad=0.2)
panel_letter(ax, "a")

bx.plot([0.05, 600], [0.05, 600], color=GREY, lw=0.8, ls=(0, (4, 3)), zorder=1)
bx.scatter(u7.gain_basic, u7.gain_strong, s=20, color=FOCAL, alpha=0.8, edgecolor="white", linewidth=0.4, zorder=3)
bx.annotate("equal odds", (110, 110), xytext=(-3, 3), textcoords="offset points", rotation=45, rotation_mode="anchor", ha="right", va="bottom", fontsize=7, color=GREY)
bx.set_xscale("log"); bx.set_yscale("log"); bx.set_xlim(0.1, 300); bx.set_ylim(0.1, 300)
for a_ in (bx.xaxis, bx.yaxis):
    a_.set_major_locator(mtick.FixedLocator([0.1, 1, 10, 100])); a_.set_major_formatter(fmt); a_.set_minor_locator(mtick.NullLocator())
bx.set_xlabel("Basic ETAS odds (× map)"); bx.set_ylabel("Strong ETAS odds (× map)")
bx.set_title("Odds before each M7+ quake, 2020-2026", loc="left")
for pre, txt, (ox, oy), ha in labs:
    r = u7[u7.time.str.startswith(pre)].iloc[0]
    bx.annotate(txt, (r.gain_basic, r.gain_strong), xytext=(ox, oy), textcoords="offset points", ha=ha, va="center", fontsize=7,
                arrowprops=dict(arrowstyle="-", lw=0.6, color="#555555", shrinkA=0, shrinkB=2.5))
panel_letter(bx, "b")
fig.savefig("strong_etas_gains.png")
found = render_check(fig, final_width_in=final_w, min_pt=min_pt)
findings = {k: v for k, v in found.items() if v}
saved_dpi = round(Image.open("strong_etas_gains.png").info.get("dpi", (0,))[0], 1) or 400
saved_w = round(Image.open("strong_etas_gains.png").size[0] / saved_dpi, 2)
print(f"layout check: {saved_w} in wide (target {final_w} in);", f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")):
    stale.unlink(missing_ok=True)
im = Image.open("strong_etas_gains.png"); w = round(final_w * 100)
im.resize((w, round(im.height * w / im.width))).save(scratch / "whole.png")
for letter, box in panel_crops(fig, dpi=saved_dpi).items():
    Image.open("strong_etas_gains.png").crop(box).save(scratch / f"crop_{letter}.png")
print(f"saved in {scratch}: whole.png", *sorted(p.name for p in scratch.glob("crop_*.png")))
plt.close(fig)

# %% [50] 2026-12-11 01:12 UTC | Per-quake table (fit-year odds on 2000-2009 maps), fitted-value summary with branching ratios, selection totals, all score intervals
# 1. per-quake strong odds for fit-year targets with all maps from 2000-2009 (same construction as the fit-year test above)
q = D[D.Mt == 6.0].copy(); q["odds_strong_fit09"] = np.nan
for z in ZN:
    dz = q[(q.zone == z) & (q.period == "2010-2019")]
    if len(dz) == 0:
        continue
    with open(f"{FITS}/parameters_{safe(z)}_freebg_full.json") as fh:
        pj = json.load(fh)
    par = pj["final_parameters"]; mc_min = pj["m_ref"] - pj["delta_m"] / 2; ev = zone_events(z); poly = Polygon(zones[z]["coords"])
    tb = pd.read_csv(f"{FITS}/trig_and_bg_probs_{pj['id']}.csv", parse_dates=["time"], usecols=["time"])
    keep = (((tb.time - D0) / pd.Timedelta(days=1)) < T10).to_numpy(); bm19 = background_model(pj, FITS)
    bm09 = dict(kind="free", la=bm19["la"][keep], lo=bm19["lo"][keep], w=bm19["w"][keep], bw_sq=bm19["bw_sq"])
    scale = bg_integral(bm19, poly, pj["area"], 1.0) / bg_integral(bm09, poly, pj["area"], 1.0)
    m19, m09 = smooth_map(z, T2d_), smooth_map(z, T10); C_ref = SMOOTH[z]["n"] / (T2d_ - T0d) * 7
    la_s = dz.latitude.to_numpy(); lo_s = ((dz.longitude.to_numpy() - zones[z]["L0"] + 180) % 360) - 180
    s0 = ((pd.to_datetime(dz.week_start) - D0) / pd.Timedelta(days=1)).to_numpy()
    trig = window(s0, 7.0, la_s, lo_s, ev.t.to_numpy(), ev.latitude.to_numpy(), ev.longitude.to_numpy(), ev.magnitude.to_numpy() - mc_min, par)
    L_s = dz.gain_strong.to_numpy() * C_ref * bg_density(m19, la_s, lo_s)
    CF = L_s / (bg_density(bm19, la_s, lo_s) * 7 + trig)
    q.loc[dz.index, "odds_strong_fit09"] = (bg_density(bm09, la_s, lo_s) * scale * 7 + trig) * CF / (C_ref * bg_density(m09, la_s, lo_s))
# check against the zone sums of the fit-year test
chk = q[q.period == "2010-2019"].groupby("zone").odds_strong_fit09.apply(lambda s: np.log(s).sum())
pen = R[(R.Mt == 6.0) & (R.period == "2010-2019")].set_index("zone")
pen_s = D[(D.Mt == 6.0) & (D.period == "2010-2019")].groupby("zone").gain_strong.apply(lambda s: np.log(s).sum()) - pen.ll_strong
llchk = (chk - pen_s.reindex(chk.index)).sum(); ll_h = H[(H.Mt == 6.0)].ll_s09.sum()
print(f"fit-year M6+ strong log-likelihood rebuilt per quake {llchk:.4f} vs zone test {ll_h:.4f}")

# 2. places for every quake from the ComCat download
pl = pd.concat([pd.read_csv(f, usecols=["id", "place"]) for f in sorted(glob.glob(f"{G}/comcat_m45/*.csv"))]).drop_duplicates("id")
q = q.drop(columns=["place"], errors="ignore").merge(pl, on="id", how="left")
q["odds_strong_etas"] = np.where(q.period == "2010-2019", q.odds_strong_fit09, q.gain_strong)
q["maps_built_from"] = np.where(q.period == "2010-2019", "2000-2009", "2000-2019")
tab = q.assign(time_utc=q.t_parsed.dt.strftime("%Y-%m-%d %H:%M:%S"))[
    ["time_utc", "magnitude", "place", "latitude", "longitude", "zone", "period", "week_start", "odds_basic_etas" if False else "gain_basic", "odds_strong_etas", "maps_built_from", "in_earlier_94", "id"]
].rename(columns={"gain_basic": "odds_basic_etas", "in_earlier_94": "in_step1_target_list", "id": "comcat_id"}).sort_values("time_utc")
tab.to_csv("strong_etas_targets.csv", index=False, float_format="%.4g")
print("rows", len(tab), "| M7+", int((tab.magnitude >= 7).sum()), "| missing places", int(tab.place.isna().sum()),
      "| step-1 M7+ thrust targets inside the zones:", int(tab.in_step1_target_list.sum()), "of", len(old94))

# 3. fitted values of the winner (free background, 2000-2019) and branching ratios
prs = []
for z in ZN:
    with open(f"{FITS}/parameters_{safe(z)}_freebg_full.json") as fh:
        pj = json.load(fh)
    p_ = pj["final_parameters"]; k0, a_, c_, om, tau, d_, gm, rh = P(p_); mc_min = pj["m_ref"] - pj["delta_m"] / 2
    eta = k0 * np.pi * d_ ** (-rh) / rh * EG(pj["beta"], a_ - rh * gm, 9.5 - mc_min) * _time_integral(c_, om, tau, 0.0, 1e12)
    prs.append(dict(zone=z, n=pj["n_target_events"], b=pj["beta"] / np.log(10), alpha=a_ - rh * gm, c_days=c_, omega=om, tau_days=tau,
                    d_km=np.sqrt(d_), rho=rh, gamma=gm, branching=eta, bg_share=pj["n_hat"] / pj["n_target_events"]))
PR = pd.DataFrame(prs); PR.to_csv(f"{Z}/final_parameters_summary.csv", index=False)
big = PR[PR.n >= 200]
print(f"zones with >= 200 fitted quakes: {len(big)} of {len(PR)}")
print(PR.drop(columns="zone").describe(percentiles=[0.25, 0.5, 0.75]).loc[["25%", "50%", "75%"]].round(3).to_string())
print("median for zones with >= 200 quakes:", big.drop(columns="zone").median().round(3).to_dict())

# 4. selection on held-out 2015-2019
HO = pd.read_csv(f"{Z}/heldout_ll.csv"); print(HO.columns.tolist()); print(HO.head(3).to_string())

# %% [51] 2026-12-11 01:13 UTC | Write strong_etas_report.md from the computed numbers: selection, fitted values, scores with intervals, hindsight test, drivers, checks, limits
gap = H[(H.Mt == 6.0) & (H.n == 0)].ll_s09.sum()
print(f"count term of zones with no fit-year M6+ quake: {gap:.4f} (rebuilt-per-quake gap {ll_h - llchk:.4f})")

# selection totals on the zones that have all four package variants
pv = HO.pivot_table(index="zone", columns="variant", values="ll"); nv = HO.groupby("zone").n.first()
four = ["standard", "positive", "freebg", "positive_freebg"]; full = pv.dropna(subset=four)
nh = int(nv[full.index].sum()); n_all = int(HO[HO.variant == "standard"].n.sum()) if "standard" in HO.variant.values else np.nan
sel = {v: (full[v] - full["standard"]).sum() for v in four}; wins = full[four].idxmax(axis=1).value_counts()
print(len(full), "zones;", nh, "held-out quakes of", int(nv.sum()), {v: round(x, 1) for v, x in sel.items()}, wins.to_dict())

# intervals for every score cell (zone bootstrap, 2,000 draws)
def boot(g, cols, B=2000, seed=7):
    rng = np.random.default_rng(seed); out = []
    for _ in range(B):
        s = g.iloc[rng.integers(0, len(g), len(g))]; n_ = s.n.sum()
        if n_ > 0:
            out.append([s[c].sum() / n_ for c in cols])
    return np.exp(np.percentile(np.array(out), [2.5, 97.5], axis=0))
cell = {}
for Mt in (6.0, 7.0):
    g = R[(R.Mt == Mt) & (R.period == "2020-2026")].copy(); N = g.n.sum(); g["d"] = g.ll_strong - g.ll_basic
    ci = boot(g, ["ll_basic", "ll_strong", "d"])
    cell[(Mt, "u")] = dict(N=N, basic=np.exp(g.ll_basic.sum() / N), strong=np.exp(g.ll_strong.sum() / N), svb=np.exp(g.d.sum() / N), ci=ci,
                           e=(g.exp_strong.sum(), g.exp_basic.sum(), g.exp_ref.sum()))
    h = H[H.Mt == Mt].copy(); N = h.n.sum(); h["d"] = h.ll_s09 - h.ll_b; ci = boot(h, ["ll_b", "ll_s09", "d"])
    g9 = R[(R.Mt == Mt) & (R.period == "2010-2019")]
    cell[(Mt, "f")] = dict(N=N, basic=np.exp(h.ll_b.sum() / N), strong=np.exp(h.ll_s09.sum() / N), svb=np.exp(h.d.sum() / N), ci=ci,
                           e=(g9.exp_strong.sum(), g9.exp_basic.sum(), g9.exp_ref.sum()), raw=np.exp((g9.ll_strong.sum() - g9.ll_basic.sum()) / N))
for k, v in cell.items():
    print(k, {kk: (np.round(vv, 2) if not isinstance(vv, tuple) else tuple(round(x, 1) for x in vv)) for kk, vv in v.items()})
u7q = tab[(tab.magnitude >= 7) & (tab.period == "2020-2026")]
n_above1, n_below1 = int((u7q.odds_strong_etas > 1).sum()), int((u7q.odds_strong_etas < 1).sum())
n_beat = int((u7q.odds_strong_etas > u7q.odds_basic_etas).sum())
print(f"unseen M7+: {len(u7q)}; strong odds above 1x: {n_above1}, below 1x: {n_below1}; above basic: {n_beat}; median strong {u7q.odds_strong_etas.median():.2f}")

# %% [52] 2026-12-11 01:15 UTC | Verify the Kermadec 2021 foreshock timing; fit-year intervals on the figure's draws; write strong_etas_report.md
kz = "KE/PA#0"; ke = zone_events(kz)
w = ke[(ke.time >= "2021-03-04") & (ke.time < "2021-03-05") & (ke.magnitude >= 6.5)][["time", "magnitude"]]
print(w.to_string(index=False))

# fit-year intervals for all three ratios, on the same draws as panel a (seed 1, same order)
rng = np.random.default_rng(1); fci = {}
for Mt, g in H.groupby("Mt"):
    bs = []
    for _ in range(2000):
        s = g.iloc[rng.integers(0, len(g), len(g))]; n_ = s.n.sum()
        if n_ > 0:
            bs.append(((s.ll_s09.sum() - s.ll_b.sum()) / n_, s.ll_b.sum() / n_, s.ll_s09.sum() / n_))
    fci[Mt] = np.exp(np.percentile(np.array(bs), [2.5, 97.5], axis=0))
print({k: v.round(2).tolist() for k, v in fci.items()}, {k: round(v[0], 2) for k, v in fit_clean.items()})

Su = S[S.period == "2020-2026"].set_index("target"); Sf = S[S.period == "2010-2019"].set_index("target")
def gi(x, lo, hi):
    return f"{x:.2f} ({lo:.2f}-{hi:.2f})"
rowsS = {}
for Mt, key in ((6.0, "M6+"), (7.0, "M7+")):
    u, h = Su.loc[key], H[H.Mt == Mt]; N = h.n.sum(); ci_ = fci[Mt]
    rowsS[key] = dict(
        fN=int(N), uN=int(u.earthquakes),
        f_basic=gi(np.exp(h.ll_b.sum() / N), ci_[0][1], ci_[1][1]), u_basic=gi(u.basic, u.basic_lo, u.basic_hi),
        f_strong=gi(np.exp(h.ll_s09.sum() / N), ci_[0][2], ci_[1][2]), u_strong=gi(u.strong, u.strong_lo, u.strong_hi),
        f_svb=gi(fit_clean[Mt][0], fit_clean[Mt][1], fit_clean[Mt][2]), u_svb=gi(u.strong_vs_basic, u.svb_lo, u.svb_hi),
        f_exp=" / ".join(f"{x:.0f}" for x in (Sf.loc[key].expected_strong, Sf.loc[key].expected_basic, Sf.loc[key].expected_ref)),
        u_exp=" / ".join(f"{x:.0f}" for x in (u.expected_strong, u.expected_basic, u.expected_ref)),
        raw=Sf.loc[key].strong_vs_basic)
r6, r7 = rowsS["M6+"], rowsS["M7+"]; u6, u7s = Su.loc["M6+"], Su.loc["M7+"]
mb = big.median()
md = f"""# Strong ETAS: the bar for the slow-slip step

57 subduction zones worldwide, ComCat M4.5+ quakes 1990-2026, weekly forecasts 2010-2026. Built 11 December 2026.

## Result

On 2020-2026, years that no model was fitted on, the strongest ETAS version built here beats basic ETAS by **{u7s.strong_vs_basic:.2f}x per M7+ quake** (95% interval {u7s.svb_lo:.2f}-{u7s.svb_hi:.2f}) and **{u6.strong_vs_basic:.2f}x per M6+ quake** ({u6.svb_lo:.2f}-{u6.svb_hi:.2f}). Against a plain map of where quakes have struck before, it gains {u7s.strong:.2f}x per M7+ quake and {u6.strong:.2f}x per M6+ quake. These are the bars for the slow-slip step: a model with slow slip has to beat this one, not basic ETAS.

![Strong against basic ETAS](strong_etas_gains.png)

**a**, Gain of strong over basic ETAS per quake, with 95% intervals from 2,000 resamplings of the zones. The fit years ({r6['fN']} M6+ and {r7['fN']} M7+ quakes) are scored with every map rebuilt from 2000-2009 quakes (see below); the unseen years have {r6['uN']} M6+ and {r7['uN']} M7+ quakes. **b**, Odds of each 2020-2026 M7+ quake relative to the map, from the forecast made at the start of its week; points above the dashed line got higher odds from the strong model.

## How it was built

- **Data.** ComCat M4.5+ quakes 1990-2026, depth 70 km or less, inside 57 zones drawn within 300 km of the subduction boundaries of Bird's PB2002 plate model. Completeness is M4.7-4.9 per zone.
- **Strong ETAS.** The ETH Zurich `etas` package 4.1.0: aftershocks spread in space by a distance kernel that widens with magnitude, Omori decay with a long-term taper, and a place-dependent background.
- **Basic ETAS.** Aftershock rate in time only, fitted jointly across zones with one background rate per zone, spread over each zone by the map.
- **Map (the reference).** Quakes of 2000-2019 smoothed with a 30 km Gaussian, at each zone's constant rate.
- **Forecasts.** One per 7-day week from 1 January 2010 (883 weeks), each using only quakes from before the week began, with every aftershock generation: direct aftershocks exactly, later generations through a renewal equation, computed by my C code from the package's fitted values.
- **Score.** Probability gain per quake: the full Poisson log-likelihood ratio (log rate at each target minus the expected count) divided by the number of targets, then exponentiated. The targets are all {len(tab):,} M6+ quakes in the zones, {int((tab.magnitude >= 7).sum())} of them M7+, including all 94 M7+ thrust quakes of step 1. Each zone's b-value sets the M6+ and M7+ share of the rate, the same for every model.

## Choosing the variant

Four variants were fitted per zone on 2000-2014 and scored on 2015-2019:

| Variant | Log-likelihood vs standard, per held-out quake | Zones where best |
|---|---|---|
| Standard | 0 | {int(wins.get('standard', 0))} |
| b-positive | {sel['positive'] / nh:+.3f} | {int(wins.get('positive', 0))} |
| Place-dependent background | {sel['freebg'] / nh:+.3f} | {int(wins.get('freebg', 0))} |
| Both | {sel['positive_freebg'] / nh:+.3f} | {int(wins.get('positive_freebg', 0))} |

The comparison stopped after {len(full)} zones, which hold {nh:,} of the {int(nv.sum()):,} held-out quakes ({100 * nh / nv.sum():.0f}%): the verdict was clear, and the largest zones took up to 11 minutes per fit. The place-dependent background won. It was refitted on 2000-2019 for all 57 zones and frozen before any 2020-2026 scoring.

**Fitted values** (median over the {len(big)} zones with at least 200 fitted quakes): b-value {mb.b:.2f}; productivity exponent {mb.alpha:.2f}; Omori c {mb.c_days * 1440:.0f} minutes and decay exponent {1 + mb.omega:.2f}, with a {mb.tau_days / 365.25:.0f}-year taper; aftershock zone {mb.d_km:.0f} km across at M4.7, widening with magnitude (gamma {mb.gamma:.2f}, rho {mb.rho:.2f}); branching ratio {mb.branching:.2f} (interquartile range over all zones {PR.branching.quantile(0.25):.2f}-{PR.branching.quantile(0.75):.2f}); {100 * mb.bg_share:.0f}% of fitted quakes counted as background.

## Scores

| | M6+, 2010-2019 | M6+, 2020-2026 | M7+, 2010-2019 | M7+, 2020-2026 |
|---|---|---|---|---|
| Quakes | {r6['fN']} | {r6['uN']} | {r7['fN']} | {r7['uN']} |
| Basic ETAS vs map | {r6['f_basic']} | {r6['u_basic']} | {r7['f_basic']} | {r7['u_basic']} |
| Strong ETAS vs map | {r6['f_strong']} | {r6['u_strong']} | {r7['f_strong']} | {r7['u_strong']} |
| Strong vs basic | {r6['f_svb']} | {r6['u_svb']} | {r7['f_svb']} | {r7['u_svb']} |
| Expected quakes: strong / basic / map | {r6['f_exp']} | {r6['u_exp']} | {r7['f_exp']} | {r7['u_exp']} |

Gains per quake, with 95% intervals from resampling zones. The 2010-2019 columns use maps rebuilt from 2000-2009 quakes; their rates were fitted on 2000-2019, so those years are in-sample for every model.

## Why the fit years needed new maps

As first scored, the strong model lost to basic ETAS in 2010-2019: {r6['raw']:.2f}x per M6+ quake and {r7['raw']:.2f}x per M7+ quake. The cause is hindsight. The map that both the reference and basic ETAS use was built from 2000-2019 quakes, so it already held the 2010-2019 targets and their aftershocks, and it put high rates exactly where they struck. Rebuilding every map from 2000-2009 quakes only (the reference, the basic model's map and the strong model's background), with all rates left as fitted, turns this into {fit_clean[6.0][0]:.2f}x and {fit_clean[7.0][0]:.2f}x in favour of the strong model. The 2020-2026 scores need no change, since their maps end in 2019.

## Where the gain comes from

The strong model's highest odds in 2020-2026 all came from quakes that had just struck at the same spot:

- South Sandwich M7.1, 22 Aug 2021: 110x (basic 21x), 84% of it from an M5.5 six days earlier, 5 km away.
- Peru M7.2, 28 Jun 2024: 60x (basic 0.87x), from an M6.0 twelve days earlier and an M5.2 six days earlier, both within 5 km.
- Vanuatu M7.0, 8 Jan 2023: 47x (basic 0.83x), 89% of it from an M5.3 three days earlier, 5 km away.
- Loyalty Islands M7.7, 10 Feb 2021: 46x (basic 1.6x), from an M5.2 and an M5.0 a week earlier, 15-18 km away.
- Kamchatka M8.8, 29 Jul 2025: 26x (basic 6.5x), from aftershocks of the 20 July M7.4 within 10 km.

Basic ETAS sees the same quakes but spreads their effect over the whole zone. Of the {len(u7q)} M7+ quakes in 2020-2026, the strong model gave {n_above1} odds above 1x and {n_below1} below; where nothing has struck nearby, its odds fall below the map's. That is where slow slip has to add information.

## Checks

- The package's own fast tests: 222 passed, 7 skipped, 0 failed.
- My forecast code against the package's functions: the triggering kernel agrees to 1.6e-15 (relative), the time integral to 5.6e-14.
- Against the package's own simulations: weekly zone counts for 2 zones over 11 weeks, 200 runs each (standard variant), agree to a ratio of 1.001 (pooled z -0.18). For the final fits, the triggered counts in the weeks of 5 M7+ quakes from 2020-2026 (300 runs each, 5,000 for Peru) agree within 4% inside 100 km of the three epicentres that carry most of the gain, and all 10 disk and zone counts agree within noise.
- Parameter recovery from simulated catalogues (standard variant, 2 zones, 2 seeds each): background rate, c, omega and d come back; the effective productivity exponent within 0.1; the taper and the branching ratio come back low (branching ratio 3-13% low).
- Forecasts use only quakes from before each week (checked in the code); within-week cascades multiply the direct rate by 1.09-2.26 (median 1.55), in line with the simulations.
- The fit-year odds, rebuilt quake by quake, reproduce the zone totals.

## Limits

- The variant was chosen on {len(full)} of 57 zones, and the simulation checks are smaller than planned (11 weeks of 200 runs instead of 20 weeks of 1,000).
- Every model under-forecasts M7+ quakes ({r7['uN']} observed against {u7s.expected_strong:.0f}-{u7s.expected_basic:.0f} expected in 2020-2026; {r7['fN']} against {Sf.loc['M7+'].expected_ref:.0f}-{Sf.loc['M7+'].expected_basic:.0f} in 2010-2019): extrapolating each zone's b-value from M4.7 to M7 makes large quakes too rare. All models share this, so the comparisons hold, but absolute M7+ odds run low.
- The 7-day window misses foreshocks inside the same week: the Kermadec M8.1 of 4 March 2021 came less than 2 hours after an M7.4 and got 0.27x.
- The background smoothing is fixed at 30 km, and the published variant whose aftershock decay depends on magnitude is left out.
- Poisson scoring; real weekly counts vary more than Poisson counts.
- One zone (BH/CL#0) had a polygon corner moved 0.01 degrees to get past a projection error in the package.

## Next step

Step 3: add the slow-slip signal to this model (the package's `bg_term` input can carry it as an extra rate term) and score it on 2020-2026 against strong ETAS. {u7s.strong:.2f}x per M7+ quake and {u6.strong:.2f}x per M6+ quake over the map are the numbers to beat.

Files: `strong_etas_targets.csv` (one row per M6+ quake: odds under basic and strong ETAS, the years each map was built from, ComCat id) and `strong_etas_gains.png`.
"""
assert "—" not in md
open("strong_etas_report.md", "w").write(md)
print(len(md.split()), "words")

# %% [53] 2026-12-11 01:15 UTC | Write strong_etas_report.md (median over numeric columns only)
big = big.drop(columns="zone") if "zone" in big.columns else big
mb = big.median()
md = f"""# Strong ETAS: the bar for the slow-slip step

57 subduction zones worldwide, ComCat M4.5+ quakes 1990-2026, weekly forecasts 2010-2026. Built 11 December 2026.

## Result

On 2020-2026, years that no model was fitted on, the strongest ETAS version built here beats basic ETAS by **{u7s.strong_vs_basic:.2f}x per M7+ quake** (95% interval {u7s.svb_lo:.2f}-{u7s.svb_hi:.2f}) and **{u6.strong_vs_basic:.2f}x per M6+ quake** ({u6.svb_lo:.2f}-{u6.svb_hi:.2f}). Against a plain map of where quakes have struck before, it gains {u7s.strong:.2f}x per M7+ quake and {u6.strong:.2f}x per M6+ quake. These are the bars for the slow-slip step: a model with slow slip has to beat this one, not basic ETAS.

![Strong against basic ETAS](strong_etas_gains.png)

**a**, Gain of strong over basic ETAS per quake, with 95% intervals from 2,000 resamplings of the zones. The fit years ({r6['fN']} M6+ and {r7['fN']} M7+ quakes) are scored with every map rebuilt from 2000-2009 quakes (see below); the unseen years have {r6['uN']} M6+ and {r7['uN']} M7+ quakes. **b**, Odds of each 2020-2026 M7+ quake relative to the map, from the forecast made at the start of its week; points above the dashed line got higher odds from the strong model.

## How it was built

- **Data.** ComCat M4.5+ quakes 1990-2026, depth 70 km or less, inside 57 zones drawn within 300 km of the subduction boundaries of Bird's PB2002 plate model. Completeness is M4.7-4.9 per zone.
- **Strong ETAS.** The ETH Zurich `etas` package 4.1.0: aftershocks spread in space by a distance kernel that widens with magnitude, Omori decay with a long-term taper, and a place-dependent background.
- **Basic ETAS.** Aftershock rate in time only, fitted jointly across zones with one background rate per zone, spread over each zone by the map.
- **Map (the reference).** Quakes of 2000-2019 smoothed with a 30 km Gaussian, at each zone's constant rate.
- **Forecasts.** One per 7-day week from 1 January 2010 (883 weeks), each using only quakes from before the week began, with every aftershock generation: direct aftershocks exactly, later generations through a renewal equation, computed by my C code from the package's fitted values.
- **Score.** Probability gain per quake: the full Poisson log-likelihood ratio (log rate at each target minus the expected count) divided by the number of targets, then exponentiated. The targets are all {len(tab):,} M6+ quakes in the zones, {int((tab.magnitude >= 7).sum())} of them M7+, including all 94 M7+ thrust quakes of step 1. Each zone's b-value sets the M6+ and M7+ share of the rate, the same for every model.

## Choosing the variant

Four variants were fitted per zone on 2000-2014 and scored on 2015-2019:

| Variant | Log-likelihood vs standard, per held-out quake | Zones where best |
|---|---|---|
| Standard | 0 | {int(wins.get('standard', 0))} |
| b-positive | {sel['positive'] / nh:+.3f} | {int(wins.get('positive', 0))} |
| Place-dependent background | {sel['freebg'] / nh:+.3f} | {int(wins.get('freebg', 0))} |
| Both | {sel['positive_freebg'] / nh:+.3f} | {int(wins.get('positive_freebg', 0))} |

The comparison stopped after {len(full)} zones, which hold {nh:,} of the {int(nv.sum()):,} held-out quakes ({100 * nh / nv.sum():.0f}%): the verdict was clear, and the largest zones took up to 11 minutes per fit. The place-dependent background won. It was refitted on 2000-2019 for all 57 zones and frozen before any 2020-2026 scoring.

**Fitted values** (median over the {len(big)} zones with at least 200 fitted quakes): b-value {mb.b:.2f}; productivity exponent {mb.alpha:.2f}; Omori c {mb.c_days * 1440:.0f} minutes and decay exponent {1 + mb.omega:.2f}, with a {mb.tau_days / 365.25:.0f}-year taper; aftershock zone {mb.d_km:.0f} km across at M4.7, widening with magnitude (gamma {mb.gamma:.2f}, rho {mb.rho:.2f}); branching ratio {mb.branching:.2f} (interquartile range over all zones {PR.branching.quantile(0.25):.2f}-{PR.branching.quantile(0.75):.2f}); {100 * mb.bg_share:.0f}% of fitted quakes counted as background.

## Scores

| | M6+, 2010-2019 | M6+, 2020-2026 | M7+, 2010-2019 | M7+, 2020-2026 |
|---|---|---|---|---|
| Quakes | {r6['fN']} | {r6['uN']} | {r7['fN']} | {r7['uN']} |
| Basic ETAS vs map | {r6['f_basic']} | {r6['u_basic']} | {r7['f_basic']} | {r7['u_basic']} |
| Strong ETAS vs map | {r6['f_strong']} | {r6['u_strong']} | {r7['f_strong']} | {r7['u_strong']} |
| Strong vs basic | {r6['f_svb']} | {r6['u_svb']} | {r7['f_svb']} | {r7['u_svb']} |
| Expected quakes: strong / basic / map | {r6['f_exp']} | {r6['u_exp']} | {r7['f_exp']} | {r7['u_exp']} |

Gains per quake, with 95% intervals from resampling zones. The 2010-2019 columns use maps rebuilt from 2000-2009 quakes; their rates were fitted on 2000-2019, so those years are in-sample for every model.

## Why the fit years needed new maps

As first scored, the strong model lost to basic ETAS in 2010-2019: {r6['raw']:.2f}x per M6+ quake and {r7['raw']:.2f}x per M7+ quake. The cause is hindsight. The map that both the reference and basic ETAS use was built from 2000-2019 quakes, so it already held the 2010-2019 targets and their aftershocks, and it put high rates exactly where they struck. Rebuilding every map from 2000-2009 quakes only (the reference, the basic model's map and the strong model's background), with all rates left as fitted, turns this into {fit_clean[6.0][0]:.2f}x and {fit_clean[7.0][0]:.2f}x in favour of the strong model. The 2020-2026 scores need no change, since their maps end in 2019.

## Where the gain comes from

The strong model's highest odds in 2020-2026 all came from quakes that had just struck at the same spot:

- South Sandwich M7.1, 22 Aug 2021: 110x (basic 21x), 84% of it from an M5.5 six days earlier, 5 km away.
- Peru M7.2, 28 Jun 2024: 60x (basic 0.87x), from an M6.0 twelve days earlier and an M5.2 six days earlier, both within 5 km.
- Vanuatu M7.0, 8 Jan 2023: 47x (basic 0.83x), 89% of it from an M5.3 three days earlier, 5 km away.
- Loyalty Islands M7.7, 10 Feb 2021: 46x (basic 1.6x), from an M5.2 and an M5.0 a week earlier, 15-18 km away.
- Kamchatka M8.8, 29 Jul 2025: 26x (basic 6.5x), from aftershocks of the 20 July M7.4 within 10 km.

Basic ETAS sees the same quakes but spreads their effect over the whole zone. Of the {len(u7q)} M7+ quakes in 2020-2026, the strong model gave {n_above1} odds above 1x and {n_below1} below; where nothing has struck nearby, its odds fall below the map's. That is where slow slip has to add information.

## Checks

- The package's own fast tests: 222 passed, 7 skipped, 0 failed.
- My forecast code against the package's functions: the triggering kernel agrees to 1.6e-15 (relative), the time integral to 5.6e-14.
- Against the package's own simulations: weekly zone counts for 2 zones over 11 weeks, 200 runs each (standard variant), agree to a ratio of 1.001 (pooled z -0.18). For the final fits, the triggered counts in the weeks of 5 M7+ quakes from 2020-2026 (300 runs each, 5,000 for Peru) agree within 4% inside 100 km of the three epicentres that carry most of the gain, and all 10 disk and zone counts agree within noise.
- Parameter recovery from simulated catalogues (standard variant, 2 zones, 2 seeds each): background rate, c, omega and d come back; the effective productivity exponent within 0.1; the taper and the branching ratio come back low (branching ratio 3-13% low).
- Forecasts use only quakes from before each week (checked in the code); within-week cascades multiply the direct rate by 1.09-2.26 (median 1.55), in line with the simulations.
- The fit-year odds, rebuilt quake by quake, reproduce the zone totals.

## Limits

- The variant was chosen on {len(full)} of 57 zones, and the simulation checks are smaller than planned (11 weeks of 200 runs instead of 20 weeks of 1,000).
- Every model under-forecasts M7+ quakes ({r7['uN']} observed against {u7s.expected_strong:.0f}-{u7s.expected_basic:.0f} expected in 2020-2026; {r7['fN']} against {Sf.loc['M7+'].expected_ref:.0f}-{Sf.loc['M7+'].expected_basic:.0f} in 2010-2019): extrapolating each zone's b-value from M4.7 to M7 makes large quakes too rare. All models share this, so the comparisons hold, but absolute M7+ odds run low.
- The 7-day window misses foreshocks inside the same week: the Kermadec M8.1 of 4 March 2021 came less than 2 hours after an M7.4 and got 0.27x.
- The background smoothing is fixed at 30 km, and the published variant whose aftershock decay depends on magnitude is left out.
- Poisson scoring; real weekly counts vary more than Poisson counts.
- One zone (BH/CL#0) had a polygon corner moved 0.01 degrees to get past a projection error in the package.

## Next step

Step 3: add the slow-slip signal to this model (the package's `bg_term` input can carry it as an extra rate term) and score it on 2020-2026 against strong ETAS. {u7s.strong:.2f}x per M7+ quake and {u6.strong:.2f}x per M6+ quake over the map are the numbers to beat.

Files: `strong_etas_targets.csv` (one row per M6+ quake: odds under basic and strong ETAS, the years each map was built from, ComCat id) and `strong_etas_gains.png`.
"""
assert "—" not in md
open("strong_etas_report.md", "w").write(md)
print(len(md.split()), "words")
print(md[md.index("## Choosing"):md.index("## Why")])

# %% [54] 2026-12-11 01:16 UTC | Fix one phrase in strong_etas_report.md (aftershock kernel scale wording)
md = open("strong_etas_report.md").read()
old = f"aftershock zone {mb.d_km:.0f} km across at M4.7, widening with magnitude"
new = f"aftershocks spread over a scale of {mb.d_km:.0f} km around an M4.7, wider for larger quakes"
assert md.count(old) == 1
md = md.replace(old, new); open("strong_etas_report.md", "w").write(md)
print(md[md.index("**Fitted values**"):md.index("## Scores")].strip())

# %% [55] 2026-12-11 02:43 UTC | Profile one ETH package ETAS fit (NA/RI#0, free background, 2000-2019): time split, pair counts, hottest functions
import os, json, time, cProfile, pstats, io, warnings, logging, numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
from etas.inversion import ETASParameterCalculation
logging.getLogger().setLevel(logging.ERROR); logging.getLogger("etas").setLevel(logging.ERROR)
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
def cfg_for(zb, fid, free=True, end="2020-01-01 00:00:00"):
    cz = pd.read_csv(f"{Z}/cat_{safe(zb)}.csv"); cz["time"] = pd.to_datetime(cz.time)
    return dict(catalog=cz[["id", "latitude", "longitude", "time", "magnitude"]], shape_coords=zones[zb]["coords"], auxiliary_start="1990-01-01 00:00:00",
                timewindow_start="2000-01-01 00:00:00", timewindow_end=end, delta_m=0.1, coppersmith_multiplier=100, theta_0=dict(THETA0),
                max_iterations=500, id=fid, name=fid, mc=float(ZMC[zb]), free_background=free, bw_sq=30.0 ** 2)
zb = "NA/RI#0"; pr = cProfile.Profile()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    cb = ETASParameterCalculation(cfg_for(zb, "prof_tmp"))
    t1 = time.time(); pr.enable(); cb.prepare(); t2 = time.time(); cb.invert(); t3 = time.time(); pr.disable()
print(f"prepare {t2 - t1:.1f} s, invert {t3 - t2:.1f} s, {cb.i} EM iterations | targets {len(cb.target_events)}, sources {len(cb.source_events)}, pairs {len(cb.distances)}")
ref = json.load(open(f"{FITS}/parameters_{safe(zb)}_freebg_full.json"))["final_parameters"]
print("same answer as the stored fit:", {k: round(cb.theta[k] - ref[k], 6) for k in ref if ref[k] is not None and cb.theta.get(k) is not None})
s = io.StringIO(); st_ = pstats.Stats(pr, stream=s); st_.sort_stats("tottime").print_stats(22); out = s.getvalue()
print(out[out.index("ncalls"):][:5200])

# %% [56] 2026-12-11 02:44 UTC | Size every zone's fitting problem (targets, sources, pairs) with the package's own setup step; time one large fit alone
import os, json, time, warnings, logging, numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
from etas.inversion import ETASParameterCalculation
logging.getLogger().setLevel(logging.ERROR); logging.getLogger("etas").setLevel(logging.ERROR)
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
def cfg_for(zb, fid, free=True, end="2020-01-01 00:00:00"):
    cz = pd.read_csv(f"{Z}/cat_{safe(zb)}.csv"); cz["time"] = pd.to_datetime(cz.time)
    return dict(catalog=cz[["id", "latitude", "longitude", "time", "magnitude"]], shape_coords=zones[zb]["coords"], auxiliary_start="1990-01-01 00:00:00",
                timewindow_start="2000-01-01 00:00:00", timewindow_end=end, delta_m=0.1, coppersmith_multiplier=100, theta_0=dict(THETA0),
                max_iterations=500, id=fid, name=fid, mc=float(ZMC[zb]), free_background=free, bw_sq=30.0 ** 2)
sz = []
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for z in ZN:
        t0 = time.time(); cb = ETASParameterCalculation(cfg_for(z, "size_tmp")); cb.prepare()
        sz.append(dict(zone=z, targets=len(cb.target_events), sources=len(cb.source_events), pairs=len(cb.distances), prep_s=time.time() - t0))
SZ = pd.DataFrame(sz).sort_values("pairs", ascending=False)
print(SZ.head(8).round(2).to_string(index=False)); print("total pairs", SZ.pairs.sum(), "| median", int(SZ.pairs.median()))
zb = SZ.zone.iloc[0]
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    cb = ETASParameterCalculation(cfg_for(zb, "big_tmp")); t1 = time.time(); cb.prepare(); t2 = time.time(); cb.invert(); t3 = time.time()
print(f"largest zone {zb}, alone: prepare {t2 - t1:.1f} s, invert {t3 - t2:.1f} s, {cb.i} EM iterations")
SZ.to_csv(f"{Z}/fit_sizes.csv", index=False)

# %% [57] 2026-12-11 02:49 UTC | After the large fit: how many of its 5.5 million pairs carry real weight (pruning headroom for a fast fitter)
w = (cb.pij["Pij"].to_numpy(dtype=float) * cb.pij["zeta_plus_1"].to_numpy(dtype=float)); W = w.sum()
print(f"{zb}: {len(w):,} pairs, total weight {W:.1f} (= expected triggered quakes)")
for eps in (1e-6, 1e-9, 1e-12, 1e-15):
    keep = w > eps
    print(f"  pairs with weight above {eps:g}: {keep.mean() * 100:5.1f}% of pairs; weight left out {w[~keep].sum() / W:.2e} of the total")

# %% [58] 2026-12-11 03:28 UTC | Baseline: ETH package fits of all 57 zones, one at a time (free background, 2000-2019), timed; resumable
import os, json, time, warnings, logging, numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
from etas.inversion import ETASParameterCalculation
logging.getLogger().setLevel(logging.ERROR); logging.getLogger("etas").setLevel(logging.ERROR)
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
BD = f"{Z}/baseline"; os.makedirs(BD, exist_ok=True); OUT = f"{BD}/package_fit_times.csv"
done = set(pd.read_csv(OUT).zone) if os.path.exists(OUT) else set()
SZ = pd.read_csv(f"{Z}/fit_sizes.csv").set_index("zone")
t_all = time.perf_counter()
for z in ZN:
    if z in done:
        continue
    cz = pd.read_csv(f"{Z}/cat_{safe(z)}.csv"); cz["time"] = pd.to_datetime(cz.time)
    cfg = dict(catalog=cz[["id", "latitude", "longitude", "time", "magnitude"]], shape_coords=zones[z]["coords"], auxiliary_start="1990-01-01 00:00:00",
               timewindow_start="2000-01-01 00:00:00", timewindow_end="2020-01-01 00:00:00", delta_m=0.1, coppersmith_multiplier=100, theta_0=dict(THETA0),
               max_iterations=500, id="baseline_tmp", name="baseline_tmp", mc=float(ZMC[z]), free_background=True, bw_sq=30.0 ** 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cb = ETASParameterCalculation(cfg)
        t0 = time.perf_counter(); cb.prepare(); t1 = time.perf_counter(); cb.invert(); t2 = time.perf_counter()
    row = dict(zone=z, pairs=int(SZ.loc[z, "pairs"]), targets=len(cb.target_events), iterations=int(cb.i), prepare_s=t1 - t0, invert_s=t2 - t1,
               n_hat=float(cb.n_hat), **{k: (float(v) if v is not None else np.nan) for k, v in cb.theta.items()})
    pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
    print(f"{z:9s} pairs {row['pairs']:>9,}  {row['iterations']:3d} it  prepare {row['prepare_s']:6.2f} s  invert {row['invert_s']:7.1f} s", flush=True)
B = pd.read_csv(OUT)
print(f"done: {len(B)} zones, prepare {B.prepare_s.sum():.0f} s + invert {B.invert_s.sum():.0f} s = {B.prepare_s.sum() + B.invert_s.sum():.0f} s "
      f"(this run {time.perf_counter() - t_all:.0f} s)")

# %% [59] 2026-12-11 03:40 UTC | First test of etasfast (reference mode, 1 thread) on NA/RI#0: pairs vs the package's setup, parameters and background probabilities vs the stored package fit
import os, sys, json, time, importlib
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, "etasfast")
import etasfast as ef
z = "NA/RI#0"
cz = pd.read_csv(f"{Z}/cat_{safe(z)}.csv"); cz["time"] = pd.to_datetime(cz.time)
zn = ef.Zone(cz[["id", "latitude", "longitude", "time", "magnitude"]], zones[z]["coords"], mc=ZMC[z])
print(f"etasfast setup: {zn.n_s} sources, {zn.n_t} targets, {zn.n_pairs} pairs, area {zn.area:.3f}, beta {zn.beta:.6f}, {zn.prepare_s * 1e3:.1f} ms")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    cbz = ETASParameterCalculation(cfg_for(z, "cmp_tmp")); cbz.prepare()
pk = cbz.distances.reset_index()
src_ids = np.repeat(zn.catalog.index.to_numpy(), np.diff(zn.offs))
mine = pd.DataFrame(dict(source_id=src_ids, target_id=zn.t_ids[zn.p_tgt], s2=zn.p_s2, dt=zn.p_dt)).sort_values(["source_id", "target_id"])
pk = pk.sort_values(["source_id", "target_id"])
same_pairs = len(mine) == len(pk) and (mine.source_id.to_numpy() == pk.source_id.to_numpy()).all() and (mine.target_id.to_numpy() == pk.target_id.to_numpy()).all()
print(f"package: {len(cbz.source_events)} sources, {len(cbz.target_events)} targets, {len(pk)} pairs, area {cbz.area:.3f}, beta {cbz.beta:.6f} | same pairs: {same_pairs}")
if same_pairs:
    print(f"  max |diff| squared distance {np.max(np.abs(mine.s2.to_numpy() - pk.spatial_distance_squared.to_numpy())):.2e} km2, time {np.max(np.abs(mine.dt.to_numpy() - pk.time_distance.to_numpy())):.2e} d")
t0 = time.perf_counter()
res = ef.fit(zn, THETA0, mode="reference")
print(f"etasfast reference fit: {res['iterations']} EM iterations, {res['n_eval']} objective calls, {time.perf_counter() - t0:.3f} s")
ref = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json"))["final_parameters"]
print("parameter differences vs the stored package fit:", {k: f"{res['theta'][k] - ref[k]:+.2e}" for k in ef.PARAMS if ref.get(k) is not None})
tb = pd.read_csv(f"{FITS}/trig_and_bg_probs_{safe(z)}_freebg_full.csv").set_index("target_id")
pb = pd.Series(res["P_background"], index=zn.t_ids).reindex(tb.index)
print(f"P_background: max |diff| {np.nanmax(np.abs(pb.to_numpy() - tb.P_background.to_numpy())):.2e} over {len(tb)} targets")

# %% [60] 2026-12-11 03:41 UTC | First test of etasfast (reference mode, 1 thread) on NA/RI#0, with kernel setup
import os, sys, json, time, warnings, logging
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
from etas.inversion import ETASParameterCalculation
logging.getLogger().setLevel(logging.ERROR); logging.getLogger("etas").setLevel(logging.ERROR)
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
def cfg_for(zb, fid, free=True, end="2020-01-01 00:00:00"):
    cz = pd.read_csv(f"{Z}/cat_{safe(zb)}.csv"); cz["time"] = pd.to_datetime(cz.time)
    return dict(catalog=cz[["id", "latitude", "longitude", "time", "magnitude"]], shape_coords=zones[zb]["coords"], auxiliary_start="1990-01-01 00:00:00",
                timewindow_start="2000-01-01 00:00:00", timewindow_end=end, delta_m=0.1, coppersmith_multiplier=100, theta_0=dict(THETA0),
                max_iterations=500, id=fid, name=fid, mc=float(ZMC[zb]), free_background=free, bw_sq=30.0 ** 2)
sys.path.insert(0, "etasfast")
import etasfast as ef
z = "NA/RI#0"
cz = pd.read_csv(f"{Z}/cat_{safe(z)}.csv"); cz["time"] = pd.to_datetime(cz.time)
zn = ef.Zone(cz[["id", "latitude", "longitude", "time", "magnitude"]], zones[z]["coords"], mc=ZMC[z])
print(f"etasfast setup: {zn.n_s} sources, {zn.n_t} targets, {zn.n_pairs} pairs, area {zn.area:.3f}, beta {zn.beta:.6f}, {zn.prepare_s * 1e3:.1f} ms")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    cbz = ETASParameterCalculation(cfg_for(z, "cmp_tmp")); cbz.prepare()
pk = cbz.distances.reset_index()
src_ids = np.repeat(zn.catalog.index.to_numpy(), np.diff(zn.offs))
mine = pd.DataFrame(dict(source_id=src_ids, target_id=zn.t_ids[zn.p_tgt], s2=zn.p_s2, dt=zn.p_dt)).sort_values(["source_id", "target_id"])
pk = pk.sort_values(["source_id", "target_id"])
same_pairs = len(mine) == len(pk) and (mine.source_id.to_numpy() == pk.source_id.to_numpy()).all() and (mine.target_id.to_numpy() == pk.target_id.to_numpy()).all()
print(f"package: {len(cbz.source_events)} sources, {len(cbz.target_events)} targets, {len(pk)} pairs, area {cbz.area:.3f}, beta {cbz.beta:.6f} | same pairs: {same_pairs}")
if same_pairs:
    print(f"  max |diff| squared distance {np.max(np.abs(mine.s2.to_numpy() - pk.spatial_distance_squared.to_numpy())):.2e} km2, time {np.max(np.abs(mine.dt.to_numpy() - pk.time_distance.to_numpy())):.2e} d")
t0 = time.perf_counter()
res = ef.fit(zn, THETA0, mode="reference")
print(f"etasfast reference fit: {res['iterations']} EM iterations, {res['n_eval']} objective calls, {time.perf_counter() - t0:.3f} s")
ref = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json"))["final_parameters"]
print("parameter differences vs the stored package fit:", {k: f"{res['theta'][k] - ref[k]:+.2e}" for k in ef.PARAMS if ref.get(k) is not None})
tb = pd.read_csv(f"{FITS}/trig_and_bg_probs_{safe(z)}_freebg_full.csv").set_index("target_id")
pb = pd.Series(res["P_background"], index=zn.t_ids).reindex(tb.index)
print(f"P_background: max |diff| {np.nanmax(np.abs(pb.to_numpy() - tb.P_background.to_numpy())):.2e} over {len(tb)} targets")

# %% [61] 2026-12-11 03:41 UTC | Retest etasfast (reference mode, 1 thread) on NA/RI#0 in a fresh kernel
import os, sys, json, time, warnings, logging
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
from etas.inversion import ETASParameterCalculation
logging.getLogger().setLevel(logging.ERROR); logging.getLogger("etas").setLevel(logging.ERROR)
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
def cfg_for(zb, fid, free=True, end="2020-01-01 00:00:00"):
    cz = pd.read_csv(f"{Z}/cat_{safe(zb)}.csv"); cz["time"] = pd.to_datetime(cz.time)
    return dict(catalog=cz[["id", "latitude", "longitude", "time", "magnitude"]], shape_coords=zones[zb]["coords"], auxiliary_start="1990-01-01 00:00:00",
                timewindow_start="2000-01-01 00:00:00", timewindow_end=end, delta_m=0.1, coppersmith_multiplier=100, theta_0=dict(THETA0),
                max_iterations=500, id=fid, name=fid, mc=float(ZMC[zb]), free_background=free, bw_sq=30.0 ** 2)
sys.path.insert(0, "etasfast")
import etasfast as ef
z = "NA/RI#0"
cz = pd.read_csv(f"{Z}/cat_{safe(z)}.csv"); cz["time"] = pd.to_datetime(cz.time)
zn = ef.Zone(cz[["id", "latitude", "longitude", "time", "magnitude"]], zones[z]["coords"], mc=ZMC[z])
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    cbz = ETASParameterCalculation(cfg_for(z, "cmp_tmp")); cbz.prepare()
pk = cbz.distances.reset_index().sort_values(["source_id", "target_id"])
src_ids = np.repeat(zn.catalog.index.to_numpy(), np.diff(zn.offs))
mine = pd.DataFrame(dict(source_id=src_ids, target_id=zn.t_ids[zn.p_tgt], s2=zn.p_s2, dt=zn.p_dt)).sort_values(["source_id", "target_id"])
same_pairs = len(mine) == len(pk) and (mine.source_id.to_numpy() == pk.source_id.to_numpy()).all() and (mine.target_id.to_numpy() == pk.target_id.to_numpy()).all()
print(f"pairs: etasfast {zn.n_pairs}, package {len(pk)}, identical: {same_pairs}")
if same_pairs:
    print(f"  max |diff| squared distance {np.max(np.abs(mine.s2.to_numpy() - pk.spatial_distance_squared.to_numpy())):.2e} km2, time {np.max(np.abs(mine.dt.to_numpy() - pk.time_distance.to_numpy())):.2e} d")
t0 = time.perf_counter()
res = ef.fit(zn, THETA0, mode="reference")
print(f"etasfast reference fit: {res['iterations']} EM iterations, {res['n_eval']} objective calls, {time.perf_counter() - t0:.3f} s (package: 26 iterations, 10.4 s)")
ref = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json"))["final_parameters"]
print("parameter differences vs the stored package fit:", {k: f"{res['theta'][k] - ref[k]:+.2e}" for k in ef.PARAMS if ref.get(k) is not None})
tb = pd.read_csv(f"{FITS}/trig_and_bg_probs_{safe(z)}_freebg_full.csv").set_index("target_id")
pb = pd.Series(res["P_background"], index=zn.t_ids).reindex(tb.index)
print(f"P_background: max |diff| {np.nanmax(np.abs(pb.to_numpy() - tb.P_background.to_numpy())):.2e} over {len(tb)} targets")

# %% [62] 2026-12-11 03:41 UTC | Diagnose the difference: first E-step and first M-step of the package vs etasfast on NA/RI#0, side by side
import os, sys, json, time, warnings, logging
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
from etas.inversion import ETASParameterCalculation, parameter_dict2array
logging.getLogger().setLevel(logging.ERROR); logging.getLogger("etas").setLevel(logging.ERROR)
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
def cfg_for(zb, fid, free=True, end="2020-01-01 00:00:00"):
    cz = pd.read_csv(f"{Z}/cat_{safe(zb)}.csv"); cz["time"] = pd.to_datetime(cz.time)
    return dict(catalog=cz[["id", "latitude", "longitude", "time", "magnitude"]], shape_coords=zones[zb]["coords"], auxiliary_start="1990-01-01 00:00:00",
                timewindow_start="2000-01-01 00:00:00", timewindow_end=end, delta_m=0.1, coppersmith_multiplier=100, theta_0=dict(THETA0),
                max_iterations=500, id=fid, name=fid, mc=float(ZMC[zb]), free_background=free, bw_sq=30.0 ** 2)
sys.path.insert(0, "etasfast")
import etasfast as ef
from etasfast import fit as F
z = "NA/RI#0"
cz = pd.read_csv(f"{Z}/cat_{safe(z)}.csv"); cz["time"] = pd.to_datetime(cz.time)
zn = ef.Zone(cz[["id", "latitude", "longitude", "time", "magnitude"]], zones[z]["coords"], mc=ZMC[z])
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    cb = ETASParameterCalculation(cfg_for(z, "diag_tmp")); cb.prepare()
    th0 = cb._ETASParameterCalculation__theta_0.copy()
    mc_min = cb.m_ref - cb.delta_m / 2
    cb.pij, cb.target_events, cb.source_events, cb.n_hat, cb.i_hat = cb.expectation_step(th0, mc_min)
    pk_new = cb.optimize_parameters(th0)
print("theta0 (package array):", th0)
theta = [THETA0.get(k) for k in ef.PARAMS]
e = ef.estep(zn, theta, np.full(zn.n_t, 0.1))
pbg_pk = cb.target_events.P_background.reindex(zn.t_ids).to_numpy()
print(f"E-step 1: n_hat package {cb.n_hat:.10f} vs etasfast {e['n_hat']:.10f}; max |diff| P_background {np.nanmax(np.abs(pbg_pk - e['P_background'])):.2e}")
lh_pk = cb.source_events.l_hat.reindex(zn.catalog.index).to_numpy()
print(f"   max |diff| l_hat {np.max(np.abs(lh_pk - e['lhat'])):.2e}")
new, ne = F._mstep(zn, theta, e)
print("M-step 1 package:", np.round(pk_new[2:].astype(float), 8))
print("M-step 1 etasfast:", np.round(np.array(new[2:]), 8), f"({ne} objective calls)")
# value of the package's own objective at both answers
from etas.inversion import _MStepObjective
obj = _MStepObjective(cb.pij, cb.source_events, mc_min)
v_pk, g_pk = obj(pk_new[2:].astype(float)); v_me, g_me = obj(np.array(new[2:]))
print(f"package objective (minimized): at package answer {v_pk:.10f}, at etasfast answer {v_me:.10f}")
print("package gradient at its own answer:", np.round(g_pk, 5)); print("package gradient at etasfast answer:", np.round(g_me, 5))
mo = F._MStep(zn, e["w"], e["lhat"]); vme, gme, Hme = mo(np.array(new[2:]))
print(f"etasfast objective at its answer (maximized) {vme:.10f}; gradient {np.round(gme, 6)}")
vpk2, gpk2, _ = mo(pk_new[2:].astype(float))
print(f"etasfast objective at the package answer {vpk2:.10f}; gradient {np.round(gpk2, 6)}")

# %% [63] 2026-12-11 03:42 UTC | Diagnose (continued): first M-step of the package vs etasfast on NA/RI#0
import os, sys, json, time, warnings, logging
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
from etas.inversion import ETASParameterCalculation, _MStepObjective
logging.getLogger().setLevel(logging.ERROR); logging.getLogger("etas").setLevel(logging.ERROR)
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
def cfg_for(zb, fid, free=True, end="2020-01-01 00:00:00"):
    cz = pd.read_csv(f"{Z}/cat_{safe(zb)}.csv"); cz["time"] = pd.to_datetime(cz.time)
    return dict(catalog=cz[["id", "latitude", "longitude", "time", "magnitude"]], shape_coords=zones[zb]["coords"], auxiliary_start="1990-01-01 00:00:00",
                timewindow_start="2000-01-01 00:00:00", timewindow_end=end, delta_m=0.1, coppersmith_multiplier=100, theta_0=dict(THETA0),
                max_iterations=500, id=fid, name=fid, mc=float(ZMC[zb]), free_background=free, bw_sq=30.0 ** 2)
sys.path.insert(0, "etasfast")
import etasfast as ef
F = sys.modules["etasfast.fit"]
z = "NA/RI#0"
cz = pd.read_csv(f"{Z}/cat_{safe(z)}.csv"); cz["time"] = pd.to_datetime(cz.time)
zn = ef.Zone(cz[["id", "latitude", "longitude", "time", "magnitude"]], zones[z]["coords"], mc=ZMC[z])
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    cb = ETASParameterCalculation(cfg_for(z, "diag_tmp")); cb.prepare()
    th0 = cb._ETASParameterCalculation__theta_0.copy(); mc_min = cb.m_ref - cb.delta_m / 2
    cb.pij, cb.target_events, cb.source_events, cb.n_hat, cb.i_hat = cb.expectation_step(th0, mc_min)
    pk_new = cb.optimize_parameters(th0)
theta = [THETA0.get(k) for k in ef.PARAMS]
e = ef.estep(zn, theta, np.full(zn.n_t, 0.1))
new, ne = F._mstep(zn, theta, e)
print("M-step 1 package: ", np.round(pk_new[2:].astype(float), 7))
print("M-step 1 etasfast:", np.round(np.array(new[2:]), 7), f"({ne} objective calls)")
obj = _MStepObjective(cb.pij, cb.source_events, mc_min)
v_pk, g_pk = obj(pk_new[2:].astype(float)); v_me, g_me = obj(np.array(new[2:]))
print(f"package objective (minimized): at package answer {v_pk:.10f}, at etasfast answer {v_me:.10f}")
print("  its gradient at the package answer:", np.round(g_pk, 5)); print("  its gradient at the etasfast answer:", np.round(g_me, 5))
mo = F._MStep(zn, e["w"], e["lhat"]); vme, gme, Hme = mo(np.array(new[2:]))
vpk2, gpk2, _ = mo(pk_new[2:].astype(float))
print(f"etasfast objective (maximized): at its answer {vme:.10f}, at the package answer {vpk2:.10f}")
print("  etasfast gradient at its answer:", np.round(gme, 6)); print("  etasfast gradient at the package answer:", np.round(gpk2, 6))
x = np.array(new[2:]); vp, gp = obj(x)
print("objective agreement at one point: package", -vp, "etasfast", vme, "| gradients:", np.round(-gp, 6), np.round(gme, 6))

# %% [64] 2026-12-11 03:43 UTC | Reference mode (package's inner optimizer) vs stored package fits on 6 zones: iterations and largest parameter difference
import os, sys, json, time, warnings, logging
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
sys.path.insert(0, "etasfast")
import etasfast as ef
B = pd.read_csv(f"{Z}/baseline/package_fit_times.csv").set_index("zone")
rows = []
for z in ["NA/RI#0", "AS/AF#0", "BS/SU#0", "MS\\BH#0", "EU/AF#0", "CA/SA#0"]:
    cz = pd.read_csv(f"{Z}/cat_{safe(z)}.csv"); cz["time"] = pd.to_datetime(cz.time)
    zn = ef.Zone(cz[["id", "latitude", "longitude", "time", "magnitude"]], zones[z]["coords"], mc=ZMC[z])
    res = ef.fit(zn, THETA0, mode="reference")
    ref = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json"))
    d = {k: res["theta"][k] - ref["final_parameters"][k] for k in ef.PARAMS if ref["final_parameters"].get(k) is not None}
    tb = pd.read_csv(f"{FITS}/trig_and_bg_probs_{safe(z)}_freebg_full.csv").set_index("target_id")
    pb = pd.Series(res["P_background"], index=zn.t_ids).reindex(tb.index).to_numpy()
    rows.append(dict(zone=z, pairs=zn.n_pairs, it_package=int(B.loc[z, "iterations"]) if z in B.index else ref.get("n_iterations"),
                     it_etasfast=res["iterations"], max_param_diff=max(abs(v) for v in d.values()), worst=max(d, key=lambda k: abs(d[k])),
                     max_pbg_diff=float(np.nanmax(np.abs(pb - tb.P_background.to_numpy()))), etasfast_s=res["invert_s"]))
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.2e}"))

# %% [65] 2026-12-11 03:43 UTC | Is the package's own answer sensitive at roundoff level? Refit NA/RI#0 and EU/AF#0 with the package, start nudged by 1e-12
import os, sys, json, time, warnings, logging
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
from etas.inversion import ETASParameterCalculation
logging.getLogger().setLevel(logging.ERROR); logging.getLogger("etas").setLevel(logging.ERROR)
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
def cfg_for(zb, fid, th0):
    cz = pd.read_csv(f"{Z}/cat_{safe(zb)}.csv"); cz["time"] = pd.to_datetime(cz.time)
    return dict(catalog=cz[["id", "latitude", "longitude", "time", "magnitude"]], shape_coords=zones[zb]["coords"], auxiliary_start="1990-01-01 00:00:00",
                timewindow_start="2000-01-01 00:00:00", timewindow_end="2020-01-01 00:00:00", delta_m=0.1, coppersmith_multiplier=100, theta_0=dict(th0),
                max_iterations=500, id=fid, name=fid, mc=float(ZMC[zb]), free_background=True, bw_sq=30.0 ** 2)
for z in ["NA/RI#0", "EU/AF#0"]:
    ref = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json"))["final_parameters"]
    th = dict(THETA0); th["log10_k0"] = -0.7 + 1e-12
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cb = ETASParameterCalculation(cfg_for(z, "nudge_tmp", th)); cb.prepare(); cb.invert()
    d = {k: cb.theta[k] - ref[k] for k in ref if ref[k] is not None}
    k_ = max(d, key=lambda k: abs(d[k]))
    print(f"{z}: package with start nudged by 1e-12 -> {cb.i} iterations; largest change of its answer {abs(d[k_]):.2e} ({k_})")

# %% [66] 2026-12-11 03:44 UTC | Fast mode (Newton + SQUAREM) vs the tight fixed point, and the stored package answers' distance to it, on 6 zones (1 thread)
import os, sys, json, time, warnings, logging
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
sys.path.insert(0, "etasfast")
import etasfast as ef
K8 = list(ef.PARAMS[2:])
def dist(a, b):
    return sum(abs(a[k] - b[k]) for k in K8)
rows = []
for z in ["NA/RI#0", "AS/AF#0", "BS/SU#0", "MS\\BH#0", "EU/AF#0", "CA/SA#0"]:
    cz = pd.read_csv(f"{Z}/cat_{safe(z)}.csv"); cz["time"] = pd.to_datetime(cz.time)
    zn = ef.Zone(cz[["id", "latitude", "longitude", "time", "magnitude"]], zones[z]["coords"], mc=ZMC[z])
    tight = ef.fit(zn, THETA0, mode="reference", inner="newton", tol=1e-9, max_iterations=3000)
    fast = ef.fit(zn, THETA0, mode="fast")
    ref = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json"))["final_parameters"]
    rows.append(dict(zone=z, tight_it=tight["iterations"], fast_it=fast["iterations"], fast_calls=fast["n_eval"],
                     fast_s=fast["invert_s"], fast_to_fixed=dist(fast["theta"], tight["theta"]), package_to_fixed=dist(ref, tight["theta"])))
R_ = pd.DataFrame(rows)
print(R_.to_string(index=False, float_format=lambda v: f"{v:.2e}"))

# %% [67] 2026-12-11 03:45 UTC | Fast mode with Anderson acceleration (tol 1e-6) vs the tight fixed point on the same 6 zones (1 thread)
import os, sys, json, time, warnings, logging
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
sys.path.insert(0, "etasfast")
import etasfast as ef
K8 = list(ef.PARAMS[2:])
dist = lambda a, b: sum(abs(a[k] - b[k]) for k in K8)
B = pd.read_csv(f"{Z}/baseline/package_fit_times.csv").set_index("zone")
rows = []
for z in ["NA/RI#0", "AS/AF#0", "BS/SU#0", "MS\\BH#0", "EU/AF#0", "CA/SA#0"]:
    cz = pd.read_csv(f"{Z}/cat_{safe(z)}.csv"); cz["time"] = pd.to_datetime(cz.time)
    zn = ef.Zone(cz[["id", "latitude", "longitude", "time", "magnitude"]], zones[z]["coords"], mc=ZMC[z])
    tight = ef.fit(zn, THETA0, mode="reference", inner="newton", tol=1e-9, max_iterations=3000)
    fast = ef.fit(zn, THETA0, mode="fast")
    ref = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json"))["final_parameters"]
    rows.append(dict(zone=z, package_it=int(B.loc[z, "iterations"]), package_s=B.loc[z, "invert_s"], fast_it=fast["iterations"], fast_s=fast["invert_s"],
                     fast_to_fixed=dist(fast["theta"], tight["theta"]), package_to_fixed=dist(ref, tight["theta"])))
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.2e}"))

# %% [68] 2026-12-11 03:46 UTC | Fast mode: plain EM (Newton inner) until the step < 1e-3 or 1e-2, then Anderson to 1e-6; distance to the plain-EM fixed point on 6 zones (1 thread)
import os, sys, json, time, warnings, logging
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
sys.path.insert(0, "etasfast")
import etasfast as ef
K8 = list(ef.PARAMS[2:])
dist = lambda a, b: sum(abs(a[k] - b[k]) for k in K8)
B = pd.read_csv(f"{Z}/baseline/package_fit_times.csv").set_index("zone")
rows = []
for z in ["NA/RI#0", "AS/AF#0", "BS/SU#0", "MS\\BH#0", "EU/AF#0", "CA/SA#0"]:
    cz = pd.read_csv(f"{Z}/cat_{safe(z)}.csv"); cz["time"] = pd.to_datetime(cz.time)
    zn = ef.Zone(cz[["id", "latitude", "longitude", "time", "magnitude"]], zones[z]["coords"], mc=ZMC[z])
    tight = ef.fit(zn, THETA0, mode="reference", inner="newton", tol=1e-9, max_iterations=3000)
    ref = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json"))["final_parameters"]
    row = dict(zone=z, package_it=int(B.loc[z, "iterations"]), package_to_fixed=dist(ref, tight["theta"]))
    for sw in (1e-3, 1e-2):
        f_ = ef.fit(zn, THETA0, mode="fast", switch_tol=sw)
        row[f"it_sw{sw:g}"] = f_["iterations"]; row[f"s_sw{sw:g}"] = f_["invert_s"]; row[f"to_fixed_sw{sw:g}"] = dist(f_["theta"], tight["theta"])
    rows.append(row)
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.2e}"))

# %% [69] 2026-12-11 03:46 UTC | AS/AF#0: distances between fast mode, the stored package answer and plain EM run to 1e-9 and 1e-11
import os, sys, json, time, warnings, logging
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
sys.path.insert(0, "etasfast")
import etasfast as ef
K8 = list(ef.PARAMS[2:])
dist = lambda a, b: sum(abs(a[k] - b[k]) for k in K8)
z = "AS/AF#0"
cz = pd.read_csv(f"{Z}/cat_{safe(z)}.csv"); cz["time"] = pd.to_datetime(cz.time)
zn = ef.Zone(cz[["id", "latitude", "longitude", "time", "magnitude"]], zones[z]["coords"], mc=ZMC[z])
ref = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json"))["final_parameters"]
fast = ef.fit(zn, THETA0, mode="fast", switch_tol=1e-2)
t9 = ef.fit(zn, THETA0, mode="reference", inner="newton", tol=1e-9, max_iterations=5000)
t11 = ef.fit(zn, THETA0, mode="reference", inner="newton", tol=1e-11, max_iterations=20000)
print(f"plain EM to 1e-9: {t9['iterations']} it; to 1e-11: {t11['iterations']} it; their distance {dist(t9['theta'], t11['theta']):.2e}")
print(f"fast vs package {dist(fast['theta'], ref):.2e} | fast vs 1e-11 point {dist(fast['theta'], t11['theta']):.2e} | package vs 1e-11 point {dist(ref, t11['theta']):.2e}")
for k in K8:
    print(f"  {k:10s} package {ref[k]:+.5f}  fast {fast['theta'][k]:+.5f}  plain-1e-11 {t11['theta'][k]:+.5f}")
h = np.array(t11["history"]); print("plain EM step sizes at iterations 50, 100, 200, 400:", [f"{h[i]:.1e}" for i in (49, 99, 199, 399) if i < len(h)])

# %% [70] 2026-12-11 04:02 UTC | Benchmark: etasfast fast mode on all 57 zones, both cores, quiet machine; save answers
import os, sys, json, time, pickle
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
sys.path.insert(0, "etasfast")
import etasfast as ef
EFD = f"{Z}/etasfast"; os.makedirs(EFD, exist_ok=True)
cats = {}
for z in ZN:
    cz = pd.read_csv(f"{Z}/cat_{safe(z)}.csv"); cz["time"] = pd.to_datetime(cz.time); cats[z] = cz[["id", "latitude", "longitude", "time", "magnitude"]]
rows, fits = [], {}
t_all = time.perf_counter()
for z in ZN:
    zn = ef.Zone(cats[z], zones[z]["coords"], mc=ZMC[z])
    res = ef.fit(zn, THETA0, mode="fast")
    rows.append(dict(zone=z, pairs=zn.n_pairs, prepare_s=zn.prepare_s, invert_s=res["invert_s"], iterations=res["iterations"], n_eval=res["n_eval"]))
    fits[z] = dict(theta=res["theta"], P_background=res["P_background"], t_ids=zn.t_ids, beta=zn.beta, area=zn.area, n_hat=res["n_hat"],
                   iterations=res["iterations"])
wall = time.perf_counter() - t_all
F_ = pd.DataFrame(rows).set_index("zone"); F_.to_csv(f"{EFD}/fast_fit_times.csv")
with open(f"{EFD}/fast_fits.pkl", "wb") as fh:
    pickle.dump(fits, fh)
B = pd.read_csv(f"{Z}/baseline/package_fit_times.csv").set_index("zone")
tot_pk = (B.prepare_s + B.invert_s).sum(); tot_ef = (F_.prepare_s + F_.invert_s).sum()
print(f"all 57 zones: package {tot_pk:.0f} s, etasfast {tot_ef:.1f} s (wall {wall:.1f} s incl. Python loop) -> {tot_pk / tot_ef:.0f}x")
big = "PA\\OK#0"
print(f"largest zone {big}: package {B.loc[big, 'prepare_s'] + B.loc[big, 'invert_s']:.0f} s ({B.loc[big, 'iterations']} it), "
      f"etasfast {F_.loc[big, 'prepare_s'] + F_.loc[big, 'invert_s']:.2f} s ({F_.loc[big, 'iterations']} it) -> "
      f"{(B.loc[big, 'prepare_s'] + B.loc[big, 'invert_s']) / (F_.loc[big, 'prepare_s'] + F_.loc[big, 'invert_s']):.0f}x")
sp = (B.prepare_s + B.invert_s) / (F_.prepare_s + F_.invert_s)
print(f"per-zone speedup: median {sp.median():.0f}x, min {sp.min():.0f}x ({sp.idxmin()}), max {sp.max():.0f}x")
print(F_.sort_values("pairs", ascending=False).head(6).round(3).to_string())

# %% [71] 2026-12-11 04:04 UTC | Profile etasfast on the largest zone: time in E-steps, pair sums, the source/time-integral part, and Python overhead
import os, sys, json, time, cProfile, pstats, io
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
sys.path.insert(0, "etasfast")
import etasfast as ef
F = sys.modules["etasfast.fit"]
z = "PA\\OK#0"
cz = pd.read_csv(f"{Z}/cat_{safe(z)}.csv"); cz["time"] = pd.to_datetime(cz.time)
zn = ef.Zone(cz[["id", "latitude", "longitude", "time", "magnitude"]], zones[z]["coords"], mc=ZMC[z])
print(f"unique start values {len(zn.start_u)}, unique end values {len(zn.end_u)}, sources {zn.n_s}, pairs {zn.n_pairs}")
theta = [THETA0.get(k) for k in ef.PARAMS]
pb = np.full(zn.n_t, 0.1)
t0 = time.perf_counter(); e = ef.estep(zn, theta, pb); t_e = time.perf_counter() - t0
mo = F._MStep(zn, e["w"], e["lhat"]); x = np.array(theta[2:], float)
acc = np.empty(12)
t0 = time.perf_counter()
for _ in range(5): F.lib.ef_pair_sums(zn.n_s, zn.offs, zn.p_s2, zn.p_dt, mo.w, zn.s_m, 100.0, 1.0, 0.01, acc)
t_p = (time.perf_counter() - t0) / 5
t0 = time.perf_counter()
for _ in range(5): mo.rest(x)
t_r = (time.perf_counter() - t0) / 5
t0 = time.perf_counter()
for _ in range(3): mo(x)
t_full = (time.perf_counter() - t0) / 3
print(f"one E-step {t_e * 1e3:.1f} ms | one pair-sum pass {t_p * 1e3:.1f} ms | one rest evaluation {t_r * 1e3:.1f} ms | "
      f"one Newton evaluation (pairs + 4 rests + assembly) {t_full * 1e3:.1f} ms")
pr = cProfile.Profile(); pr.enable(); res = ef.fit(zn, THETA0, mode="fast"); pr.disable()
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(8); out = s.getvalue()
print(f"fast fit {res['invert_s']:.2f} s, {res['iterations']} iterations, {res['n_eval']} Newton evaluations")
print(out[out.index("ncalls"):][:1800])

# %% [72] 2026-12-11 04:06 UTC | Check the vectorized pair loops against the strict ones and time the largest zone again
import os, sys, json, time, pickle
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
sys.path.insert(0, "etasfast")
import etasfast as ef
F = sys.modules["etasfast.fit"]; lib = F.lib
z = "PA\\OK#0"
cz = pd.read_csv(f"{Z}/cat_{safe(z)}.csv"); cz["time"] = pd.to_datetime(cz.time)
zn = ef.Zone(cz[["id", "latitude", "longitude", "time", "magnitude"]], zones[z]["coords"], mc=ZMC[z])
old = pickle.load(open(f"{Z}/etasfast/fast_fits.pkl", "rb"))[z]
th = [old["theta"][k] for k in ef.PARAMS]
pb = old["P_background"]
t0 = time.perf_counter(); e = ef.estep(zn, th, pb); t_fast = time.perf_counter() - t0
# strict version
n_s, n_t, n_p = zn.n_s, zn.n_t, zn.n_pairs
w, lhat = np.empty(n_p), np.empty(n_s); mu, tot, pbg, pind, ptrig = (np.empty(n_t) for _ in range(5)); ih = F.cd()
t0 = time.perf_counter()
nh = lib.ef_estep(n_s, zn.offs, zn.p_tgt, zn.p_s2, zn.p_dt, zn.s_m, zn.xi, zn.s_tgt, n_t, zn.zeta, F.C(pb), 1, zn.bw_sq, zn.T, 0.0, None, 0.0,
                  F.C(np.asarray(th[2:], float)), w, lhat, mu, tot, pbg, pind, ptrig, F.ctypes_byref(ih))
t_strict = time.perf_counter() - t0
rel = lambda a_, b_: float(np.nanmax(np.abs(a_ - b_) / np.maximum(np.abs(b_), 1e-300)))
print(f"E-step: vectorized {t_fast * 1e3:.1f} ms vs strict {t_strict * 1e3:.1f} ms; max rel diff w {rel(e['w'], w):.1e}, lhat {rel(e['lhat'], lhat):.1e}, "
      f"P_bg {rel(e['P_background'], pbg):.1e}, n_hat {abs(e['n_hat'] - nh) / nh:.1e}")
mo = F._MStep(zn, e["w"], e["lhat"], e["sums3"]); x = np.array(th[2:], float)
acc_f, acc_s = np.empty(9), np.empty(12)
t0 = time.perf_counter()
for _ in range(5): lib.hot_pair_sums(zn.n_s, zn.offs, zn.p_s2, zn.p_dt, mo.w, zn.s_m, 10 ** x[5], x[6], 10 ** x[2], acc_f)
t_pf = (time.perf_counter() - t0) / 5
t0 = time.perf_counter()
for _ in range(5): lib.ef_pair_sums(zn.n_s, zn.offs, zn.p_s2, zn.p_dt, mo.w, zn.s_m, 10 ** x[5], x[6], 10 ** x[2], acc_s)
t_ps = (time.perf_counter() - t0) / 5
print(f"pair sums: vectorized {t_pf * 1e3:.1f} ms vs strict {t_ps * 1e3:.1f} ms; max rel diff {rel(acc_f, acc_s[:9]):.1e}; "
      f"W, Wm, Wt from the E-step vs a pass: {rel(e['sums3'], acc_s[9:12]):.1e}")
res = ef.fit(zn, THETA0, mode="fast")
K8 = list(ef.PARAMS[2:])
print(f"fast fit: {res['invert_s']:.2f} s + setup {zn.prepare_s:.2f} s, {res['iterations']} iterations, {res['n_eval']} Newton evaluations; "
      f"distance to the previous fast answer {sum(abs(res['theta'][k] - old['theta'][k]) for k in K8):.1e}")

# %% [73] 2026-12-11 04:08 UTC | Benchmark all 57 zones: etasfast at the package's stopping rule and converged tightly (both cores, quiet); save answers
import os, sys, json, time, pickle
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
sys.path.insert(0, "etasfast")
import etasfast as ef
EFD = f"{Z}/etasfast"
cats = {}
for z in ZN:
    cz = pd.read_csv(f"{Z}/cat_{safe(z)}.csv"); cz["time"] = pd.to_datetime(cz.time); cats[z] = cz[["id", "latitude", "longitude", "time", "magnitude"]]
B = pd.read_csv(f"{Z}/baseline/package_fit_times.csv").set_index("zone")
out = {}
for label, tol in (("package_rule", 1e-3), ("tight", 1e-6)):
    rows, fits = [], {}
    t_all = time.perf_counter()
    for z in ZN:
        zn = ef.Zone(cats[z], zones[z]["coords"], mc=ZMC[z])
        res = ef.fit(zn, THETA0, mode="fast", tol=tol)
        rows.append(dict(zone=z, pairs=zn.n_pairs, prepare_s=zn.prepare_s, invert_s=res["invert_s"], iterations=res["iterations"], n_eval=res["n_eval"]))
        fits[z] = dict(theta=res["theta"], P_background=res["P_background"], t_ids=zn.t_ids, beta=zn.beta, area=zn.area, n_hat=res["n_hat"],
                       iterations=res["iterations"])
    wall = time.perf_counter() - t_all
    F_ = pd.DataFrame(rows).set_index("zone"); F_.to_csv(f"{EFD}/fit_times_{label}.csv")
    with open(f"{EFD}/fits_{label}.pkl", "wb") as fh:
        pickle.dump(fits, fh)
    tot_pk = (B.prepare_s + B.invert_s).sum(); tot_ef = (F_.prepare_s + F_.invert_s).sum()
    big = "PA\\OK#0"; bp = B.loc[big, "prepare_s"] + B.loc[big, "invert_s"]; bf = F_.loc[big, "prepare_s"] + F_.loc[big, "invert_s"]
    sp = (B.prepare_s + B.invert_s) / (F_.prepare_s + F_.invert_s)
    print(f"{label:12s}: all zones package {tot_pk:.0f} s vs etasfast {tot_ef:.1f} s (setup {F_.prepare_s.sum():.1f} s, loop wall {wall:.1f} s) -> {tot_pk / tot_ef:.0f}x | "
          f"largest zone {bp:.0f} s vs {bf:.2f} s ({F_.loc[big, 'iterations']} it) -> {bp / bf:.0f}x | per zone median {sp.median():.0f}x, range {sp.min():.0f}-{sp.max():.0f}x")
    out[label] = F_

# %% [74] 2026-12-11 04:10 UTC | Profile the full 57-zone fast run (package rule): C time vs Python overhead, and the setup cost
import os, sys, json, time, pickle, cProfile, pstats, io
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
sys.path.insert(0, "etasfast")
import etasfast as ef
cats = {}
for z in ZN:
    cz = pd.read_csv(f"{Z}/cat_{safe(z)}.csv"); cz["time"] = pd.to_datetime(cz.time); cats[z] = cz[["id", "latitude", "longitude", "time", "magnitude"]]
pr = cProfile.Profile(); pr.enable()
for z in ZN:
    zn = ef.Zone(cats[z], zones[z]["coords"], mc=ZMC[z]); res = ef.fit(zn, THETA0, mode="fast")
pr.disable()
s = io.StringIO(); st = pstats.Stats(pr, stream=s); st.sort_stats("tottime").print_stats(14); out = s.getvalue()
print(out[out.index("ncalls"):][:3200])

# %% [75] 2026-12-11 04:12 UTC | Compare the closed-form Albers area with the package's polygon_surface on all 57 zones
import os, sys, json, time
import numpy as np
from shapely.geometry import Polygon
from etas.inversion import polygon_surface
sys.path.insert(0, "etasfast")
import etasfast as ef
F = sys.modules["etasfast.fit"]
Z_ = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "global", "zones")
zones_ = json.load(open(f"{Z_}/zones.json"))
rel, t_pk, t_me = [], 0.0, 0.0
for z, v in zones_.items():
    t0 = time.perf_counter(); a_pk = polygon_surface(Polygon(v["coords"])); t_pk += time.perf_counter() - t0
    t0 = time.perf_counter(); a_me = F.albers_area_km2(v["coords"]); t_me += time.perf_counter() - t0
    rel.append(abs(a_me - a_pk) / a_pk)
print(f"{len(rel)} zones: max relative difference {max(rel):.1e}, median {np.median(rel):.1e}; time package {t_pk:.2f} s, closed form {t_me * 1e3:.1f} ms")

# %% [76] 2026-12-11 04:13 UTC | Benchmark again (package rule and tight), check pair counts equal the package's for every zone and answers unchanged
import os, sys, json, time, pickle
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
sys.path.insert(0, "etasfast")
import etasfast as ef
EFD = f"{Z}/etasfast"; K8 = list(ef.PARAMS[2:])
cats = {}
for z in ZN:
    cz = pd.read_csv(f"{Z}/cat_{safe(z)}.csv"); cz["time"] = pd.to_datetime(cz.time); cats[z] = cz[["id", "latitude", "longitude", "time", "magnitude"]]
B = pd.read_csv(f"{Z}/baseline/package_fit_times.csv").set_index("zone")
SZ = pd.read_csv(f"{Z}/fit_sizes.csv").set_index("zone")
for label, tol in (("package_rule", 1e-3), ("tight", 1e-6)):
    prev = pickle.load(open(f"{EFD}/fits_{label}.pkl", "rb"))
    rows, fits, moved, pair_mismatch = [], {}, [], []
    for z in ZN:
        zn = ef.Zone(cats[z], zones[z]["coords"], mc=ZMC[z])
        if zn.n_pairs != SZ.loc[z, "pairs"]:
            pair_mismatch.append(z)
        res = ef.fit(zn, THETA0, mode="fast", tol=tol)
        rows.append(dict(zone=z, pairs=zn.n_pairs, prepare_s=zn.prepare_s, invert_s=res["invert_s"], iterations=res["iterations"], n_eval=res["n_eval"]))
        fits[z] = dict(theta=res["theta"], P_background=res["P_background"], t_ids=zn.t_ids, beta=zn.beta, area=zn.area, n_hat=res["n_hat"],
                       iterations=res["iterations"])
        moved.append(sum(abs(res["theta"][k] - prev[z]["theta"][k]) for k in K8))
    F_ = pd.DataFrame(rows).set_index("zone"); F_.to_csv(f"{EFD}/fit_times_{label}.csv")
    with open(f"{EFD}/fits_{label}.pkl", "wb") as fh:
        pickle.dump(fits, fh)
    tot_pk = (B.prepare_s + B.invert_s).sum(); tot_ef = (F_.prepare_s + F_.invert_s).sum()
    big = "PA\\OK#0"; bp = B.loc[big, "prepare_s"] + B.loc[big, "invert_s"]; bf = F_.loc[big, "prepare_s"] + F_.loc[big, "invert_s"]
    print(f"{label:12s}: package {tot_pk:.0f} s vs etasfast {tot_ef:.1f} s (setup {F_.prepare_s.sum():.2f} s) -> {tot_pk / tot_ef:.0f}x | largest zone "
          f"{bp:.0f} s vs {bf:.2f} s -> {bp / bf:.0f}x | pair counts differing from the package: {len(pair_mismatch)} | "
          f"answers moved vs the last run: max {max(moved):.1e}")

# %% [77] 2026-12-11 04:18 UTC | Time one pair-sum pass, one rest call and one E-step on the largest zone and a mid zone; count sources and unique start/end points
import os, sys, time, pickle
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
sys.path.insert(0, "etasfast")
import etasfast as ef
efit = sys.modules["etasfast.fit"]
EFD = f"{Z}/etasfast"
fits = pickle.load(open(f"{EFD}/fits_package_rule.pkl", "rb"))
T_ = pd.read_csv(f"{EFD}/fit_times_package_rule.csv").set_index("zone")
for z in ["PA\\OK#0", "NA/RI#0"]:
    cz = pd.read_csv(f"{Z}/cat_{safe(z)}.csv"); cz["time"] = pd.to_datetime(cz.time)
    zn = ef.Zone(cz[["id", "latitude", "longitude", "time", "magnitude"]], zones[z]["coords"], mc=ZMC[z])
    th = [fits[z]["theta"][k] for k in ef.PARAMS]
    pbg = fits[z]["P_background"]
    e = efit.estep(zn, th, pbg)
    ob = efit._MStep(zn, e["w"], e["lhat"], e["sums3"])
    x = np.asarray(th[2:], float)
    def tm(f, n):
        f(); t = time.perf_counter()
        for _ in range(n): f()
        return (time.perf_counter() - t) / n * 1e3
    acc = np.empty(9)
    t_ps = tm(lambda: efit.lib.hot_pair_sums(zn.n_s, zn.offs.ctypes.data, zn.p_s2.ctypes.data, zn.p_dt.ctypes.data, ob.w.ctypes.data, zn.s_m.ctypes.data, 10 ** x[5], x[6], 10 ** x[2], acc.ctypes.data), 20)
    t_rest = tm(lambda: ob.rest(x), 50)
    t_call = tm(lambda: ob(x), 20)
    t_e = tm(lambda: efit.estep(zn, th, pbg), 10)
    print(f"{z}: pairs {zn.n_pairs:,}, sources {zn.n_s:,}, unique starts {len(zn.start_u):,}, unique ends {len(zn.end_u):,}, "
          f"EM iterations {T_.loc[z,'iterations']}, Newton evals {T_.loc[z,'n_eval']}")
    print(f"   per call (ms): pair sums {t_ps:.2f} | rest {t_rest:.3f} | full Newton evaluation {t_call:.2f} | E-step {t_e:.2f}")

# %% [78] 2026-12-11 04:21 UTC | Profile the full 57-zone fit at the package rule: Python overhead vs C time per component
import os, sys, time, pickle, cProfile, pstats, io
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
sys.path.insert(0, "etasfast")
import etasfast as ef
efit = sys.modules["etasfast.fit"]
cats = {}
for z in ZN:
    cz = pd.read_csv(f"{Z}/cat_{safe(z)}.csv"); cz["time"] = pd.to_datetime(cz.time); cats[z] = cz[["id", "latitude", "longitude", "time", "magnitude"]]
zns = {z: ef.Zone(cats[z], zones[z]["coords"], mc=ZMC[z]) for z in ZN}
# wrap the C entry points so the profile shows their own time
L = efit.lib
def wrap(name):
    f = getattr(L, name)
    def g(*a):
        return f(*a)
    g.__name__ = "C_" + name
    return g
efit.lib = type("W", (), {})()
for nm in ("hot_pair_sums", "ef_rest", "ef_estep_fast", "ef_pair_sums"):
    setattr(efit.lib, nm, wrap(nm))
pr = cProfile.Profile()
t = time.perf_counter()
pr.enable()
for z in ZN:
    ef.fit(zns[z], THETA0, mode="fast", tol=1e-3)
pr.disable()
print(f"total fit time with profiler: {time.perf_counter() - t:.1f} s")
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(18); print(s.getvalue()[:4000])
efit.lib = L

# %% [79] 2026-12-11 04:27 UTC | Check the new E-step vs the strict scalar one, the series pair sums vs direct sums, and the C M-step vs the Python Newton M-step
import os, sys, time, pickle, ctypes
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
sys.path.insert(0, "etasfast")
import etasfast as ef
efit = sys.modules["etasfast.fit"]; L = efit.lib
EFD = f"{Z}/etasfast"
fits = pickle.load(open(f"{EFD}/fits_package_rule.pkl", "rb"))
test_zones = ["NA/RI#0", "PA\\OK#0", "AS/AF#0", "EU/AF#0", "CA/SA#0", "MS\\BH#0"]
zns = {}
for z in test_zones:
    cz = pd.read_csv(f"{Z}/cat_{safe(z)}.csv"); cz["time"] = pd.to_datetime(cz.time)
    zns[z] = ef.Zone(cz[["id", "latitude", "longitude", "time", "magnitude"]], zones[z]["coords"], mc=ZMC[z])

def estep_strict(zn, th, pbg):
    n_s, n_t, n_p = zn.n_s, zn.n_t, zn.n_pairs
    w, lhat = np.empty(n_p), np.empty(n_s)
    mu, tot, pb, pind, ptrig = (np.empty(n_t) for _ in range(5))
    ih = ctypes.c_double()
    n_hat = L.ef_estep(n_s, zn.offs, zn.p_tgt, zn.p_s2, zn.p_dt, zn.s_m, zn.xi, zn.s_tgt, n_t, zn.zeta, np.ascontiguousarray(pbg, float),
                       1, zn.bw_sq, zn.T, 0.0, None, 0.0, np.ascontiguousarray(th[2:], float), w, lhat, mu, tot, pb, pind, ptrig, ctypes.byref(ih))
    return dict(w=w, lhat=lhat, P_background=pb, P_triggered=ptrig, n_hat=n_hat)

def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    same_nan = np.array_equal(np.isnan(a), np.isnan(b))
    return float(np.max(np.abs(a[ok] - b[ok]) / np.maximum(np.abs(b[ok]), 1e-300))) if ok.any() else 0.0, same_nan

rng = np.random.default_rng(1)
for z in test_zones:
    zn = zns[z]
    th = [fits[z]["theta"][k] for k in ef.PARAMS]
    pbg = fits[z]["P_background"]
    e1 = efit.estep(zn, th, pbg); e0 = estep_strict(zn, th, pbg)
    r = {k: rel(e1[k], e0[k]) for k in ("w", "lhat", "P_background", "P_triggered")}
    # series vs direct pair sums at shifted points
    x = np.asarray(th[2:], float)
    ms = np.empty(zn.n_s * 11); mt = np.empty(11)
    d0, g0, c0 = 10 ** x[5], x[6], 10 ** x[2]
    L.hot_moments(zn.n_s, zn.offs.ctypes.data, zn.p_s2.ctypes.data, zn.p_dt.ctypes.data, e1["w"].ctypes.data, zn.s_m.ctypes.data, d0, g0, c0,
                  ms.ctypes.data, mt.ctypes.data)
    worst = 0.0
    D0 = d0 * np.exp(g0 * zn.s_m)
    for trial in range(20):
        sh = rng.uniform(-1, 1, 3) * np.array([0.004, 0.004, 0.004])   # shifts in log10_d, gamma, log10_c
        d, g, c = 10 ** (x[5] + sh[0]), g0 + sh[1], 10 ** (x[2] + sh[2])
        # direct
        acc = np.empty(12)
        L.ef_pair_sums(zn.n_s, zn.offs, zn.p_s2, zn.p_dt, e1["w"], zn.s_m, d, g, c, acc)
        # series (same formulas as etasfast.c taylor_log)
        def tl(M, xx):
            f, f1, f2 = M[0], 0.0, 0.0
            for k in range(1, 11):
                sgn = 1.0 if k % 2 == 1 else -1.0
                f1 += sgn * xx ** (k - 1) * M[k]
                if k >= 2: f2 += sgn * (k - 1) * xx ** (k - 2) * M[k]
                f += sgn * xx ** k * M[k] / k
            return f, f1, f2
        Mi = ms.reshape(zn.n_s, 11); has = np.diff(zn.offs) > 0
        D = d * np.exp(g * zn.s_m); dl = D - D0
        ratio = np.max(np.abs(dl[has]) / (zn.mins2[has] + D0[has]))
        A = np.zeros(6)
        for i in np.nonzero(has)[0]:
            f, f1, f2 = tl(Mi[i], dl[i]); m = zn.s_m[i]
            s_r, s_rr = D[i] * f1, D[i] * f1 + D[i] ** 2 * f2
            A += [f, s_r, m * s_r, s_rr, m * s_rr, m * m * s_rr]
        h, h1, h2 = tl(mt, c - c0)
        ser = np.r_[A, h, h1, -h2]
        if ratio <= 0.025 and abs(c - c0) <= 0.025 * (zn.mindt + c0):
            worst = max(worst, float(np.max(np.abs(ser - acc[:9]) / np.abs(acc[:9]))))
    # M-step: C vs Python Newton from the stored start, using this E-step
    th_start = [th[0], th[1], *(np.asarray(th[2:]) + rng.uniform(-0.02, 0.02, 8))]
    e2 = efit.estep(zn, th_start, pbg)
    t = time.perf_counter(); new_c, ne_c = efit._mstep(zn, th_start, e2, "newton"); tc = time.perf_counter() - t
    t = time.perf_counter(); new_p, ne_p = efit._mstep(zn, th_start, e2, "newton_py"); tp = time.perf_counter() - t
    dx = np.max(np.abs(np.asarray(new_c[2:]) - np.asarray(new_p[2:])))
    print(f"{z:9s} E-step max rel diff vs strict: " + ", ".join(f"{k} {v[0]:.1e}{'' if v[1] else ' NaN-MISMATCH'}" for k, v in r.items())
          + f", n_hat {abs(e1['n_hat'] - e0['n_hat']) / e0['n_hat']:.1e}")
    print(f"          series vs direct pair sums (20 shifted points): worst rel {worst:.1e} | M-step C vs Python: max |dx| {dx:.1e}, "
          f"evals {ne_c} vs {ne_p}, time {tc * 1e3:.1f} vs {tp * 1e3:.1f} ms")
print(efit._STATS)

# %% [80] 2026-12-11 04:28 UTC | Benchmark all 57 zones with the C maximization step (package rule and tight); compare answers with the previous run
import os, sys, json, time, pickle
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
sys.path.insert(0, "etasfast")
import etasfast as ef
efit = sys.modules["etasfast.fit"]
EFD = f"{Z}/etasfast"; K8 = list(ef.PARAMS[2:])
cats = {}
for z in ZN:
    cz = pd.read_csv(f"{Z}/cat_{safe(z)}.csv"); cz["time"] = pd.to_datetime(cz.time); cats[z] = cz[["id", "latitude", "longitude", "time", "magnitude"]]
B = pd.read_csv(f"{Z}/baseline/package_fit_times.csv").set_index("zone")
for label, tol in (("package_rule", 1e-3), ("tight", 1e-6)):
    prev = pickle.load(open(f"{EFD}/fits_{label}.pkl", "rb"))
    for k in efit._STATS: efit._STATS[k] = 0
    rows, fits, moved = [], {}, {}
    for z in ZN:
        zn = ef.Zone(cats[z], zones[z]["coords"], mc=ZMC[z])
        res = ef.fit(zn, THETA0, mode="fast", tol=tol)
        rows.append(dict(zone=z, pairs=zn.n_pairs, prepare_s=zn.prepare_s, invert_s=res["invert_s"], iterations=res["iterations"], n_eval=res["n_eval"]))
        fits[z] = dict(theta=res["theta"], P_background=res["P_background"], t_ids=zn.t_ids, beta=zn.beta, area=zn.area, n_hat=res["n_hat"],
                       iterations=res["iterations"])
        moved[z] = sum(abs(res["theta"][k] - prev[z]["theta"][k]) for k in K8)
    F_ = pd.DataFrame(rows).set_index("zone"); F_.to_csv(f"{EFD}/fit_times_{label}.csv")
    with open(f"{EFD}/fits_{label}.pkl", "wb") as fh:
        pickle.dump(fits, fh)
    tot_pk = (B.prepare_s + B.invert_s).sum(); tot_ef = (F_.prepare_s + F_.invert_s).sum()
    big = "PA\\OK#0"; bp = B.loc[big, "prepare_s"] + B.loc[big, "invert_s"]; bf = F_.loc[big, "prepare_s"] + F_.loc[big, "invert_s"]
    mv = pd.Series(moved).sort_values(ascending=False)
    it_prev = sum(prev[z]["iterations"] for z in ZN)
    print(f"{label:12s}: package {tot_pk:.0f} s vs etasfast {tot_ef:.1f} s (setup {F_.prepare_s.sum():.2f} s) -> {tot_pk / tot_ef:.0f}x | largest zone "
          f"{bp:.0f} s vs {bf:.2f} s -> {bp / bf:.0f}x | EM iterations {F_.iterations.sum()} (before {it_prev}) | {efit._STATS}")
    print(f"   answers moved vs the previous version (sum over 8 parameters): median {mv.median():.1e}, max {mv.iloc[0]:.1e} ({mv.index[0]}), "
          f"next {mv.iloc[1]:.1e} ({mv.index[1]})")

# %% [81] 2026-12-11 04:29 UTC | Instrument the largest zone: passes per M-step, which series limit trips, and cost of a moment pass vs a pair-sum pass
import os, sys, time, pickle
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
sys.path.insert(0, "etasfast")
import etasfast as ef
efit = sys.modules["etasfast.fit"]; L = efit.lib
z = "PA\\OK#0"
cz = pd.read_csv(f"{Z}/cat_{safe(z)}.csv"); cz["time"] = pd.to_datetime(cz.time)
zn = ef.Zone(cz[["id", "latitude", "longitude", "time", "magnitude"]], zones[z]["coords"], mc=ZMC[z])
# replay the EM path, logging per M-step: step sizes, passes, evals, and the series ratios at the new point
theta = [THETA0.get(k) for k in ef.PARAMS]; pbg = np.full(zn.n_t, 0.1)
has = np.diff(zn.offs) > 0
log = []
t_e = t_m = 0.0
for it in range(60):
    t = time.perf_counter(); e = efit.estep(zn, theta, pbg); t_e += time.perf_counter() - t
    pbg = e["P_background"]
    s0 = dict(efit._STATS)
    t = time.perf_counter(); new, ne = efit._mstep(zn, theta, e, "newton"); t_m += time.perf_counter() - t
    ds = {k: efit._STATS[k] - s0[k] for k in s0}
    x0, x1 = np.asarray(theta[2:], float), np.asarray(new[2:], float)
    D0 = 10 ** x0[5] * np.exp(x0[6] * zn.s_m); D1 = 10 ** x1[5] * np.exp(x1[6] * zn.s_m)
    rs = np.max(np.abs(D1 - D0)[has] / (zn.mins2[has] + D0[has]))
    c0, c1 = 10 ** x0[2], 10 ** x1[2]
    rt = abs(c1 - c0) / (zn.mindt + c0)
    diff = efit._conv_diff(theta, new, zn.area * zn.T)
    log.append(dict(it=it + 1, diff=diff, ratio_space=rs, ratio_time=rt, **ds))
    theta = new
    if diff < 1e-3:
        break
Lg = pd.DataFrame(log)
pd.set_option("display.width", 200)
print(Lg.iloc[::3].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
print(f"E-step total {t_e:.2f} s ({t_e / len(Lg) * 1e3:.1f} ms each), M-step total {t_m:.2f} s ({t_m / len(Lg) * 1e3:.1f} ms each); "
      f"passes {Lg['pass'].sum()}, evals {Lg['eval'].sum()}, hessians {Lg['hess'].sum()} over {len(Lg)} steps")
# cost of one moment pass vs one pair-sum pass vs one rest call at the final point
x = np.asarray(theta[2:], float)
ms = np.empty(zn.n_s * 11); mt = np.empty(11); acc = np.empty(9)
def tm(f, n=10):
    f(); t = time.perf_counter()
    for _ in range(n): f()
    return (time.perf_counter() - t) / n * 1e3
w = e["w"]
print(f"moment pass {tm(lambda: L.hot_moments(zn.n_s, zn.offs.ctypes.data, zn.p_s2.ctypes.data, zn.p_dt.ctypes.data, w.ctypes.data, zn.s_m.ctypes.data, 10**x[5], x[6], 10**x[2], ms.ctypes.data, mt.ctypes.data)):.2f} ms | "
      f"pair-sum pass {tm(lambda: L.hot_pair_sums(zn.n_s, zn.offs.ctypes.data, zn.p_s2.ctypes.data, zn.p_dt.ctypes.data, w.ctypes.data, zn.s_m.ctypes.data, 10**x[5], x[6], 10**x[2], acc.ctypes.data)):.2f} ms | "
      f"E-step {tm(lambda: efit.estep(zn, theta, pbg)):.2f} ms | pairs {zn.n_pairs:,}, sources with mins2 == 0: {(zn.mins2[has] == 0).sum()} of {has.sum()}")

# %% [82] 2026-12-11 04:30 UTC | Time the hot loops (E-step, moment pass, pair-sum pass) at 256-bit vs 512-bit vectors on the largest zone and check they agree
import os, sys, time, pickle, ctypes
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
sys.path.insert(0, "etasfast")
import etasfast as ef
efit = sys.modules["etasfast.fit"]; core = sys.modules["etasfast.core"]
fits = pickle.load(open(f"{Z}/etasfast/fits_package_rule.pkl", "rb"))
z = "PA\\OK#0"
cz = pd.read_csv(f"{Z}/cat_{safe(z)}.csv"); cz["time"] = pd.to_datetime(cz.time)
zn = ef.Zone(cz[["id", "latitude", "longitude", "time", "magnitude"]], zones[z]["coords"], mc=ZMC[z])
th = [fits[z]["theta"][k] for k in ef.PARAMS]; pbg = fits[z]["P_background"]
x = np.asarray(th[2:], float)
def bind(path):
    l = ctypes.CDLL(path)
    vp, ci, cd = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
    l.hot_moments.argtypes = [ci, vp, vp, vp, vp, vp, cd, cd, cd, vp, vp]
    l.hot_pair_sums.argtypes = [ci, vp, vp, vp, vp, vp, cd, cd, cd, vp]
    l.ef_estep_fast.restype = cd
    l.ef_estep_fast.argtypes = core.lib.ef_estep_fast.argtypes
    return l
def tm(f, n=10):
    f(); t = time.perf_counter()
    for _ in range(n): f()
    return (time.perf_counter() - t) / n * 1e3
res = {}
for W in (256, 512):
    l = bind(f"/tmp/efvw/lib{W}.so")
    efit.lib = l
    e = efit.estep(zn, th, pbg)
    ms = np.empty(zn.n_s * 11); mt = np.empty(11); acc = np.empty(9)
    w = e["w"]
    t_e = tm(lambda: efit.estep(zn, th, pbg))
    t_m = tm(lambda: l.hot_moments(zn.n_s, zn.offs.ctypes.data, zn.p_s2.ctypes.data, zn.p_dt.ctypes.data, w.ctypes.data, zn.s_m.ctypes.data, 10**x[5], x[6], 10**x[2], ms.ctypes.data, mt.ctypes.data))
    t_p = tm(lambda: l.hot_pair_sums(zn.n_s, zn.offs.ctypes.data, zn.p_s2.ctypes.data, zn.p_dt.ctypes.data, w.ctypes.data, zn.s_m.ctypes.data, 10**x[5], x[6], 10**x[2], acc.ctypes.data))
    res[W] = dict(w=w.copy(), lhat=e["lhat"].copy(), pbg=e["P_background"].copy(), ms=ms.copy(), mt=mt.copy(), acc=acc.copy())
    print(f"{W}-bit: E-step {t_e:.1f} ms | moment pass {t_m:.1f} ms | pair-sum pass {t_p:.1f} ms")
efit.lib = core.lib
for k in res[256]:
    a, b = res[256][k], res[512][k]
    ok = np.isfinite(a) & np.isfinite(b) & (np.abs(a) > 0)
    print(f"  {k}: max rel diff 512 vs 256 = {np.max(np.abs(a[ok] - b[ok]) / np.abs(a[ok])):.1e}")

# %% [83] 2026-12-11 04:32 UTC | Recheck: fused E-step vs strict reference, E-step moments vs a separate moment pass, C M-step vs Python M-step
import os, sys, time, pickle, ctypes
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
sys.path.insert(0, "etasfast")
import etasfast as ef
efit = sys.modules["etasfast.fit"]; L = efit.lib
fits = pickle.load(open(f"{Z}/etasfast/fits_package_rule.pkl", "rb"))
rng = np.random.default_rng(2)
def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b) & (np.abs(b) > 0)
    return float(np.max(np.abs(a[ok] - b[ok]) / np.abs(b[ok]))), np.array_equal(np.isnan(a), np.isnan(b))
for z in ["NA/RI#0", "PA\\OK#0", "EU/AF#0", "AS/AF#0"]:
    cz = pd.read_csv(f"{Z}/cat_{safe(z)}.csv"); cz["time"] = pd.to_datetime(cz.time)
    zn = ef.Zone(cz[["id", "latitude", "longitude", "time", "magnitude"]], zones[z]["coords"], mc=ZMC[z])
    th = [fits[z]["theta"][k] for k in ef.PARAMS]; pbg = fits[z]["P_background"]
    n_s, n_t, n_p = zn.n_s, zn.n_t, zn.n_pairs
    w0, lh0 = np.empty(n_p), np.empty(n_s); mu, tot, pb0, pind, pt0 = (np.empty(n_t) for _ in range(5)); ih = ctypes.c_double()
    nh0 = L.ef_estep(n_s, zn.offs, zn.p_tgt, zn.p_s2, zn.p_dt, zn.s_m, zn.xi, zn.s_tgt, n_t, zn.zeta, np.ascontiguousarray(pbg, float), 1, zn.bw_sq,
                     zn.T, 0.0, None, 0.0, np.ascontiguousarray(th[2:], float), w0, lh0, mu, tot, pb0, pind, pt0, ctypes.byref(ih))
    e = efit.estep(zn, th, pbg)
    x = np.asarray(th[2:], float)
    ms = np.empty(n_s * 11); mt = np.empty(11)
    L.hot_moments(n_s, zn.offs.ctypes.data, zn.p_s2.ctypes.data, zn.p_dt.ctypes.data, e["w"].ctypes.data, zn.s_m.ctypes.data, 10 ** x[5], x[6], 10 ** x[2],
                  ms.ctypes.data, mt.ctypes.data)
    out = [f"{k} {rel(a, b)[0]:.1e}{'' if rel(a, b)[1] else ' NaN-MISMATCH'}" for k, a, b in
           (("w", e["w"], w0), ("lhat", e["lhat"], lh0), ("P_bg", e["P_background"], pb0), ("P_trig", e["P_triggered"], pt0))]
    out.append(f"moments vs separate pass {max(rel(e['ms'], ms)[0], rel(e['mt'], mt)[0]):.1e}")
    th_start = [th[0], th[1], *(np.asarray(th[2:]) + rng.uniform(-0.003, 0.003, 8))]
    e2 = efit.estep(zn, th_start, pbg)
    s0 = dict(efit._STATS)
    new_c, ne_c = efit._mstep(zn, th_start, e2, "newton")
    passes = efit._STATS["pass"] - s0["pass"]
    new_p, ne_p = efit._mstep(zn, th_start, e2, "newton_py")
    out.append(f"M-step C vs Python |dx| {np.max(np.abs(np.asarray(new_c[2:]) - np.asarray(new_p[2:]))):.1e} (evals {ne_c} vs {ne_p}, extra passes {passes})")
    print(f"{z:9s} " + " | ".join(out))

# %% [84] 2026-12-11 04:33 UTC | Benchmark all 57 zones again (package rule and tight) with 512-bit loops and the fused pass; compare answers
import os, sys, json, time, pickle
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
sys.path.insert(0, "etasfast")
import etasfast as ef
efit = sys.modules["etasfast.fit"]
EFD = f"{Z}/etasfast"; K8 = list(ef.PARAMS[2:])
cats = {}
for z in ZN:
    cz = pd.read_csv(f"{Z}/cat_{safe(z)}.csv"); cz["time"] = pd.to_datetime(cz.time); cats[z] = cz[["id", "latitude", "longitude", "time", "magnitude"]]
B = pd.read_csv(f"{Z}/baseline/package_fit_times.csv").set_index("zone")
for label, tol in (("package_rule", 1e-3), ("tight", 1e-6)):
    prev = pickle.load(open(f"{EFD}/fits_{label}.pkl", "rb"))
    for k in efit._STATS: efit._STATS[k] = 0
    rows, fits, moved = [], {}, {}
    for z in ZN:
        zn = ef.Zone(cats[z], zones[z]["coords"], mc=ZMC[z])
        res = ef.fit(zn, THETA0, mode="fast", tol=tol)
        rows.append(dict(zone=z, pairs=zn.n_pairs, prepare_s=zn.prepare_s, invert_s=res["invert_s"], iterations=res["iterations"], n_eval=res["n_eval"]))
        fits[z] = dict(theta=res["theta"], P_background=res["P_background"], t_ids=zn.t_ids, beta=zn.beta, area=zn.area, n_hat=res["n_hat"],
                       iterations=res["iterations"])
        moved[z] = sum(abs(res["theta"][k] - prev[z]["theta"][k]) for k in K8)
    F_ = pd.DataFrame(rows).set_index("zone"); F_.to_csv(f"{EFD}/fit_times_{label}.csv")
    with open(f"{EFD}/fits_{label}.pkl", "wb") as fh:
        pickle.dump(fits, fh)
    tot_pk = (B.prepare_s + B.invert_s).sum(); tot_ef = (F_.prepare_s + F_.invert_s).sum()
    big = "PA\\OK#0"; bp = B.loc[big, "prepare_s"] + B.loc[big, "invert_s"]; bf = F_.loc[big, "prepare_s"] + F_.loc[big, "invert_s"]
    mv = pd.Series(moved).sort_values(ascending=False)
    per = (B.prepare_s + B.invert_s) / (F_.prepare_s + F_.invert_s)
    print(f"{label:12s}: package {tot_pk:.0f} s vs etasfast {tot_ef:.1f} s (setup {F_.prepare_s.sum():.2f} s) -> {tot_pk / tot_ef:.0f}x | largest zone "
          f"{bp:.0f} s vs {bf:.2f} s -> {bp / bf:.0f}x | per-zone speedup median {per.median():.0f}x, range {per.min():.0f}-{per.max():.0f}x | "
          f"EM iterations {F_.iterations.sum()} | {efit._STATS}")
    print(f"   answers moved vs the previous version: median {mv.median():.1e}, max {mv.iloc[0]:.1e} ({mv.index[0]}), next {mv.iloc[1]:.1e} ({mv.index[1]})")

# %% [85] 2026-12-11 04:34 UTC | Locate the ETH etas package's inversion module and list its methods
import etas.inversion as inv, inspect, re
src = inspect.getsource(inv)
print(inv.__file__)
for m in re.finditer(r"^(\s*)(def |class )(\w+)\(([^)]*)\)", src, re.M):
    if m.group(3) in ("ETASParameterCalculation", "prepare", "invert", "expectation_step", "optimize_parameters", "__init__", "calculate_distances",
                      "neg_log_likelihood", "_convergence_difference"):
        print(m.group(1) + m.group(2) + m.group(3) + "(" + m.group(4)[:150] + ")")
i = src.find("def invert(")
print(src[i:i + 3200])

# %% [86] 2026-12-11 04:34 UTC | Read the package's expectation step to see where it takes the previous background probabilities
import etas.inversion as inv, inspect
src = inspect.getsource(inv.ETASParameterCalculation.expectation_step)
print(src[:6000])
s2 = inspect.getsource(inv.ETASParameterCalculation.optimize_parameters)
print(s2[:2500])
p = inspect.getsource(inv.ETASParameterCalculation.prepare)
i = p.find("P_background"); print("prepare:", p[max(0, i - 600):i + 400])

# %% [87] 2026-12-11 04:35 UTC | Compare the stored strong-ETAS package fits (FITS) with the baseline package fits; check they share one config
import os, json, glob
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
B = pd.read_csv(f"{Z}/baseline/package_fit_times.csv").set_index("zone")
print("baseline columns:", list(B.columns)[:20])
z = "NA/RI#0"
pj = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json"))
print({k: (v if not isinstance(v, (dict, list)) else type(v).__name__) for k, v in pj.items() if k not in ("final_parameters",)})
print("final:", pj["final_parameters"])
print("theta_0:", pj.get("theta_0"))
K8 = ["log10_k0", "a", "log10_c", "omega", "log10_tau", "log10_d", "gamma", "rho"]
d = []
for z in ZN:
    f = f"{FITS}/parameters_{safe(z)}_freebg_full.json"
    if not os.path.exists(f): d.append(np.nan); continue
    fp = json.load(open(f))["final_parameters"]
    d.append(sum(abs(fp[k] - B.loc[z, k]) for k in K8) if all(k in B.columns for k in K8) else np.nan)
d = pd.Series(d, index=ZN)
print("FITS vs baseline, summed |diff| over 8 params: max", d.max(), "n_nonzero", int((d > 1e-12).sum()), "of", d.notna().sum())
print(sorted(glob.glob(f"{FITS}/trig_and_bg_probs_{safe('NA/RI#0')}*"))[:3])
tb = pd.read_csv(sorted(glob.glob(f"{FITS}/trig_and_bg_probs_{safe('NA/RI#0')}*"))[0]); print(tb.columns.tolist(), len(tb))

# %% [88] 2026-12-11 04:36 UTC | Validation dry run on one zone: reference fixed point, package one-step tests, quake-by-quake E-step comparison
import os, sys, json, time, pickle, logging
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
sys.path.insert(0, "etasfast")
import etasfast as ef
efit = sys.modules["etasfast.fit"]
import etas.inversion as inv
logging.getLogger("etas").setLevel(logging.WARNING)
for nm in list(logging.root.manager.loggerDict):
    if nm.startswith("etas"): logging.getLogger(nm).setLevel(logging.WARNING)
EFD = f"{Z}/etasfast"; K8 = list(ef.PARAMS[2:])
B = pd.read_csv(f"{Z}/baseline/package_fit_times.csv").set_index("zone")
FT = pickle.load(open(f"{EFD}/fits_tight.pkl", "rb")); FR = pickle.load(open(f"{EFD}/fits_package_rule.pkl", "rb"))
L1 = lambda a, b: float(sum(abs(a[k] - b[k]) for k in K8))

def package_calc(cz, z):
    md = dict(catalog=cz, shape_coords=zones[z]["coords"], auxiliary_start="1990-01-01 00:00:00", timewindow_start="2000-01-01 00:00:00",
              timewindow_end="2020-01-01 00:00:00", delta_m=0.1, coppersmith_multiplier=100, theta_0=THETA0, max_iterations=500,
              mc=ZMC[z], free_background=True, bw_sq=900.0)
    calc = inv.ETASParameterCalculation(md)
    calc.prepare()
    return calc

def package_step(calc, theta_dict, pbg_by_row):
    """one package EM step from (theta, previous P_background); pbg_by_row: Series indexed like calc.target_events"""
    calc.target_events["P_background"] = pbg_by_row.reindex(calc.target_events.index).to_numpy()
    th = inv.parameter_dict2array(theta_dict)
    pij, te, se, n_hat, i_hat = calc.expectation_step(th, calc.m_ref - calc.delta_m / 2)
    calc.pij, calc.target_events, calc.source_events, calc.n_hat, calc.i_hat = pij, te, se, n_hat, i_hat
    new = calc.optimize_parameters(th)
    return inv.parameter_array2dict(new), te, se, n_hat

z = "NA/RI#0"
cz = pd.read_csv(f"{Z}/cat_{safe(z)}.csv"); cz["time"] = pd.to_datetime(cz.time)
cat = cz[["id", "latitude", "longitude", "time", "magnitude"]]
zn = ef.Zone(cat, zones[z]["coords"], mc=ZMC[z])
t = time.perf_counter(); ref = ef.fit(zn, THETA0, mode="fast", tol=1e-10, max_iterations=3000); t_ref = time.perf_counter() - t
th_star = ref["theta"]; pbg_star = ref["P_background"]
calc = package_calc(cat, z)
print("package target index sample:", calc.target_events.index[:5].tolist(), "| etasfast t_ids sample:", zn.t_ids[:5].tolist(), "| n targets", len(calc.target_events), zn.n_t)
pbg_s = pd.Series(pbg_star, index=zn.t_ids)
new_pk, te, se, nh = package_step(calc, th_star, pbg_s)
e_ef = efit.estep(zn, [th_star[k] for k in ef.PARAMS], pbg_star, moments=False)
dP = np.nanmax(np.abs(te["P_background"].reindex(zn.t_ids).to_numpy() - e_ef["P_background"]))
print(f"reference fit: {ref['iterations']} iterations, {t_ref:.2f} s, last steps {['%.1e' % h for h in ref['history'][-3:]]}")
print(f"package E-step vs etasfast at the reference: max |dP_background| {dP:.1e}, n_hat {nh:.10g} vs {e_ef['n_hat']:.10g}")
print(f"one package step from the reference moves it by {L1(new_pk, th_star):.2e}")
print("distances to the reference: etasfast tight", f"{L1(FT[z]['theta'], th_star):.1e}", "| etasfast package rule", f"{L1(FR[z]['theta'], th_star):.1e}",
      "| baseline package", f"{L1(B.loc[z], th_star):.1e}")
pj = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json")); tb = pd.read_csv(f"{FITS}/trig_and_bg_probs_{safe(z)}_freebg_full.csv")
id2row = pd.Series(cat.index, index=cat["id"])
pbg_F = pd.Series(tb.P_background.to_numpy(), index=id2row.reindex(tb["id"]).to_numpy())
print("FITS P_background rows matched:", pbg_F.index.notna().sum(), "of", len(tb))
new_F, _, _, _ = package_step(calc, pj["final_parameters"], pbg_F)
print(f"stored study fit: distance to reference {L1(pj['final_parameters'], th_star):.1e}; one package step from it moves it by {L1(new_F, pj['final_parameters']):.2e}")

# %% [89] 2026-12-11 04:36 UTC | Validate all 57 zones: reference fixed points, distances of each answer, package one-step tests, quake-by-quake E-step agreement
import os, sys, json, time, pickle, logging
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
THETA0 = {"log10_mu": -6.5, "log10_k0": -0.7, "a": 1.8, "log10_c": -2.0, "omega": 0.0, "log10_tau": 3.5, "log10_d": 2.0, "gamma": 1.0, "rho": 0.6}
sys.path.insert(0, "etasfast")
import etasfast as ef
efit = sys.modules["etasfast.fit"]
import etas.inversion as inv
for nm in list(logging.root.manager.loggerDict):
    if nm.startswith("etas"): logging.getLogger(nm).setLevel(logging.WARNING)
EFD = f"{Z}/etasfast"; K8 = list(ef.PARAMS[2:])
B = pd.read_csv(f"{Z}/baseline/package_fit_times.csv").set_index("zone")
FT = pickle.load(open(f"{EFD}/fits_tight.pkl", "rb")); FR = pickle.load(open(f"{EFD}/fits_package_rule.pkl", "rb"))
L1 = lambda a, b: float(sum(abs(a[k] - b[k]) for k in K8))

def package_calc(cz, z):
    md = dict(catalog=cz, shape_coords=zones[z]["coords"], auxiliary_start="1990-01-01 00:00:00", timewindow_start="2000-01-01 00:00:00",
              timewindow_end="2020-01-01 00:00:00", delta_m=0.1, coppersmith_multiplier=100, theta_0=THETA0, max_iterations=500,
              mc=ZMC[z], free_background=True, bw_sq=900.0)
    calc = inv.ETASParameterCalculation(md); calc.prepare(); return calc

def package_step(calc, theta_dict, pbg_by_row):
    calc.target_events["P_background"] = pbg_by_row.reindex(calc.target_events.index).to_numpy()
    th = inv.parameter_dict2array(theta_dict)
    pij, te, se, n_hat, i_hat = calc.expectation_step(th, calc.m_ref - calc.delta_m / 2)
    calc.pij, calc.target_events, calc.source_events, calc.n_hat, calc.i_hat = pij, te, se, n_hat, i_hat
    return inv.parameter_array2dict(calc.optimize_parameters(th)), te, se, n_hat

rows, refs = [], {}
t_all = time.perf_counter()
for z in ZN:
    cz = pd.read_csv(f"{Z}/cat_{safe(z)}.csv"); cz["time"] = pd.to_datetime(cz.time)
    cat = cz[["id", "latitude", "longitude", "time", "magnitude"]]
    zn = ef.Zone(cat, zones[z]["coords"], mc=ZMC[z])
    t = time.perf_counter(); ref = ef.fit(zn, THETA0, mode="fast", tol=1e-10, max_iterations=3000); t_ref = time.perf_counter() - t
    ths, pbs = ref["theta"], ref["P_background"]
    refs[z] = dict(theta=ths, P_background=pbs, t_ids=zn.t_ids, iterations=ref["iterations"], last=ref["history"][-1])
    calc = package_calc(cat, z)
    new_pk, te, se, nh = package_step(calc, ths, pd.Series(pbs, index=zn.t_ids))
    e_ef = efit.estep(zn, [ths[k] for k in ef.PARAMS], pbs, moments=False)
    pk_pb = te["P_background"].reindex(zn.t_ids).to_numpy()
    same_nan = bool(np.array_equal(np.isnan(pk_pb), np.isnan(e_ef["P_background"])))
    dP = float(np.nanmax(np.abs(pk_pb - e_ef["P_background"])))
    pk_lh = se["l_hat"].reindex(zn.catalog.index).to_numpy() if "l_hat" in se else np.full(zn.n_s, np.nan)
    ok = np.isfinite(pk_lh)
    dl = float(np.max(np.abs(pk_lh[ok] - e_ef["lhat"][ok]))) if ok.any() else np.nan
    pj = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json")); tb = pd.read_csv(f"{FITS}/trig_and_bg_probs_{safe(z)}_freebg_full.csv")
    id2row = pd.Series(cat.index, index=cat["id"])
    pbg_F = pd.Series(tb.P_background.to_numpy(), index=id2row.reindex(tb["id"]).to_numpy())
    new_F, _, _, _ = package_step(calc, pj["final_parameters"], pbg_F)
    rows.append(dict(zone=z, ref_iterations=ref["iterations"], ref_last_step=ref["history"][-1], ref_s=t_ref,
                     pkg_step_from_ref=L1(new_pk, ths), estep_max_dPbg=dP, estep_nan_pattern_same=same_nan, estep_max_dlhat=dl,
                     n_hat_rel=abs(nh - e_ef["n_hat"]) / e_ef["n_hat"],
                     d_etasfast_tight=L1(FT[z]["theta"], ths), d_etasfast_rule=L1(FR[z]["theta"], ths),
                     d_package_baseline=L1(B.loc[z], ths), d_package_study=L1(pj["final_parameters"], ths),
                     pkg_step_from_study=L1(new_F, pj["final_parameters"]),
                     dPbg_tight_vs_ref=float(np.nanmax(np.abs(FT[z]["P_background"] - pbs))),
                     dPbg_study_vs_ref=float(np.nanmax(np.abs(pbg_F.reindex(zn.t_ids).to_numpy() - pbs)))))
V = pd.DataFrame(rows).set_index("zone")
V.to_csv(f"{EFD}/validation_fixed_point.csv")
with open(f"{EFD}/reference_fits.pkl", "wb") as fh:
    pickle.dump(refs, fh)
print(f"done in {time.perf_counter() - t_all:.0f} s")
q = lambda s: f"median {s.median():.1e}, max {s.max():.1e}"
print("package E-step vs etasfast at the reference, quake by quake: |dP_background|", q(V.estep_max_dPbg), "| |dl_hat|", q(V.estep_max_dlhat),
      "| NaN patterns identical in", int(V.estep_nan_pattern_same.sum()), "of", len(V), "| n_hat rel", q(V.n_hat_rel))
print("reference fits: last plain-EM step", q(V.ref_last_step), "| iterations median", V.ref_iterations.median(), "max", V.ref_iterations.max())
print("one package EM step from the reference moves it by:", q(V.pkg_step_from_ref))
print("one package EM step from the stored study fit moves it by:", q(V.pkg_step_from_study))
for c in ("d_etasfast_tight", "d_etasfast_rule", "d_package_baseline", "d_package_study"):
    print(f"distance to the reference, {c[2:]}: {q(V[c])}")
print("etasfast package-rule answer closer to the reference than the package's own (baseline):", int((V.d_etasfast_rule < V.d_package_baseline).sum()), "of", len(V),
      "| tight closer than baseline:", int((V.d_etasfast_tight < V.d_package_baseline).sum()))
print("P_background, max |diff| from the reference: etasfast tight", q(V.dPbg_tight_vs_ref), "| stored study fit", q(V.dPbg_study_vs_ref))
print(V.sort_values("d_etasfast_tight", ascending=False).head(6)[["ref_iterations", "ref_last_step", "d_etasfast_tight", "d_etasfast_rule", "d_package_baseline", "pkg_step_from_ref"]].to_string(float_format=lambda v: f"{v:.2e}"))

# %% [90] 2026-12-11 04:39 UTC | Inspect the zones where answers differ most from the reference: basin differences and slow convergence
import os, sys, pickle
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
EFD = f"{Z}/etasfast"
V = pd.read_csv(f"{EFD}/validation_fixed_point.csv").set_index("zone")
pd.set_option("display.width", 220)
cols = ["ref_iterations", "ref_s", "d_etasfast_tight", "d_etasfast_rule", "d_package_baseline", "d_package_study", "pkg_step_from_study"]
print(V.sort_values("d_package_baseline", ascending=False).head(5)[cols].to_string(float_format=lambda v: f"{v:.2e}"))
print()
for thr in (1e-5, 1e-4, 1e-3, 1e-2):
    print(f"zones with etasfast tight farther than {thr:g} from the reference: {(V.d_etasfast_tight > thr).sum()} | package baseline: {(V.d_package_baseline > thr).sum()}")
print("reference fits total time", round(V.ref_s.sum(), 1), "s")
K8 = ["log10_k0", "a", "log10_c", "omega", "log10_tau", "log10_d", "gamma", "rho"]
B = pd.read_csv(f"{Z}/baseline/package_fit_times.csv").set_index("zone")
R = pickle.load(open(f"{EFD}/reference_fits.pkl", "rb")); FR = pickle.load(open(f"{EFD}/fits_package_rule.pkl", "rb"))
z = V.d_package_baseline.idxmax()
print(f"\n{z}: parameters")
print(pd.DataFrame({"reference": [R[z]["theta"][k] for k in K8], "etasfast_rule": [FR[z]["theta"][k] for k in K8],
                    "package_baseline": [B.loc[z, k] for k in K8]}, index=K8).to_string(float_format=lambda v: f"{v:.4f}"))
print("package baseline iterations", B.loc[z, "iterations"], "| etasfast rule iterations", FR[z]["iterations"], "| reference iterations", R[z]["iterations"])

# %% [91] 2026-12-11 04:39 UTC | Scoring: time the current weekly scorer vs the C one on all 57 zones, compare every score row and target gain, and recompute the headline gains
import os, sys, json, time
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
sys.path.insert(0, "etasfast"); sys.path.insert(0, "etasfast/bench")
import etasfast as ef
from score_fast import score_zone_fast
g = globals()
EFD = f"{Z}/etasfast"
res = []
old_all, new_all = {}, {}
for z in ZN:
    pj = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json"))
    t = time.perf_counter(); szn = StrongZone(z, pj, FITS); bzn = BasicZone(z, basic["full"]); t_build = time.perf_counter() - t
    t = time.perf_counter(); ro, do = score_zone_final(z, pj, FITS); t_old = time.perf_counter() - t
    t = time.perf_counter(); rn, dn = score_zone_fast(z, pj, FITS, g); t_new = time.perf_counter() - t
    st = json.load(open(f"{SC}/{safe(z)}.json"))
    def maxrel(a_rows, b_rows, keys):
        m = 0.0
        for ra, rb in zip(a_rows, b_rows):
            for k in keys:
                x, y = ra[k], rb[k]
                m = max(m, abs(x - y) / max(abs(y), 1e-300)) if (x != y) else m
        return m
    kr = ["ll_strong", "ll_basic", "exp_strong", "exp_basic", "exp_ref"]; kd = ["gain_strong", "gain_basic"]
    res.append(dict(zone=z, t_build=t_build, t_old=t_old, t_new=t_new,
                    rows_new_vs_old=maxrel(rn, ro, kr), det_new_vs_old=maxrel(dn, do, kd) if do else 0.0,
                    rows_old_vs_stored=maxrel(ro, st["rows"], kr), det_old_vs_stored=maxrel(do, st["det"], kd) if do else 0.0,
                    n_rows=len(rn), n_det=len(dn), same_n=(len(rn) == len(st["rows"]) and len(dn) == len(st["det"]))))
    old_all[z], new_all[z] = (ro, do), (rn, dn)
S = pd.DataFrame(res).set_index("zone")
S.to_csv(f"{EFD}/scoring_check.csv")
print(f"current scorer {S.t_old.sum():.1f} s | C scorer {S.t_new.sum():.1f} s -> {S.t_old.sum() / S.t_new.sum():.0f}x | "
      f"of which building the zone models (same code in both) {S.t_build.sum():.1f} s")
print(f"week loops alone: current {S.t_old.sum() - S.t_build.sum():.1f} s vs C {S.t_new.sum() - S.t_build.sum():.2f} s")
print(f"max relative difference, C vs current: score rows {S.rows_new_vs_old.max():.1e}, per-quake gains {S.det_new_vs_old.max():.1e}")
print(f"max relative difference, current rerun vs stored: rows {S.rows_old_vs_stored.max():.1e}, gains {S.det_old_vs_stored.max():.1e}; row/target counts identical in {S.same_n.sum()} of {len(S)}")
def gains(allres):
    rows = pd.DataFrame([r for z in ZN for r in allres[z][0]])
    out = {}
    for Mt in (6.0, 7.0):
        sel = rows[(rows.Mt == Mt) & (rows.period == "2020-2026")]
        out[Mt] = float(np.exp((sel.ll_strong.sum() - sel.ll_basic.sum()) / sel.n.sum()))
    return out
print("strong vs basic ETAS, 2020-2026, gain per quake (current scorer):", {k: round(v, 3) for k, v in gains(old_all).items()},
      "| C scorer:", {k: round(v, 3) for k, v in gains(new_all).items()})

# %% [92] 2026-12-11 04:40 UTC | Scoring: time the current weekly scorer vs the C one on all 57 zones, compare every score row and target gain, and recompute the headline gains
import os, sys, json, time
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
sys.path.insert(0, "etasfast"); sys.path.insert(0, "etasfast/bench")
import etasfast as ef
from score_fast import score_zone_fast
g = globals()
EFD = f"{Z}/etasfast"
res = []
old_all, new_all = {}, {}
def maxrel(a_rows, b_rows, keys):
    m = 0.0
    for ra, rb in zip(a_rows, b_rows):
        for k in keys:
            x, y = ra[k], rb[k]
            if x != y:
                m = max(m, abs(x - y) / max(abs(y), 1e-300))
    return m
kr = ["ll_strong", "ll_basic", "exp_strong", "exp_basic", "exp_ref"]; kd = ["gain_strong", "gain_basic"]
for z in ZN:
    pj = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json"))
    t = time.perf_counter(); szn = StrongZone(z, pj, FITS); bzn = BasicZone(z, basic["full"]); t_build = time.perf_counter() - t
    t = time.perf_counter(); ro, do = score_zone_final(z, pj, FITS); t_old = time.perf_counter() - t
    t = time.perf_counter(); rn, dn = score_zone_fast(z, pj, FITS, g); t_new = time.perf_counter() - t
    stored = json.load(open(f"{SC}/{safe(z)}.json"))
    res.append(dict(zone=z, t_build=t_build, t_old=t_old, t_new=t_new,
                    rows_new_vs_old=maxrel(rn, ro, kr), det_new_vs_old=maxrel(dn, do, kd),
                    rows_old_vs_stored=maxrel(ro, stored["rows"], kr), det_old_vs_stored=maxrel(do, stored["det"], kd),
                    n_rows=len(rn), n_det=len(dn), same_n=(len(rn) == len(stored["rows"]) and len(dn) == len(stored["det"]))))
    old_all[z], new_all[z] = (ro, do), (rn, dn)
S = pd.DataFrame(res).set_index("zone")
S.to_csv(f"{EFD}/scoring_check.csv")
print(f"current scorer {S.t_old.sum():.1f} s | C scorer {S.t_new.sum():.1f} s -> {S.t_old.sum() / S.t_new.sum():.0f}x | "
      f"of which building the zone models (same code in both) {S.t_build.sum():.1f} s")
print(f"week loops alone: current {S.t_old.sum() - S.t_build.sum():.1f} s vs C {S.t_new.sum() - S.t_build.sum():.2f} s")
print(f"max relative difference, C vs current: score rows {S.rows_new_vs_old.max():.1e}, per-quake gains {S.det_new_vs_old.max():.1e}")
print(f"max relative difference, current rerun vs stored: rows {S.rows_old_vs_stored.max():.1e}, gains {S.det_old_vs_stored.max():.1e}; row/target counts identical in {S.same_n.sum()} of {len(S)}")
def gains(allres):
    rows = pd.DataFrame([r for z in ZN for r in allres[z][0]])
    out = {}
    for Mt in (6.0, 7.0):
        sel = rows[(rows.Mt == Mt) & (rows.period == "2020-2026")]
        out[Mt] = float(np.exp((sel.ll_strong.sum() - sel.ll_basic.sum()) / sel.n.sum()))
    return out
print("strong vs basic ETAS, 2020-2026, gain per quake (current scorer):", {k: round(v, 3) for k, v in gains(old_all).items()},
      "| C scorer:", {k: round(v, 3) for k, v in gains(new_all).items()})

# %% [93] 2026-12-11 04:45 UTC | Profile the C scorer: week loops (strong, basic) vs model building parts, on all zones
import os, sys, json, time, cProfile, pstats, io
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
sys.path.insert(0, "etasfast"); sys.path.insert(0, "etasfast/bench")
import etasfast as ef
from etasfast import forecast as efc
from score_fast import score_zone_fast
g = globals()
tt = dict(strong=0.0, basic=0.0, cascade=0.0)
nev = {}
for z in ZN:
    pj = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json"))
    szn = StrongZone(z, pj, FITS); bzn = BasicZone(z, basic["full"])
    c_, om, tau = szn.tp
    t = time.perf_counter(); Ds = efc.strong_weeks(sw, szn.tj, szn.prod, c_, om, tau, szn.bg_day, NB=NB); tt["strong"] += time.perf_counter() - t
    b = bzn.b
    t = time.perf_counter(); Db = efc.basic_weeks(sw, bzn.tj, bzn.w, b["K"], b["c"], b["p"], bzn.mu, NB=NB); tt["basic"] += time.perf_counter() - t
    t = time.perf_counter(); efc.cascade(szn.IA, Ds); efc.cascade(bzn.IA, Db); tt["cascade"] += time.perf_counter() - t
    nev[z] = len(szn.tj)
print({k: round(v, 2) for k, v in tt.items()}, "| events per zone: median", int(np.median(list(nev.values()))), "max", max(nev.values()), "total", sum(nev.values()))
pr = cProfile.Profile(); pr.enable()
for z in ZN:
    pj = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json"))
    score_zone_fast(z, pj, FITS, g)
pr.disable()
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(14); print(s.getvalue()[:3500])

# %% [94] 2026-12-11 04:49 UTC | Re-time the C scorer on all 57 zones and compare every score with the stored ones (identical to the current scorer's rerun)
import os, sys, json, time, importlib
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
sys.path.insert(0, "etasfast"); sys.path.insert(0, "etasfast/bench")
import etasfast as ef
import score_fast; importlib.reload(score_fast)
g = globals()
EFD = f"{Z}/etasfast"
S0 = pd.read_csv(f"{EFD}/scoring_check.csv").set_index("zone")
kr = ["ll_strong", "ll_basic", "exp_strong", "exp_basic", "exp_ref"]; kd = ["gain_strong", "gain_basic"]
def maxrel(a_rows, b_rows, keys):
    m = 0.0
    for ra, rb in zip(a_rows, b_rows):
        for k in keys:
            x, y = ra[k], rb[k]
            if x != y:
                m = max(m, abs(x - y) / max(abs(y), 1e-300))
    return m
# warm-up (library load, first-call costs), then the timed pass
score_fast.score_zone_fast(ZN[0], json.load(open(f"{FITS}/parameters_{safe(ZN[0])}_freebg_full.json")), FITS, g)
res, allr = [], {}
t_all = time.perf_counter()
for z in ZN:
    pj = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json"))
    t = time.perf_counter(); rn, dn = score_fast.score_zone_fast(z, pj, FITS, g); tn = time.perf_counter() - t
    stored = json.load(open(f"{SC}/{safe(z)}.json"))
    res.append(dict(zone=z, t_new=tn, rows=maxrel(rn, stored["rows"], kr), det=maxrel(dn, stored["det"], kd),
                    same_n=len(rn) == len(stored["rows"]) and len(dn) == len(stored["det"])))
    allr[z] = rn
T_new = time.perf_counter() - t_all
S = pd.DataFrame(res).set_index("zone")
S0["t_new_v2"] = S.t_new; S0["rows_v2_vs_stored"] = S.rows; S0["det_v2_vs_stored"] = S.det
S0.to_csv(f"{EFD}/scoring_check.csv")
print(f"current scorer {S0.t_old.sum():.1f} s (measured before) | C scorer now {T_new:.2f} s -> {S0.t_old.sum() / T_new:.0f}x "
      f"(first C version {S0.t_new.sum():.1f} s)")
print(f"max relative difference vs stored scores: rows {S.rows.max():.1e}, per-quake gains {S.det.max():.1e}; counts identical in {S.same_n.sum()} of {len(S)}")
rows = pd.DataFrame([r for z in ZN for r in allr[z]])
for Mt in (6.0, 7.0):
    sel = rows[(rows.Mt == Mt) & (rows.period == "2020-2026")]
    print(f"M{Mt:.0f}+ 2020-2026 gain per quake, strong vs basic: {np.exp((sel.ll_strong.sum() - sel.ll_basic.sum()) / sel.n.sum()):.4f}")

# %% [95] 2026-12-11 04:49 UTC | Profile the improved C scorer to see what remains
import os, sys, json, time, cProfile, pstats, io
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
sys.path.insert(0, "etasfast"); sys.path.insert(0, "etasfast/bench")
import etasfast as ef
import score_fast
g = globals()
score_fast.score_zone_fast(ZN[0], json.load(open(f"{FITS}/parameters_{safe(ZN[0])}_freebg_full.json")), FITS, g)
pr = cProfile.Profile(); pr.enable()
for z in ZN:
    score_fast.score_zone_fast(z, json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json")), FITS, g)
pr.disable()
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(10); print(s.getvalue()[:2600])

# %% [96] 2026-12-11 04:49 UTC | Simulator dry run on one target week: package simulator time per run and output format, C simulator counts
import os, sys, json, time, logging, warnings
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
sys.path.insert(0, "etasfast")
import etasfast as ef
from etasfast.simulate import simulate_window
from etas.simulation import simulate_catalog_continuation
from shapely.geometry import Polygon
for nm in list(logging.root.manager.loggerDict):
    if nm.startswith("etas"): logging.getLogger(nm).setLevel(logging.WARNING)
SCT = pd.read_csv(f"{Z}/sim_check_targets.csv")
r = SCT.iloc[0]; z = r.zone; t0_ts = pd.Timestamp(r.week_start); t1_ts = t0_ts + pd.Timedelta(days=7)
pj = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json")); par = pj["final_parameters"]
tb = pd.read_csv(f"{FITS}/trig_and_bg_probs_{safe(z)}_freebg_full.csv")
mc_min = pj["m_ref"] - pj["delta_m"] / 2
ev = zone_events(z)
t0d = (t0_ts - D0) / pd.Timedelta(days=1)
hist = ev[ev.t < t0d]
coords = zones[z]["coords"]; poly = Polygon(coords)
# the target quake (in the week) for the disk centre
wk = ev[(ev.t >= t0d) & (ev.t < t0d + 7)]
tgt = wk.loc[wk.magnitude.idxmax()]
print(z, "week", t0_ts.date(), "| history", len(hist), "events | target", tgt.time, tgt.magnitude, round(tgt.latitude, 3), round(tgt.longitude, 3))
aux = hist[["time", "latitude", "longitude", "magnitude"]].copy()
t = time.perf_counter()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    out = simulate_catalog_continuation(aux, auxiliary_start=pd.Timestamp("1990-01-01"), auxiliary_end=t0_ts, polygon=poly,
                                        simulation_end=t1_ts, parameters=par, mc=mc_min, beta_main=pj["beta"], delta_m=0, m_max=9.55,
                                        background_lats=tb.latitude.to_numpy(), background_lons=tb.longitude.to_numpy(),
                                        background_probs=tb.P_background.to_numpy(), gaussian_scale=0.1, filter_polygon=True)
print(f"package: one run {time.perf_counter() - t:.2f} s; columns {list(out.columns)}; rows {len(out)}")
print(out.head(3).to_string())
if "generation" in out: print("generations:", out.generation.value_counts().sort_index().to_dict())
t = time.perf_counter()
cnt = simulate_window(par, t0d, t0d + 7, hist.t.to_numpy(), hist.latitude.to_numpy(), hist.longitude.to_numpy(), hist.magnitude.to_numpy(), coords,
                      mc_min, pj["beta"], 9.55, bg_rate=10 ** par["log10_mu"] * pj["area"], cand_lat=tb.latitude.to_numpy(),
                      cand_lon=tb.longitude.to_numpy(), cand_p=tb.P_background.to_numpy(), scale_deg=0.1,
                      disks=[(tgt.latitude, tgt.longitude, 100.0)], nsim=2000, seed=1)
print(f"C: 2000 runs {time.perf_counter() - t:.2f} s; mean counts (all, background, triggered, disk 100 km): {cnt.mean(0).round(3)}; "
      f"earlier engine/package values for this target: zone {r.engine_zone:.3f}/{r.sim_zone:.3f}, disk {r.engine_disk:.3f}/{r.sim_disk:.3f}")

# %% [97] 2026-12-11 04:50 UTC | Simulator dry run on one target week (with xi_plus_1 = 1 on the history)
import os, sys, json, time, logging, warnings
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
sys.path.insert(0, "etasfast")
import etasfast as ef
from etasfast.simulate import simulate_window
from etas.simulation import simulate_catalog_continuation
from shapely.geometry import Polygon
for nm in list(logging.root.manager.loggerDict):
    if nm.startswith("etas"): logging.getLogger(nm).setLevel(logging.WARNING)
SCT = pd.read_csv(f"{Z}/sim_check_targets.csv")
r = SCT.iloc[0]; z = r.zone; t0_ts = pd.Timestamp(r.week_start); t1_ts = t0_ts + pd.Timedelta(days=7)
pj = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json")); par = pj["final_parameters"]
tb = pd.read_csv(f"{FITS}/trig_and_bg_probs_{safe(z)}_freebg_full.csv")
mc_min = pj["m_ref"] - pj["delta_m"] / 2
ev = zone_events(z)
t0d = (t0_ts - D0) / pd.Timedelta(days=1)
hist = ev[ev.t < t0d]
coords = zones[z]["coords"]; poly = Polygon(coords)
wk = ev[(ev.t >= t0d) & (ev.t < t0d + 7)]
tgt = wk.loc[wk.magnitude.idxmax()]
aux = hist[["time", "latitude", "longitude", "magnitude"]].copy(); aux["xi_plus_1"] = 1.0
t = time.perf_counter()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    out = simulate_catalog_continuation(aux, auxiliary_start=pd.Timestamp("1990-01-01"), auxiliary_end=t0_ts, polygon=poly,
                                        simulation_end=t1_ts, parameters=par, mc=mc_min, beta_main=pj["beta"], delta_m=0, m_max=9.55,
                                        background_lats=tb.latitude.to_numpy(), background_lons=tb.longitude.to_numpy(),
                                        background_probs=tb.P_background.to_numpy(), gaussian_scale=0.1, filter_polygon=True)
print(f"package: one run {time.perf_counter() - t:.2f} s; columns {list(out.columns)}; rows {len(out)}")
print(out.head(4).to_string())
if "generation" in out: print("generations:", out.generation.value_counts().sort_index().to_dict())
t = time.perf_counter()
cnt = simulate_window(par, t0d, t0d + 7, hist.t.to_numpy(), hist.latitude.to_numpy(), hist.longitude.to_numpy(), hist.magnitude.to_numpy(), coords,
                      mc_min, pj["beta"], 9.55, bg_rate=10 ** par["log10_mu"] * pj["area"], cand_lat=tb.latitude.to_numpy(),
                      cand_lon=tb.longitude.to_numpy(), cand_p=tb.P_background.to_numpy(), scale_deg=0.1,
                      disks=[(tgt.latitude, tgt.longitude, 100.0)], nsim=2000, seed=1)
print(f"C: 2000 runs {time.perf_counter() - t:.2f} s; mean counts (all, background, triggered, disk 100 km): {cnt.mean(0).round(3)}; "
      f"earlier engine/package values for this target: zone {r.engine_zone:.3f}/{r.sim_zone:.3f}, disk {r.engine_disk:.3f}/{r.sim_disk:.3f}")

# %% [98] 2026-12-11 04:50 UTC | Simulator check: package vs C on 25 weeks (5 earlier targets + 20 random), means and spreads of zone, background, triggered and disk counts
import os, sys, json, time, logging, warnings, multiprocessing as mp
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
sys.path.insert(0, "etasfast")
import etasfast as ef
from etasfast.simulate import simulate_window
from etas.simulation import simulate_catalog_continuation
from shapely.geometry import Polygon
import shapely
for nm in list(logging.root.manager.loggerDict):
    if nm.startswith("etas"): logging.getLogger(nm).setLevel(logging.WARNING)
EFD = f"{Z}/etasfast"
R_E = 6378.1
SCT = pd.read_csv(f"{Z}/sim_check_targets.csv")
rng = np.random.default_rng(7)
weeks = [(r.zone, pd.Timestamp(r.week_start), r.target) for r in SCT.itertuples()]
for zz, w in zip(rng.choice(ZN, 20, replace=True), rng.integers(0, W, 20)):
    weeks.append((str(zz), D0 + pd.Timedelta(days=float(sw[w])), "random"))
N_PK, N_C = 800, 20000

def hav_km(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    h = np.sin(0.5 * (la2 - la1)) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(0.5 * (lo2 - lo1)) ** 2
    return 2 * R_E * np.arcsin(np.sqrt(np.minimum(h, 1.0)))

def setup(z, t0_ts, label):
    pj = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json")); par = pj["final_parameters"]
    tb = pd.read_csv(f"{FITS}/trig_and_bg_probs_{safe(z)}_freebg_full.csv")
    ev = zone_events(z); t0d = (t0_ts - D0) / pd.Timedelta(days=1)
    hist = ev[ev.t < t0d]
    if label != "random":
        wkev = ev[(ev.t >= t0d) & (ev.t < t0d + 7)]; c0 = wkev.loc[wkev.magnitude.idxmax()]
    else:   # the history event with the most expected aftershocks this week
        mc_min = pj["m_ref"] - pj["delta_m"] / 2
        k0, a_, c_, om, tau, d_, gm, rh = P(par)
        T = ef.core.time_integral(c_, om, tau, t0d - hist.t.to_numpy(), t0d + 7 - hist.t.to_numpy())
        mp_ = hist.magnitude.to_numpy() - mc_min
        hexp = k0 * np.exp(a_ * mp_) * np.pi * (d_ * np.exp(gm * mp_)) ** (-rh) / rh * T
        c0 = hist.iloc[int(np.argmax(hexp))]
    return pj, par, tb, hist, t0d, (float(c0.latitude), float(c0.longitude), 100.0)

def pkg_runs(args):
    z, t0_ts, label, seeds = args
    pj, par, tb, hist, t0d, disk = setup(z, t0_ts, label)
    poly = Polygon(zones[z]["coords"]); shapely.prepare(poly)
    aux = hist[["time", "latitude", "longitude", "magnitude"]].copy(); aux["xi_plus_1"] = 1.0
    t1_ts = t0_ts + pd.Timedelta(days=7)
    res = []
    for sd in seeds:
        np.random.seed(sd)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = simulate_catalog_continuation(aux, auxiliary_start=pd.Timestamp("1990-01-01"), auxiliary_end=t0_ts, polygon=poly,
                                                simulation_end=t1_ts, parameters=par, mc=pj["m_ref"] - pj["delta_m"] / 2, beta_main=pj["beta"],
                                                delta_m=0, m_max=9.55, background_lats=tb.latitude.to_numpy(), background_lons=tb.longitude.to_numpy(),
                                                background_probs=tb.P_background.to_numpy(), gaussian_scale=0.1, filter_polygon=True)
        new = out[(out.time >= t0_ts) & (out.time < t1_ts)]
        new = new[shapely.contains_xy(poly, new.latitude.to_numpy(float), new.longitude.to_numpy(float))]
        nb = int(new.is_background.sum())
        nd = int((hav_km(disk[0], disk[1], new.latitude.to_numpy(float), new.longitude.to_numpy(float)) <= disk[2]).sum())
        res.append((len(new), nb, len(new) - nb, nd))
    return res

rows = []
ctx = mp.get_context("fork")
t_all = time.perf_counter()
with ctx.Pool(2) as pool:
    for wi, (z, t0_ts, label) in enumerate(weeks):
        pj, par, tb, hist, t0d, disk = setup(z, t0_ts, label)
        t = time.perf_counter()
        seeds = [1_000_000 * (wi + 1) + k for k in range(N_PK)]
        parts = pool.map(pkg_runs, [(z, t0_ts, label, seeds[0::2]), (z, t0_ts, label, seeds[1::2])])
        t_pk = time.perf_counter() - t
        A = np.array(parts[0] + parts[1], float)
        t = time.perf_counter()
        Cc = simulate_window(par, t0d, t0d + 7, hist.t.to_numpy(), hist.latitude.to_numpy(), hist.longitude.to_numpy(), hist.magnitude.to_numpy(),
                             zones[z]["coords"], pj["m_ref"] - pj["delta_m"] / 2, pj["beta"], 9.55, bg_rate=10 ** par["log10_mu"] * pj["area"],
                             cand_lat=tb.latitude.to_numpy(), cand_lon=tb.longitude.to_numpy(), cand_p=tb.P_background.to_numpy(),
                             scale_deg=0.1, disks=[disk], nsim=N_C, seed=wi + 1)
        t_c = time.perf_counter() - t
        row = dict(week=wi, zone=z, week_start=str(t0_ts.date()), kind=label, history=len(hist), t_pkg_per_run=t_pk / N_PK * 2, t_c_per_run=t_c / N_C)
        for q, nm in enumerate(("all", "background", "triggered", "disk")):
            mp_, mc_ = A[:, q].mean(), Cc[:, q].mean()
            sp_, sc_ = A[:, q].std(ddof=1), Cc[:, q].std(ddof=1)
            se = np.sqrt(sp_ ** 2 / len(A) + sc_ ** 2 / len(Cc))
            row.update({f"{nm}_pkg": mp_, f"{nm}_c": mc_, f"{nm}_z": (mp_ - mc_) / se if se > 0 else 0.0,
                        f"{nm}_sd_pkg": sp_, f"{nm}_sd_c": sc_})
        rows.append(row)
        print(f"{wi:2d} {z:9s} {row['week_start']} {label:16s} all {row['all_pkg']:.3f} vs {row['all_c']:.3f} (z {row['all_z']:+.1f}) | "
              f"bg z {row['background_z']:+.1f} | trig z {row['triggered_z']:+.1f} | disk {row['disk_pkg']:.3f} vs {row['disk_c']:.3f} (z {row['disk_z']:+.1f}) | "
              f"sd all {row['all_sd_pkg']:.2f}/{row['all_sd_c']:.2f} | {row['t_pkg_per_run'] * 1e3:.0f} ms vs {row['t_c_per_run'] * 1e6:.0f} us per run", flush=True)
S = pd.DataFrame(rows)
S.to_csv(f"{EFD}/simulator_check.csv", index=False)
zs = S[[c for c in S.columns if c.endswith("_z")]].to_numpy().ravel()
print(f"\n{len(S)} weeks in {time.perf_counter() - t_all:.0f} s; z-scores of the mean differences: |z| > 3 in {(np.abs(zs) > 3).sum()} of {len(zs)}, "
      f"max |z| {np.abs(zs).max():.2f}, mean z {zs.mean():+.2f}, sd of z {zs.std():.2f} (pure noise: about 0 and 1)")

# %% [99] 2026-12-11 04:51 UTC | Simulator check: package vs C on 25 weeks (5 earlier targets + 20 random), means and spreads of zone, background, triggered and disk counts
import os, sys, time, multiprocessing as mp
import numpy as np, pandas as pd
sys.path.insert(0, os.environ["QUAKE_WORKDIR"])
import simcheck_worker as wk
from etasfast.simulate import simulate_window
Z, D0, W, sw, ZN, zones = wk.Z, wk.D0, wk.W, wk.sw, wk.ZN, wk.zones
EFD = f"{Z}/etasfast"
SCT = pd.read_csv(f"{Z}/sim_check_targets.csv")
rng = np.random.default_rng(7)
weeks = [(r.zone, pd.Timestamp(r.week_start), r.target) for r in SCT.itertuples()]
for zz, w in zip(rng.choice(ZN, 20, replace=True), rng.integers(0, W, 20)):
    weeks.append((str(zz), D0 + pd.Timedelta(days=float(sw[w])), "random"))
N_PK, N_C = 800, 20000
rows = []
t_all = time.perf_counter()
with mp.get_context("fork").Pool(2) as pool:
    for wi, (z, t0_ts, label) in enumerate(weeks):
        pj, par, tb, hist, t0d, disk = wk.setup(z, t0_ts, label)
        seeds = [1_000_000 * (wi + 1) + k for k in range(N_PK)]
        t = time.perf_counter()
        parts = pool.map(wk.pkg_runs, [(z, t0_ts, label, seeds[0::2]), (z, t0_ts, label, seeds[1::2])])
        t_pk = time.perf_counter() - t
        A = np.array(parts[0] + parts[1], float)
        t = time.perf_counter()
        Cc = simulate_window(par, t0d, t0d + 7, hist.t.to_numpy(), hist.latitude.to_numpy(), hist.longitude.to_numpy(), hist.magnitude.to_numpy(),
                             zones[z]["coords"], pj["m_ref"] - pj["delta_m"] / 2, pj["beta"], 9.55, bg_rate=10 ** par["log10_mu"] * pj["area"],
                             cand_lat=tb.latitude.to_numpy(), cand_lon=tb.longitude.to_numpy(), cand_p=tb.P_background.to_numpy(),
                             scale_deg=0.1, disks=[disk], nsim=N_C, seed=wi + 1)
        t_c = time.perf_counter() - t
        row = dict(week=wi, zone=z, week_start=str(t0_ts.date()), kind=label, history=len(hist),
                   t_pkg_per_run=t_pk / N_PK * 2, t_c_per_run=t_c / N_C)    # package: per run on one core (2 workers)
        for q, nm in enumerate(("all", "background", "triggered", "disk")):
            mp_, mc_ = A[:, q].mean(), Cc[:, q].mean()
            sp_, sc_ = A[:, q].std(ddof=1), Cc[:, q].std(ddof=1)
            se = np.sqrt(sp_ ** 2 / len(A) + sc_ ** 2 / len(Cc))
            row.update({f"{nm}_pkg": mp_, f"{nm}_c": mc_, f"{nm}_z": (mp_ - mc_) / se if se > 0 else 0.0, f"{nm}_sd_pkg": sp_, f"{nm}_sd_c": sc_})
        rows.append(row)
        print(f"{wi:2d} {z:9s} {row['week_start']} {label:16s} all {row['all_pkg']:.3f} vs {row['all_c']:.3f} (z {row['all_z']:+.1f}) | "
              f"bg z {row['background_z']:+.1f} | trig z {row['triggered_z']:+.1f} | disk {row['disk_pkg']:.3f} vs {row['disk_c']:.3f} (z {row['disk_z']:+.1f}) | "
              f"sd {row['all_sd_pkg']:.2f}/{row['all_sd_c']:.2f} | {row['t_pkg_per_run'] * 1e3:.0f} ms vs {row['t_c_per_run'] * 1e6:.0f} us per run", flush=True)
S = pd.DataFrame(rows)
S.to_csv(f"{EFD}/simulator_check.csv", index=False)
zs = S[[c for c in S.columns if c.endswith("_z")]].to_numpy().ravel()
print(f"\n{len(S)} weeks in {time.perf_counter() - t_all:.0f} s; z-scores of the mean differences: |z| > 3 in {(np.abs(zs) > 3).sum()} of {len(zs)}, "
      f"max |z| {np.abs(zs).max():.2f}, mean z {zs.mean():+.2f}, sd of z {zs.std():.2f} (pure noise: about 0 and 1)")

# %% [100] 2026-12-11 04:51 UTC | Debug the simulator-check setup on the first week
import os, sys, traceback
import numpy as np, pandas as pd
sys.path.insert(0, os.environ["QUAKE_WORKDIR"])
import simcheck_worker as wk
SCT = pd.read_csv(f"{wk.Z}/sim_check_targets.csv")
r = SCT.iloc[0]
print(type(wk.zone_events(r.zone)), type(wk.P))
try:
    out = wk.setup(r.zone, pd.Timestamp(r.week_start), r.target)
    print("ok", out[-1], len(out[3]))
except Exception:
    traceback.print_exc()

# %% [101] 2026-12-11 04:52 UTC | Simulator check: package vs C on 25 weeks (5 earlier targets + 20 random), means and spreads of zone, background, triggered and disk counts
import os, sys, time, importlib, multiprocessing as mp
import numpy as np, pandas as pd
sys.path.insert(0, os.environ["QUAKE_WORKDIR"])
import simcheck_worker as wk
importlib.reload(wk)
from etasfast.simulate import simulate_window
Z, D0, W, sw, ZN, zones = wk.Z, wk.D0, wk.W, wk.sw, wk.ZN, wk.zones
EFD = f"{Z}/etasfast"
SCT = pd.read_csv(f"{Z}/sim_check_targets.csv")
rng = np.random.default_rng(7)
weeks = [(r.zone, pd.Timestamp(r.week_start), r.target) for r in SCT.itertuples()]
for zz, w in zip(rng.choice(ZN, 20, replace=True), rng.integers(0, W, 20)):
    weeks.append((str(zz), D0 + pd.Timedelta(days=float(sw[w])), "random"))
N_PK, N_C = 800, 20000
rows = []
t_all = time.perf_counter()
with mp.get_context("fork").Pool(2) as pool:
    for wi, (z, t0_ts, label) in enumerate(weeks):
        pj, par, tb, hist, t0d, disk = wk.setup(z, t0_ts, label)
        seeds = [1_000_000 * (wi + 1) + k for k in range(N_PK)]
        t = time.perf_counter()
        parts = pool.map(wk.pkg_runs, [(z, t0_ts, label, seeds[0::2]), (z, t0_ts, label, seeds[1::2])])
        t_pk = time.perf_counter() - t
        A = np.array(parts[0] + parts[1], float)
        t = time.perf_counter()
        Cc = simulate_window(par, t0d, t0d + 7, hist.t.to_numpy(), hist.latitude.to_numpy(), hist.longitude.to_numpy(), hist.magnitude.to_numpy(),
                             zones[z]["coords"], pj["m_ref"] - pj["delta_m"] / 2, pj["beta"], 9.55, bg_rate=10 ** par["log10_mu"] * pj["area"],
                             cand_lat=tb.latitude.to_numpy(), cand_lon=tb.longitude.to_numpy(), cand_p=tb.P_background.to_numpy(),
                             scale_deg=0.1, disks=[disk], nsim=N_C, seed=wi + 1)
        t_c = time.perf_counter() - t
        row = dict(week=wi, zone=z, week_start=str(t0_ts.date()), kind=label, history=len(hist),
                   t_pkg_per_run=t_pk / N_PK * 2, t_c_per_run=t_c / N_C)    # package: per run on one core (2 workers)
        for q, nm in enumerate(("all", "background", "triggered", "disk")):
            mp_, mc_ = A[:, q].mean(), Cc[:, q].mean()
            sp_, sc_ = A[:, q].std(ddof=1), Cc[:, q].std(ddof=1)
            se = np.sqrt(sp_ ** 2 / len(A) + sc_ ** 2 / len(Cc))
            row.update({f"{nm}_pkg": mp_, f"{nm}_c": mc_, f"{nm}_z": (mp_ - mc_) / se if se > 0 else 0.0, f"{nm}_sd_pkg": sp_, f"{nm}_sd_c": sc_})
        rows.append(row)
        print(f"{wi:2d} {z:9s} {row['week_start']} {label:16s} all {row['all_pkg']:.3f} vs {row['all_c']:.3f} (z {row['all_z']:+.1f}) | "
              f"bg z {row['background_z']:+.1f} | trig z {row['triggered_z']:+.1f} | disk {row['disk_pkg']:.3f} vs {row['disk_c']:.3f} (z {row['disk_z']:+.1f}) | "
              f"sd {row['all_sd_pkg']:.2f}/{row['all_sd_c']:.2f} | {row['t_pkg_per_run'] * 1e3:.0f} ms vs {row['t_c_per_run'] * 1e6:.0f} us per run", flush=True)
S = pd.DataFrame(rows)
S.to_csv(f"{EFD}/simulator_check.csv", index=False)
zs = S[[c for c in S.columns if c.endswith("_z")]].to_numpy().ravel()
print(f"\n{len(S)} weeks in {time.perf_counter() - t_all:.0f} s; z-scores of the mean differences: |z| > 3 in {(np.abs(zs) > 3).sum()} of {len(zs)}, "
      f"max |z| {np.abs(zs).max():.2f}, mean z {zs.mean():+.2f}, sd of z {zs.std():.2f} (pure noise: about 0 and 1)")

# %% [102] 2026-12-11 04:55 UTC | Calibrate the simulator test: z-scores of independent 800-run C batches vs the 20,000-run C result, same weeks and statistics
import os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.environ["QUAKE_WORKDIR"])
import simcheck_worker as wk
from etasfast.simulate import simulate_window
Z, D0, W, sw, ZN, zones = wk.Z, wk.D0, wk.W, wk.sw, wk.ZN, wk.zones
EFD = f"{Z}/etasfast"
S = pd.read_csv(f"{EFD}/simulator_check.csv")
zc = []          # C vs C z-scores (800-run batch vs 20,000-run reference), same formula as the package check
for _, row in S.iterrows():
    kind = row.kind
    pj, par, tb, hist, t0d, disk = wk.setup(row.zone, pd.Timestamp(row.week_start), kind)
    args = dict(params=par, t0=t0d, t1=t0d + 7, hist_t=hist.t.to_numpy(), hist_lat=hist.latitude.to_numpy(), hist_lon=hist.longitude.to_numpy(),
                hist_m=hist.magnitude.to_numpy(), coords=zones[row.zone]["coords"], mc_min=pj["m_ref"] - pj["delta_m"] / 2, beta=pj["beta"], m_max=9.55,
                bg_rate=10 ** par["log10_mu"] * pj["area"], cand_lat=tb.latitude.to_numpy(), cand_lon=tb.longitude.to_numpy(),
                cand_p=tb.P_background.to_numpy(), scale_deg=0.1, disks=[disk])
    ref = simulate_window(**args, nsim=20000, seed=10_000 + int(row.week))
    for b in range(20):
        A = simulate_window(**args, nsim=800, seed=20_000 + 100 * int(row.week) + b)
        for q in range(4):
            sp, sc = A[:, q].std(ddof=1), ref[:, q].std(ddof=1)
            se = np.sqrt(sp ** 2 / len(A) + sc ** 2 / len(ref))
            zc.append(dict(week=row.week, stat=q, z=(A[:, q].mean() - ref[:, q].mean()) / se if se > 0 else 0.0))
Zc = pd.DataFrame(zc)
zp = S[[c for c in S.columns if c.endswith("_z")]].to_numpy().ravel()
print(f"C vs C (20 batches of 800 per week, {len(Zc)} z-scores): mean {Zc.z.mean():+.2f}, sd {Zc.z.std():.2f}, |z|>2 {np.mean(np.abs(Zc.z) > 2):.1%}, "
      f"|z|>3 {np.mean(np.abs(Zc.z) > 3):.1%}, max |z| {np.abs(Zc.z).max():.1f}")
print(f"package vs C ({len(zp)} z-scores): mean {zp.mean():+.2f}, sd {zp.std():.2f}, |z|>2 {np.mean(np.abs(zp) > 2):.1%}, |z|>3 {np.mean(np.abs(zp) > 3):.1%}")
busy = S.all_c > 2
zb = Zc[Zc.week.isin(S.week[busy])]
print(f"weeks with more than 2 expected events ({busy.sum()}): C vs C mean z {zb.z.mean():+.2f} (sd {zb.z.std():.2f}) | "
      f"package vs C mean z {S.loc[busy, ['all_z', 'triggered_z']].to_numpy().mean():+.2f}")
from scipy import stats
print("two-sample KS test, package z vs C-vs-C z:", stats.ks_2samp(zp, Zc.z.to_numpy()))
Zc.to_csv(f"{EFD}/simulator_check_null_z.csv", index=False)

# %% [103] 2026-12-11 04:57 UTC | Test the accuracy of the package's delay sampler inverse (omega >= 0) and compare delay distributions with the C sampler
import os, sys, json, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.environ["QUAKE_WORKDIR"])
import simcheck_worker as wk
from etas.inversion import upper_gamma_ext
from etas.simulation import inverse_upper_gamma_ext, _simulate_aftershock_time_window
EFD = f"{wk.Z}/etasfast"
S = pd.read_csv(f"{EFD}/simulator_check.csv")
print("omega and log10_c of the zones in the busy weeks:")
for _, r in S[S.all_c > 2].iterrows():
    par = json.load(open(f"{wk.FITS}/parameters_{wk.safe(r.zone)}_freebg_full.json"))["final_parameters"]
    print(f"   {r.zone:9s} omega {par['omega']:+.3f}  log10_c {par['log10_c']:.2f}  log10_tau {par['log10_tau']:.2f}  | triggered z {r.triggered_z:+.1f}")
# accuracy of the package's inverse at a = -omega <= 0, for known x
for om in (0.05, 0.3):
    a = -om
    x = np.array([1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0])
    y = upper_gamma_ext(a, x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        xi = inverse_upper_gamma_ext(a, y)
    print(f"omega {om}: x true {x.tolist()}\n            x from package inverse {np.round(xi, 9).tolist()}")
# delay distributions for one busy zone: package window sampler vs exact inverse CDF (C)
z = "NH/AU#0"; par = json.load(open(f"{wk.FITS}/parameters_{wk.safe(z)}_freebg_full.json"))["final_parameters"]
np.random.seed(3)
n = 4000
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    dp = _simulate_aftershock_time_window(par["log10_c"], par["omega"], par["log10_tau"], np.zeros(n), np.full(n, 7.0))
from etasfast.core import time_integral
c, om, tau = 10 ** par["log10_c"], par["omega"], 10 ** par["log10_tau"]
grid = np.array([1e-4, 1e-3, 1e-2, 0.1, 1.0, 3.0])
exact_cdf = time_integral(c, om, tau, np.zeros(len(grid)), grid) / time_integral(c, om, tau, np.array([0.0]), np.array([7.0]))[0]
print(f"{z} delays within a week, P(delay <= t) for t = {grid.tolist()} days:")
print("   exact      ", np.round(exact_cdf, 4).tolist())
print("   package    ", np.round([(dp <= t).mean() for t in grid], 4).tolist(), f"(n = {n})")

# %% [104] 2026-12-11 04:58 UTC | Busy-week follow-up: 4,000 package runs each for NH/AU and KE/PA, split by origin, vs 200,000 C runs and the exact first-generation expectation
import os, sys, time, importlib, multiprocessing as mp
import numpy as np, pandas as pd
sys.path.insert(0, os.environ["QUAKE_WORKDIR"])
import simcheck_worker as wk
importlib.reload(wk)
from etasfast.simulate import simulate_window
from etasfast.core import time_integral
SCT = pd.read_csv(f"{wk.Z}/sim_check_targets.csv")
N = 4000
out = []
with mp.get_context("fork").Pool(2) as pool:
    for _, r in SCT[SCT.zone.isin(["NH/AU#0", "KE/PA#0"])].iterrows():
        t0_ts = pd.Timestamp(r.week_start)
        pj, par, tb, hist, t0d, disk = wk.setup(r.zone, t0_ts, r.target)
        seeds = [7_000_000 + k for k in range(N)]
        t = time.perf_counter()
        parts = pool.map(wk.pkg_runs_detail, [(r.zone, t0_ts, r.target, seeds[0::2]), (r.zone, t0_ts, r.target, seeds[1::2])])
        A = np.array(parts[0] + parts[1], float)
        tp = time.perf_counter() - t
        mc_min = pj["m_ref"] - pj["delta_m"] / 2
        k0, a_, c_, om, tau, d_, gm, rh = wk.P(par)
        ts, te = np.clip(t0d - hist.t.to_numpy(), 0, None), t0d + 7 - hist.t.to_numpy()
        mp_ = hist.magnitude.to_numpy() - mc_min
        hexp = k0 * np.exp(a_ * mp_) * np.pi * (d_ * np.exp(gm * mp_)) ** (-rh) / rh * time_integral(c_, om, tau, ts, te)
        Cc = simulate_window(par, t0d, t0d + 7, hist.t.to_numpy(), hist.latitude.to_numpy(), hist.longitude.to_numpy(), hist.magnitude.to_numpy(),
                             wk.zones[r.zone]["coords"], mc_min, pj["beta"], 9.55, bg_rate=10 ** par["log10_mu"] * pj["area"],
                             cand_lat=tb.latitude.to_numpy(), cand_lon=tb.longitude.to_numpy(), cand_p=tb.P_background.to_numpy(),
                             scale_deg=0.1, disks=[disk], nsim=200000, seed=99)
        se = lambda x: x.std(ddof=1) / np.sqrt(len(x))
        print(f"{r.zone} week {r.week_start} ({tp:.0f} s for {N} package runs)")
        print(f"   in region, triggered: package {A[:, 2].mean():.3f} +- {se(A[:, 2]):.3f} | C {Cc[:, 2].mean():.3f} +- {se(Cc[:, 2]):.3f} | "
              f"z {(A[:, 2].mean() - Cc[:, 2].mean()) / np.hypot(se(A[:, 2]), se(Cc[:, 2])):+.1f}")
        print(f"   first generation from history (anywhere): package {A[:, 3].mean():.4f} +- {se(A[:, 3]):.4f} | exact expectation {hexp.sum():.4f}")
        print(f"   later generations (anywhere): package {A[:, 5].mean():.3f} +- {se(A[:, 5]):.3f} | background (anywhere) {A[:, 4].mean():.3f}")
        print(f"   share of triggered events from runs with more than 20 events: package {A[A[:, 2] > 20, 2].sum() / A[:, 2].sum():.3f}, "
              f"C {Cc[Cc[:, 2] > 20, 2].sum() / Cc[:, 2].sum():.3f}")

# %% [105] 2026-12-11 05:00 UTC | Run the etasfast test suite against the ETH package
import subprocess, sys, os
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "etasfast/tests"], capture_output=True, text=True,
                   cwd="etasfast", env=dict(os.environ))
print(r.stdout[-3000:]); print(r.stderr[-1500:])

# %% [106] 2026-12-11 05:01 UTC | Write speed_report.md and the per-zone table from the saved benchmark, validation, scoring and simulator results
import os, json
import numpy as np, pandas as pd
G = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "global"); Z = f"{G}/zones"; EFD = f"{Z}/etasfast"
B = pd.read_csv(f"{Z}/baseline/package_fit_times.csv").set_index("zone")
FR = pd.read_csv(f"{EFD}/fit_times_package_rule.csv").set_index("zone")
FT = pd.read_csv(f"{EFD}/fit_times_tight.csv").set_index("zone")
V = pd.read_csv(f"{EFD}/validation_fixed_point.csv").set_index("zone")
SC = pd.read_csv(f"{EFD}/scoring_check.csv").set_index("zone")
SIM = pd.read_csv(f"{EFD}/simulator_check.csv")
NUL = pd.read_csv(f"{EFD}/simulator_check_null_z.csv")
pk = B.prepare_s + B.invert_s
fr, ft = FR.prepare_s + FR.invert_s, FT.prepare_s + FT.invert_s
ref_tot = V.ref_s.sum() + FR.prepare_s.sum()
big = "PA\\OK#0"
t_score_old, t_score_new = SC.t_old.sum(), SC.t_new_v2.sum()
pipe_old, pipe_new = pk.sum() + t_score_old, fr.sum() + t_score_new
# simulator: same 800 runs per week, both cores for both (package: 2 worker processes; C: OpenMP)
sim_pkg_wall = (SIM.t_pkg_per_run * 800 / 2).sum(); sim_c_wall = (SIM.t_c_per_run * 800).sum()
zp = SIM[[c for c in SIM.columns if c.endswith("_z")]].to_numpy().ravel()
from scipy import stats
ks = stats.ks_2samp(zp, NUL.z.to_numpy())
f = lambda x: f"{x:,.1f}"
tab = pd.DataFrame({"pairs": B.pairs, "package_s": pk.round(2), "etasfast_rule_s": fr.round(3), "speedup_rule": (pk / fr).round(0),
                    "etasfast_tight_s": ft.round(3), "speedup_tight": (pk / ft).round(0), "package_iterations": B.iterations,
                    "etasfast_iterations": FR.iterations,
                    "dist_to_fixed_point_package": V.d_package_baseline, "dist_to_fixed_point_etasfast_rule": V.d_etasfast_rule,
                    "dist_to_fixed_point_etasfast_tight": V.d_etasfast_tight, "package_step_moves_fixed_point": V.pkg_step_from_ref,
                    "package_step_moves_package_answer": V.pkg_step_from_study, "estep_max_diff_P_background": V.estep_max_dPbg,
                    "score_C_s": SC.t_new_v2.round(3), "score_current_s": SC.t_old.round(2), "score_max_rel_diff": SC.rows_v2_vs_stored})
tab.to_csv("etasfast_zone_table.csv")
within = lambda s, t: int((s <= t).sum())
md = f"""# etasfast: speed report

etasfast rebuilds the three programs behind the earthquake forecasts (ETAS fitting, weekly forecasts and scores, and the catalogue simulator) in C, and checks every answer against the ETH Zurich `etas` package (4.1.0) that the study used. All times are on this machine (2 cores, AVX-512), one program at a time, nothing else running.

## Summary

| Program | Before | After | Speedup |
|---|---|---|---|
| Fit all 57 zones, package's stopping rule | {f(pk.sum())} s | {pk.sum() / (pk.sum() / fr.sum()):.1f} s | **{pk.sum() / fr.sum():.0f}x** |
| Largest zone alone ({big}, {B.loc[big, 'pairs'] / 1e6:.1f} million quake pairs) | {pk[big]:.0f} s | {fr[big]:.2f} s | **{pk[big] / fr[big]:.0f}x** |
| Fit all zones, tight (1000x stricter stopping rule) | {f(pk.sum())} s | {ft.sum():.1f} s | {pk.sum() / ft.sum():.0f}x |
| Fit all zones, reference solver (step below 1e-10) | {f(pk.sum())} s | {ref_tot:.1f} s | {pk.sum() / ref_tot:.0f}x |
| Weekly forecasts and scores, 57 zones, 2010 to 2026 | {t_score_old:.1f} s | {t_score_new:.1f} s | {t_score_old / t_score_new:.0f}x |
| Whole study pipeline (fit + score) | {f(pipe_old)} s | {pipe_new:.1f} s | **{pipe_old / pipe_new:.0f}x** |
| Simulator, 25 test weeks x 800 runs | {sim_pkg_wall:.0f} s | {sim_c_wall:.2f} s | {sim_pkg_wall / sim_c_wall:.0f}x |

Per zone, fitting is {np.median(pk / fr):.0f}x faster at the median (range {(pk / fr).min():.0f}x to {(pk / fr).max():.0f}x; the slowest gains are in tiny zones where reading the catalogue dominates).

## How

- **Fitting.** The package spends its time in Python array code over the quake pairs, about 1,900 passes per fit. etasfast:
  - builds the same pairs once, ordered by source, and runs the expectation step in C on both cores with 512-bit vector math;
  - solves each maximization step in C with Newton steps (exact second derivatives) instead of about 43 L-BFGS-B objective calls;
  - gets the pair sums inside each step from a 10-term Taylor series around the step's start. That needs one pass over the pairs, fused with the expectation step, and the series is redone only when a step leaves the range where it is exact to 1e-16. A Newton step then costs a loop over quakes, not over millions of pairs.
- **Tight mode** follows the same EM path until the step is below 0.001, then uses Anderson acceleration.
- **Forecasts.** The weekly loops, the old-quake sums and the target densities run in C, vectorized. The zone models are built by the same code as before, with the same random draws, but with a prepared polygon and one vectorized call for each cascade matrix.
- **Simulator.** The same sampling rules as the package's `simulate_catalog_continuation`, in C.

## Are the answers the same?

### Fitting
The plan's first check (every parameter within 1e-4 of the package's stored fit) turned out to be impossible for any program, the package included. The package's own answer moves:
- by up to 6e-3 when its starting point is nudged by 1e-12;
- by up to 0.017 in 16 of 57 zones between two package runs on the same data, when the catalogue was saved to file and read back.

So the check became: etasfast's answer must be a fixed point of the package's own EM step, and at least as close to that fixed point as the package's stored answer. Results on all 57 zones:

| Check | Result |
|---|---|
| Expectation step, package vs etasfast from the same state, quake by quake | background probabilities agree to {V.estep_max_dPbg.max():.1e}; expected aftershocks per quake to {V.estep_max_dlhat.max():.1e}; background count to {V.n_hat_rel.max():.1e} (relative); same missing values in {int(V.estep_nan_pattern_same.sum())} of 57 zones |
| One package EM step from etasfast's reference solution | moves it by at most {V.pkg_step_from_ref.max():.1e} (median {V.pkg_step_from_ref.median():.1e}): a fixed point of the package's own step |
| One package EM step from the package's own stored answer | moves it by median {V.pkg_step_from_study.median():.1e}, up to {V.pkg_step_from_study.max():.1e} |

Distance from the fixed point (sum of absolute differences over the 8 kernel parameters):

| Answer | Median | Within 1e-4 | Within 1e-3 |
|---|---|---|---|
| Package, stored | {V.d_package_baseline.median():.1e} | {within(V.d_package_baseline, 1e-4)} of 57 | {within(V.d_package_baseline, 1e-3)} of 57 |
| etasfast, package's rule | {V.d_etasfast_rule.median():.1e} | {within(V.d_etasfast_rule, 1e-4)} of 57 | {within(V.d_etasfast_rule, 1e-3)} of 57 |
| etasfast, tight | {V.d_etasfast_tight.median():.1e} | {within(V.d_etasfast_tight, 1e-4)} of 57 | {within(V.d_etasfast_tight, 1e-3)} of 57 |

With the package's own stopping rule, etasfast ends closer to the fixed point than the package in {int((V.d_etasfast_rule < V.d_package_baseline).sum())} of 57 zones. Tight mode is closer in all 57.

Three zones need a note:
- **AT/AF#0.** The package's answer sits 2.2 away, all of it in log10_c. Four parameters there are at their bounds; with omega at -0.99 the time kernel is nearly flat in c, so the package's optimizer leaves c at -2.2 while the fixed point has it at the bound, 0. The other seven parameters agree to 4e-4.
- **AM/PS#0 and PS/PA#1.** The likelihood is nearly flat along one direction there. Any rule based on step size stops early, so tight mode lands 2.8e-2 and 7.8e-3 from the fixed point; the package's answers are just as far. The reference solver (`fit(..., tol=1e-10)`, {pk.sum() / ref_tot:.0f}x faster than the package) reaches it.

### Forecasts and scores
Every score row and every per-quake gain matches the stored scores to {SC.rows_v2_vs_stored.max():.1e} (relative), with identical row and target counts in all 57 zones. The headline strong-vs-basic gains for 2020 to 2026 come out the same: 1.636 per M6+ quake and 1.445 per M7+.

### Simulator
The C simulator uses the package's sampling rules, read from its source:
- the history's aftershocks in the week;
- background placement from the fitted background quakes;
- the time, distance and magnitude laws;
- aftershocks outside the region keep triggering, and the region filter comes at the end.

It was compared with the package on 25 weeks: the 5 target weeks checked before, plus 20 random zone-weeks. Each week got 800 package runs and 20,000 C runs, comparing means and spreads of the counts (in the region, background, triggered, and within 100 km of a focal quake).
- The z-scores of the mean differences have mean {zp.mean():+.2f} and spread {zp.std():.2f}. The same test run C against C, with independent 800-run batches, gives {NUL.z.mean():+.2f} and {NUL.z.std():.2f}, because counts are rare or heavy-tailed. The two sets of z-scores are statistically indistinguishable (two-sample KS p = {ks.pvalue:.2f}).
- The two weeks with the largest gaps were rerun with 4,000 package runs. KE/PA#0 then agrees (2.593 vs 2.588, z +0.1). NH/AU#0 is 3% lower in the package (z -1.9). There C's extra mean comes from rare large cascades: runs with over 20 events carry 10.2% of C's triggered events, against 9.3% in the package's runs. The first generation from the history matches its exact expectation in both weeks.

## Files
- `etasfast/`, next to `fastprecursor/`:
  - C library (`csrc/etasfast.c`, `csrc/hot.c`) and `build.sh`;
  - Python wrapper (`etasfast/`: `fit`, `forecast`, `simulate`);
  - `bench/score_fast.py`, the fast scorer;
  - `tests/`, 6 checks against the package (all pass);
  - `README.md`, usage.
- `etasfast_zone_table.csv`: per zone, the pairs, all times and speedups, the distances to the fixed point, the package one-step tests, and the score checks.

## Limits
- **Scorer at 30x, not 100x.** Its remaining time is split across:
  - the Monte Carlo edge corrections' point-in-polygon tests: about 1 s, spent in the shapely library even with a prepared polygon;
  - the recent-quake incomplete-gamma loop and the target densities: about 2 s.

  Going further would mean tables or a rewrite of the polygon test, for a few seconds per full run. The pipeline as a whole is {pipe_old / pipe_new:.0f}x.
- Left out, as planned: GPU versions, the GPS detectors (already fast) and the basic-ETAS fit.
"""
open("speed_report.md", "w").write(md)
print(md[:1800])
print("...\nwritten speed_report.md and etasfast_zone_table.csv")

# %% [107] 2026-12-11 05:01 UTC | Fix one phrase in speed_report.md (the 1,900 passes are for the largest zone)
p = "speed_report.md"
s = open(p).read()
old = "The package spends its time in Python array code over the quake pairs, about 1,900 passes per fit."
new = "The package spends its time in Python array code over the quake pairs: about 1,900 passes over 5.5 million pairs for the largest zone."
assert old in s
open(p, "w").write(s.replace(old, new))
print("fixed")

# %% [108] 2026-12-11 05:02 UTC | Package the etasfast source (C, Python, tests, bench, README) into one zip next to the report
import os, zipfile
src = "etasfast"
with zipfile.ZipFile("etasfast.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", ".pytest_cache")]
        for fn in files:
            if fn.endswith((".so", ".o", ".pyc")):
                continue
            p = os.path.join(root, fn)
            zf.write(p, os.path.join("etasfast", os.path.relpath(p, src)))
with zipfile.ZipFile("etasfast.zip") as zf:
    names = zf.namelist()
print(len(names), "files:", names)
print(os.path.abspath("etasfast.zip"), os.path.getsize("etasfast.zip"), "bytes")

# %% [109] 2026-12-11 06:01 UTC | Count GPS coverage near the 2020-2026 M6+ and M7+ test quakes: downloaded stations vs all NGL stations
import os
import numpy as np, pandas as pd
G = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "global")
T = pd.read_csv("results/strong_etas_targets.csv", parse_dates=["time_utc"])
T = T[T.period == "2020-2026"].drop_duplicates("comcat_id")
dl = pd.read_csv(f"{G}/gps_stations_downloaded.csv", parse_dates=["beg", "end"])
rows = []
with open(f"{G}/DataHoldings.txt") as fh:
    next(fh)
    for line in fh:
        p = line.split()
        if len(p) >= 10:
            try:
                rows.append((p[0], float(p[1]), float(p[2]), p[7], p[8]))
            except ValueError:
                pass
ngl = pd.DataFrame(rows, columns=["sta", "lat", "lon", "beg", "end"])
ngl["beg"] = pd.to_datetime(ngl.beg, errors="coerce"); ngl["end"] = pd.to_datetime(ngl.end, errors="coerce")
def near(st, la, lo, t, rkm=300.0):
    la1, lo1, la2, lo2 = map(np.radians, (la, lo, st.lat.to_numpy(), st.lon.to_numpy()))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    d = 2 * 6371.0 * np.arcsin(np.sqrt(np.minimum(h, 1)))
    ok = (d <= rkm) & (st.beg.to_numpy() <= np.datetime64(t - pd.Timedelta(days=365))) & (st.end.to_numpy() >= np.datetime64(t))
    return int(ok.sum())
T["n_dl"] = [near(dl, r.latitude, r.longitude, r.time_utc) for r in T.itertuples()]
T["n_ngl"] = [near(ngl, r.latitude, r.longitude, r.time_utc) for r in T.itertuples()]
print(f"NGL holds {len(ngl):,} stations; downloaded so far {len(dl):,}")
for M in (6.0, 7.0):
    s = T[T.magnitude >= M]
    print(f"M{M:.0f}+ quakes 2020-2026: {len(s)} | with >= 5 stations within 300 km (data from a year before to the day): "
          f"downloaded {int((s.n_dl >= 5).sum())}, all NGL {int((s.n_ngl >= 5).sum())} | with >= 1: downloaded {int((s.n_dl >= 1).sum())}, all NGL {int((s.n_ngl >= 1).sum())}")

# %% [110] 2026-12-11 06:01 UTC | Count NGL stations near 2010-2026 M6+ target quakes that are not yet downloaded, and the expected download size
import os
import numpy as np, pandas as pd
G = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "global")
T = pd.read_csv("results/strong_etas_targets.csv", parse_dates=["time_utc"]).drop_duplicates("comcat_id")
T = T[T.magnitude >= 6.0]
dl = pd.read_csv(f"{G}/gps_stations_downloaded.csv")
rows = []
with open(f"{G}/DataHoldings.txt") as fh:
    next(fh)
    for line in fh:
        p = line.split()
        if len(p) >= 11:
            try: rows.append((p[0], float(p[1]), float(p[2]), p[7], p[8], int(p[10])))
            except ValueError: pass
ngl = pd.DataFrame(rows, columns=["sta", "lat", "lon", "beg", "end", "nsol"])
ngl["beg"] = pd.to_datetime(ngl.beg, errors="coerce"); ngl["end"] = pd.to_datetime(ngl.end, errors="coerce")
ngl = ngl[(ngl.end >= "2010-01-01") & (ngl.nsol >= 365 * 3)]
la2, lo2 = np.radians(ngl.lat.to_numpy()), np.radians(ngl.lon.to_numpy())
need = np.zeros(len(ngl), bool)
for r in T.itertuples():
    la1, lo1 = np.radians(r.latitude), np.radians(r.longitude)
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    need |= 2 * 6371.0 * np.arcsin(np.sqrt(np.minimum(h, 1))) <= 300.0
new = ngl[need & ~ngl.sta.isin(dl.sta)]
mb_per_sol = (dl.bytes / dl.nsol).median() / 1e6
print(f"NGL stations with 3+ years of data since 2010 within 300 km of a 2010-2026 M6+ target: {need.sum():,}; already downloaded: {int((need & ngl.sta.isin(dl.sta)).sum()):,}; "
      f"to download: {len(new):,} (about {new.nsol.sum() * mb_per_sol / 1e3:.1f} GB at the size of the ones we have)")

# %% [111] 2026-12-11 06:08 UTC | Download the 1,573 missing NGL daily GPS series near past M6+ quakes (background, 8 threads)
import os, time, urllib.request, urllib.error
import numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
G = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "global")
T = pd.read_csv("results/strong_etas_targets.csv", parse_dates=["time_utc"]).drop_duplicates("comcat_id")
T = T[T.magnitude >= 6.0]
dl = pd.read_csv(f"{G}/gps_stations_downloaded.csv")
rows = []
with open(f"{G}/DataHoldings.txt") as fh:
    next(fh)
    for line in fh:
        p = line.split()
        if len(p) >= 11:
            try: rows.append((p[0], float(p[1]), float(p[2]), p[7], p[8], int(p[10])))
            except ValueError: pass
ngl = pd.DataFrame(rows, columns=["sta", "lat", "lon", "beg", "end", "nsol"])
ngl["beg"] = pd.to_datetime(ngl.beg, errors="coerce"); ngl["end"] = pd.to_datetime(ngl.end, errors="coerce")
ngl = ngl[(ngl.end >= "2010-01-01") & (ngl.nsol >= 365 * 3)].reset_index(drop=True)
la2, lo2 = np.radians(ngl.lat.to_numpy()), np.radians(ngl.lon.to_numpy())
need = np.zeros(len(ngl), bool)
for r in T.itertuples():
    la1, lo1 = np.radians(r.latitude), np.radians(r.longitude)
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    need |= 2 * 6371.0 * np.arcsin(np.sqrt(np.minimum(h, 1))) <= 300.0
todo = ngl[need & ~ngl.sta.isin(dl.sta)].reset_index(drop=True)
print("to download:", len(todo), flush=True)
def get(url, path, tries=3):
    for t in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                data = r.read()
            open(path, "wb").write(data)
            return len(data)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return 0
            time.sleep(2 + 3 * t)
        except Exception:
            time.sleep(2 + 3 * t)
    return -1
def one(s):
    path = f"{G}/tenv3/{s}.tenv3"
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return s, os.path.getsize(path)
    return s, get(f"https://geodesy.unr.edu/gps_timeseries/IGS20/tenv3/IGS20/{s}.tenv3", path)
t0 = time.time(); got = {}
with ThreadPoolExecutor(8) as ex:
    for i, (s, b) in enumerate(ex.map(one, todo.sta)):
        got[s] = b
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(todo)} in {time.time() - t0:.0f} s", flush=True)
todo["bytes"] = todo.sta.map(got)
allst = pd.concat([dl[["sta", "lat", "lon", "beg", "end", "nsol", "bytes"]], todo[["sta", "lat", "lon", "beg", "end", "nsol", "bytes"]]], ignore_index=True)
allst.to_csv(f"{G}/gps_stations_all.csv", index=False)
print(f"done in {time.time() - t0:.0f} s: ok {int((todo.bytes > 0).sum())}, missing at NGL {int((todo.bytes == 0).sum())}, failed {int((todo.bytes < 0).sum())}, "
      f"{todo.bytes.clip(lower=0).sum() / 1e9:.2f} GB; stations now {int((allst.bytes > 0).sum())}")

# %% [112] 2026-12-11 06:08 UTC | Check whether the USGS Slab2 model can be fetched (ScienceBase item listing)
import urllib.request, json
url = "https://www.sciencebase.gov/catalog/item/5aa1b00ee4b0b1c392e86467?format=json"
try:
    with urllib.request.urlopen(url, timeout=60) as r:
        j = json.load(r)
    files = j.get("files", [])
    print("title:", j.get("title"))
    print(len(files), "files")
    for f in files[:60]:
        print(f.get("name"), f.get("size"), (f.get("url") or "")[:120])
except Exception as e:
    print("error:", repr(e)[:500])

# %% [113] 2026-12-11 06:08 UTC | Download and unpack the Slab2 subduction geometry model (data only) into the cache
import os, urllib.request, tarfile, time, glob
G = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "global")
D = f"{G}/slab2"; os.makedirs(D, exist_ok=True)
url = "https://www.sciencebase.gov/catalog/file/get/5aa1b00ee4b0b1c392e86467?f=__disk__d5%2F91%2F39%2Fd591399bf4f249ab49ffec8a3"
arc = f"{D}/Slab2Distribute_Mar2018.tar.gz"
t0 = time.time()
if not (os.path.exists(arc) and os.path.getsize(arc) == 140213438):
    urllib.request.urlretrieve(url, arc)
print("archive bytes", os.path.getsize(arc), f"in {time.time() - t0:.0f} s")
with tarfile.open(arc) as tf:
    tf.extractall(f"{D}/x", filter="data")
files = sorted(glob.glob(f"{D}/x/**/*", recursive=True))
print(len(files), "entries")
print([os.path.relpath(f, D) for f in files if "cas_" in os.path.basename(f) or f.endswith(".txt")][:20])
print([os.path.basename(f) for f in files if "contour" in os.path.basename(f).lower()][:40])

# %% [114] 2026-12-11 06:08 UTC | Download and unpack Slab2 using the exact file link from the ScienceBase listing
import os, urllib.request, tarfile, time, glob, json
G = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "global")
D = f"{G}/slab2"; os.makedirs(D, exist_ok=True)
with urllib.request.urlopen("https://www.sciencebase.gov/catalog/item/5aa1b00ee4b0b1c392e86467?format=json", timeout=60) as r:
    j = json.load(r)
f = [x for x in j["files"] if x["name"] == "Slab2Distribute_Mar2018.tar.gz"][0]
arc = f"{D}/Slab2Distribute_Mar2018.tar.gz"
t0 = time.time()
if not (os.path.exists(arc) and os.path.getsize(arc) == f["size"]):
    urllib.request.urlretrieve(f["url"], arc)
print("archive bytes", os.path.getsize(arc), "expected", f["size"], f"in {time.time() - t0:.0f} s")
with tarfile.open(arc) as tf:
    tf.extractall(f"{D}/x", filter="data")
files = sorted(glob.glob(f"{D}/x/**/*", recursive=True))
print(len(files), "entries")
print(sorted({os.path.basename(p).split("_")[0] for p in files if os.path.isfile(p)}))
print([os.path.relpath(p, D) for p in files if os.path.basename(p).startswith("cas")])

# %% [115] 2026-12-11 06:12 UTC | Validate the causal global-form detector on the Cascadia tremor record (same episodes and date-shift null as before)
import os, sys, time, json
import numpy as np, pandas as pd
sys.path.insert(0, "slowslip"); sys.path.insert(0, "fastprecursor")
import importlib, detector as dt; importlib.reload(dt)
from fastprecursor.greens import okada_point
W_ = os.environ["QUAKE_WORKDIR"]; C = f"{W_}/.cache/cascadia"; G = f"{W_}/.cache/global"
SLAB = f"{G}/slab2/x/Slab2Distribute_Mar2018/Slab2_TXT"
t0 = time.time()
st = pd.read_csv(f"{C}/stations.csv"); st = st[st.bytes > 0]
MJD1 = 61041                                                    # 2026-01-01, as the Cascadia test
sites, E, N = dt.load_series(list(st.site), f"{C}/tenv3", MJD1)
st = st.set_index("site").loc[sites]; lat, lon = st.lat.to_numpy(), st.lon.to_numpy()
ND = E.shape[1]; SM = dt.step_mask(sites, f"{C}/steps.txt", ND)
NB = dt.neighbours(lat, lon)
src = dt.slab_sources(SLAB, lat, lon); src = src[src.region == "cas"].reset_index(drop=True)
print(f"{len(sites)} stations, {len(src)} Slab2 sources in Cascadia; load {time.time() - t0:.0f} s", flush=True)
Zall = []
for T in dt.TS:
    ae, an = dt.ramp_fit_causal(E, N, SM, T)
    Wt, R = dt.weights_residuals(ae, an, NB)
    Zall.append(dt.stack_z(Wt, R, lat, lon, src, okada_point))
    print(f"T={T}: {time.time() - t0:.0f} s", flush=True)
Zall = np.stack(Zall)
det = dt.detect(Zall, src)
np.savez_compressed(f"{C}/detector_causal.npz", Zall=Zall)
src.to_csv(f"{C}/causal_sources.csv", index=False); det.to_csv(f"{C}/causal_detections.csv", index=False)
# tremor episodes and the along-strike frame of the earlier validation (cell 12 rules)
z = np.load(f"{C}/prepared.npz"); tla, tlo, tdy = z["tr_lat"], z["tr_lon"], z["tr_day"].astype(int)
p0, p1 = np.array([46.0, -122.8]), np.array([50.0, -125.8]); LREF = 48.0
proj = lambda la, lo: ((lo - p0[1]) * 111.19 * np.cos(np.radians(LREF)), (la - p0[0]) * 111.19)
x1, y1 = proj(p1[0], p1[1]); Lk = np.hypot(x1, y1); ux, uy = x1 / Lk, y1 / Lk
def along(la, lo):
    x, y = proj(la, lo); return x * ux + y * uy, x * uy - y * ux
sT, cT = along(tla, tlo)
sel = (np.abs(cT) < 75) & (sT > -50) & (sT < Lk + 50) & (tdy >= 0) & (tdy < ND)
o = np.argsort(tdy[sel], kind="stable"); sT, tdy = sT[sel][o], tdy[sel][o]
cnt = np.bincount(tdy, minlength=ND)
act = np.where(cnt >= 50)[0]; eps = []; s0 = prev = act[0]
for d in list(act[1:]) + [10 ** 9]:
    if d - prev > 4:
        i0, i1 = np.searchsorted(tdy, [s0, prev + 1]); s_ = sT[i0:i1]
        eps.append((int(s0), int(prev), int(cnt[s0:prev + 1].sum()), float(np.percentile(s_, 5)), float(np.percentile(s_, 95))))
        s0 = d
    prev = d
st_a, en_a, n_a, s5_a, s95_a = (np.array([e[i] for e in eps]) for i in range(5))
maj = n_a >= 1000
sS, cS = along(src.lat.to_numpy(), src.lon.to_numpy())
instrip = (np.abs(cS) < 75) & (sS > -50) & (sS < Lk + 50)
D = det[instrip[det.src.to_numpy()]].reset_index(drop=True)
dd, TT, ss = D.day.to_numpy(), D["T"].to_numpy(), sS[D.src.to_numpy()]
def evaluate(dd):
    ov = (st_a[None] <= dd[:, None] + 10) & (en_a[None] >= dd[:, None] - TT[:, None] - 10)
    near = (ss[:, None] >= s5_a - 50) & (ss[:, None] <= s95_a + 50)
    ov20 = (st_a[None] <= dd[:, None] + 20) & (en_a[None] >= dd[:, None] - TT[:, None] - 20)
    return (ov & near), ~(ov20 & (n_a >= 300)).any(1)
M, fa = evaluate(dd); hit = M.any(0)
rng = np.random.default_rng(1); nul = []
for _ in range(2000):
    Mx, f_ = evaluate((dd + rng.integers(60, ND - 60)) % ND); nul.append((Mx.any(0)[maj].sum(), f_.sum()))
nul = np.array(nul)
res = dict(n_det_all=len(det), n_det_strip=len(D), major_hit=int(hit[maj].sum()), n_major=int(maj.sum()), false_alarms=int(fa.sum()),
           null_major=float(nul[:, 0].mean()), null_fa=float(nul[:, 1].mean()),
           p_major=float((1 + (nul[:, 0] >= hit[maj].sum()).sum()) / 2001), p_fa=float((1 + (nul[:, 1] <= fa.sum()).sum()) / 2001))
json.dump(res, open(f"{C}/causal_validation.json", "w"), indent=1)
print(res)
print(f"done in {time.time() - t0:.0f} s")

# %% [116] 2026-12-11 06:15 UTC | Run the causal slow-slip detector on all ~3,600 GPS stations and every Slab2 interface with coverage, 2010 to Nov 2026
import os, sys, time, json, hashlib
import numpy as np, pandas as pd
sys.path.insert(0, "slowslip"); sys.path.insert(0, "fastprecursor")
import detector as dt
from fastprecursor.greens import okada_point
W_ = os.environ["QUAKE_WORKDIR"]; G = f"{W_}/.cache/global"; C = f"{W_}/.cache/cascadia"
OUT = f"{G}/slowslip"; os.makedirs(OUT, exist_ok=True)
SLAB = f"{G}/slab2/x/Slab2Distribute_Mar2018/Slab2_TXT"
t0 = time.time()
a = pd.read_csv(f"{G}/gps_stations_all.csv"); a = a[a.bytes > 0][["sta", "lat", "lon"]].assign(dir=f"{G}/tenv3")
b = pd.read_csv(f"{C}/stations.csv"); b = b[b.bytes > 0].rename(columns={"site": "sta"})[["sta", "lat", "lon"]].assign(dir=f"{C}/tenv3")
st = pd.concat([a, b[~b.sta.isin(a.sta)]], ignore_index=True)
st["lon"] = (st.lon + 180) % 360 - 180
MJD1 = dt.mjd("2026-11-15")
parts = []
for d_, grp in st.groupby("dir"):
    s_, E_, N_ = dt.load_series(list(grp.sta), d_, MJD1)
    parts.append((s_, E_, N_))
sites = [s for p in parts for s in p[0]]
E = np.concatenate([p[1] for p in parts]); N = np.concatenate([p[2] for p in parts]); del parts
st = st.set_index("sta").loc[sites]; lat, lon = st.lat.to_numpy(), st.lon.to_numpy()
ND = E.shape[1]
SM = dt.step_mask(sites, f"{C}/steps.txt", ND)
print(f"{len(sites)} stations with >= 3 years; {ND} days; steps {int(SM.sum())}; load {time.time() - t0:.0f} s", flush=True)
NB = dt.neighbours(lat, lon)
src = dt.slab_sources(SLAB, lat, lon)
print(f"{len(src)} Slab2 sources with >= 5 stations within 200 km; by region: {src.region.value_counts().to_dict()}", flush=True)
Zall = []
for T in dt.TS:
    ae, an = dt.ramp_fit_causal(E, N, SM, T)
    Wt, R = dt.weights_residuals(ae, an, NB); del ae, an
    Zall.append(dt.stack_z(Wt, R, lat, lon, src, okada_point)); del Wt, R
    print(f"T={T}: {time.time() - t0:.0f} s", flush=True)
Zall = np.stack(Zall)
det = dt.detect(Zall, src)
det = det.join(src, on="src")
det["date"] = (pd.Timestamp("2010-01-01") + pd.to_timedelta(det.day, unit="D")).dt.date.astype(str)
src.to_csv(f"{OUT}/sources.csv", index_label="src")
det.to_csv(f"{OUT}/detections.csv", index=False)
np.savez_compressed(f"{OUT}/zmax.npz", Zmax=np.nanmax(Zall, 0).astype(np.float16), valid=np.isfinite(Zall).any(0))
pd.DataFrame({"sta": sites, "lat": lat, "lon": lon}).to_csv(f"{OUT}/stations_used.csv", index=False)
sha = hashlib.sha256(open("slowslip/detector.py", "rb").read()).hexdigest()
json.dump(dict(detector_sha256=sha, n_stations=len(sites), n_sources=int(len(src)), n_sources_with_z=int(np.isfinite(Zall).any((0, 2)).sum()),
               n_detections=int(len(det)), mjd1=MJD1), open(f"{OUT}/run_info.json", "w"), indent=1)
print(f"{len(det)} detections; per region: {det.region.value_counts().to_dict()}")
print(f"per year: {pd.Series(pd.to_datetime(det.date).dt.year).value_counts().sort_index().to_dict()}")
print(f"done in {time.time() - t0:.0f} s; detector sha256 {sha[:16]}")

# %% [117] 2026-12-11 06:21 UTC | Write the pre-registration of the slow-slip forecast test (with file fingerprints) before any comparison with earthquakes
import os, json, hashlib, datetime
import numpy as np, pandas as pd
W_ = os.environ["QUAKE_WORKDIR"]; G = f"{W_}/.cache/global"; OUT = f"{G}/slowslip"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
det = pd.read_csv(f"{OUT}/detections.csv"); info = json.load(open(f"{OUT}/run_info.json"))
zt = pd.read_csv(f"{G}/zones/zone_table.csv")
val = json.load(open(f"{W_}/.cache/cascadia/causal_validation.json"))
now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
md = f"""# Pre-registration: does GPS slow slip add forecast power beyond strong ETAS?

Written {now}, after the slow-slip detector ran and before any comparison of its detections with earthquakes. Every rule below is fixed; the results will be reported whatever they show.

## Question
Do slow-slip episodes detected in daily GPS raise the rate of earthquakes near them in the following four weeks, beyond what the study's strong ETAS model already forecasts?

## Fixed inputs
- Detector: `slowslip/detector.py`, sha256 `{info['detector_sha256']}`. Causal (each ramp ends on its detection day; past data only). Checked only against Cascadia tremor, never against earthquakes: {val['major_hit']} of {val['n_major']} major tremor episodes found, {val['false_alarms']} false alarms in {val['n_det_strip']} detections; with random date shifts {val['null_major']:.1f} and {val['null_fa']:.1f} (p < 0.001 for both).
- Detections: `.cache/global/slowslip/detections.csv`, sha256 `{sha(f'{OUT}/detections.csv')}`: {len(det)} detections, 2010-01-01 to 2026-11-14, from {info['n_stations']} NGL stations and {info['n_sources']} Slab2 interface sources (20, 35, 50 km depth).
- Test code: `slowslip/forecast_test.py`, sha256 `{sha('slowslip/forecast_test.py')}`.
- Forecast: the study's strong ETAS (fits `FITS/parameters_*_freebg_full.json`, fitted on 2000 to 2019) and its weekly engine (`etasfast/bench/score_fast.py`), weeks of 7 days from 2010-01-01.
- Earthquakes: the study's zone catalogues (ComCat, magnitudes rounded to 0.1). Zone completeness magnitudes range {zt.mc.min():.1f} to {zt.mc.max():.1f}.

## Combined forecast
1. Each detection (day d, source j) raises an alarm in the disk of 150 km around the source, over the weekly periods that start in (d, d + 28 days].
2. A detection within 300 km of an alarm still running on its next day extends that alarm to d + 28 instead of opening a new one, so alarms running in the same week never overlap.
3. Inside alarms the forecast is strong ETAS times a gain G; outside, strong ETAS unchanged.
4. Expected counts inside an alarm cell (disk, week, zone) come from strong ETAS: background plus the triggered rate of every earlier quake, each kernel's share inside the disk and the zone from 256 equal-mass points, times the week's cascade factor and the Gutenberg-Richter share above the target magnitude.
5. G = (N + 1) / (E + 1) from the alarm cells in weeks starting before 2020-01-01 (training), with N the observed and E the expected target quakes.

## Primary test
- Targets: zone quakes of magnitude 5.5 or more (no zone has completeness above {zt.mc.max():.1f}).
- Test period: weeks starting 2020-01-01 to 2026-12-04, using only alarms from detections made by 2026-11-14.
- Statistic: log-likelihood gain of the combined forecast over strong ETAS in the test period, dLL = N_test ln G - (G - 1) E_test.
- p-value: 1,000 cyclic shifts of all detection dates by one random offset between 60 days and the span minus 60 days; alarms rebuilt and G refitted on the training weeks for each; p = (1 + number of shifts with dLL at least the observed) / 1001.
- Success: p < 0.05 with G > 1.

## Secondary (reported whatever they show)
- Magnitude 6.0 and 7.0 targets, same procedure.
- Only detections not within 60 days after a magnitude 6 or larger quake within 300 km (removes afterslip).
- The gain inside alarms in the test period alone (N / E, 95% Poisson interval), and per Slab2 region (descriptive).
- Information gain per quake: exp(dLL / number of test-period targets within 150 km of a detector source).
"""
open("slow_slip_preregistration.md", "w").write(md)
print(md[:600]); print("... written slow_slip_preregistration.md")

# %% [118] 2026-12-11 06:22 UTC | Run the pre-registered slow-slip test: expected and observed counts in alarm cells per zone, gain fitted 2010-2019, scored 2020-2026, 1,000 date-shift nulls
import os, sys, json, time, pickle
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
sys.path.insert(0, "etasfast"); sys.path.insert(0, "etasfast/bench"); sys.path.insert(0, "slowslip")
import etasfast as ef
from etasfast import forecast as efc
from etasfast.core import time_integral
from score_fast import _Strong
import forecast_test as ft
g = globals()
OUT = f"{G}/slowslip"
src = pd.read_csv(f"{OUT}/sources.csv", index_col="src")
det = pd.read_csv(f"{OUT}/detections.csv")
Mts = (5.5, 6.0, 7.0)
t0 = time.time()
tables, checks = {}, []
for z in ZN:
    pj = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json"))
    tb = ft.zone_tables(z, pj, g, src, Mts, _Strong, efc, time_integral)
    if len(tb["active"]) == 0:
        continue
    tables[z] = tb
    r = tb["zone_direct"] / tb["Ds_sum"]
    checks.append((z, len(tb["active"]), float(np.median(r)), float(np.percentile(r, 5)), float(np.percentile(r, 95))))
print(f"zone tables: {len(tables)} zones with sources, {time.time() - t0:.0f} s")
ck = pd.DataFrame(checks, columns=["zone", "n_src", "ratio_med", "ratio_p5", "ratio_p95"])
print("check, whole-zone expected (quadrature) / engine direct counts: median of zone medians", round(ck.ratio_med.median(), 3),
      "range", round(ck.ratio_med.min(), 3), "-", round(ck.ratio_med.max(), 3))
with open(f"{OUT}/zone_tables.pkl", "wb") as fh:
    pickle.dump(dict(tables=tables, checks=ck), fh)
Wn = len(sw); T2w = int(np.searchsorted(sw, T2d_))
look = {z: np.full(len(src), -1, int) for z in tables}
for z, tb in tables.items():
    look[z][tb["active"]] = np.arange(len(tb["active"]))
slat, slon = src.lat.to_numpy(), src.lon.to_numpy()
def stats(days, srcs, Mt):
    al = ft.make_alarms(days, srcs, slat, slon)
    js, ks = ft.alarm_cells(al, Wn)
    Ntr = Etr = Nte = Ete = 0.0
    for z, tb in tables.items():
        rows = look[z][js]; m = rows >= 0
        r, k = rows[m], ks[m]
        E, Nn = tb["E"][Mt][r, k], tb["N"][Mt][r, k]
        tr = k < T2w
        Ntr += Nn[tr].sum(); Etr += E[tr].sum(); Nte += Nn[~tr].sum(); Ete += E[~tr].sum()
    Gn = (Ntr + 1) / (Etr + 1)
    return dict(N_train=Ntr, E_train=Etr, N_test=Nte, E_test=Ete, G=Gn, dLL=Nte * np.log(Gn) - (Gn - 1) * Ete, n_alarms=len(al))
ND = int(det.day.max()) + 1
ND = max(ND, 6162)
rng = np.random.default_rng(20261211)
offs = rng.integers(60, ND - 60, 1000)
# afterslip filter: detections within 60 days after an M6+ within 300 km (zone catalogues, real longitudes)
m6 = []
for z in ZN:
    ev = zone_events(z); e6 = ev[ev.magnitude >= 6.0]
    m6.append(pd.DataFrame({"id": e6.id, "t": e6.t - S0w, "lat": e6.latitude, "lon": ((e6.longitude + zones[z]["L0"] + 180) % 360) - 180}))
m6 = pd.concat(m6).drop_duplicates("id")
after = np.zeros(len(det), bool)
for i, r in enumerate(det.itertuples()):
    w = m6[(m6.t <= r.day) & (m6.t >= r.day - 60)]
    if len(w):
        after[i] = (ft.dist_km(r.lat, r.lon, w.lat.to_numpy(), w.lon.to_numpy()) <= 300).any()
res = {}
for label, D_ in (("all", det), ("no_afterslip", det[~after])):
    days, srcs = D_.day.to_numpy(), D_.src.to_numpy()
    for Mt in Mts:
        obs = stats(days, srcs, Mt)
        nul = np.array([stats((days + o) % ND, srcs, Mt)["dLL"] for o in offs])
        obs["p"] = float((1 + (nul >= obs["dLL"]).sum()) / (1 + len(nul)))
        obs["null_dLL_mean"] = float(nul.mean()); obs["null_dLL_p95"] = float(np.percentile(nul, 95))
        res[f"{label}_M{Mt}"] = obs
        print(f"{label:13s} M{Mt}: alarms {obs['n_alarms']}, train N/E {obs['N_train']:.0f}/{obs['E_train']:.1f}, G {obs['G']:.2f}, "
              f"test N/E {obs['N_test']:.0f}/{obs['E_test']:.1f}, dLL {obs['dLL']:+.2f}, p {obs['p']:.3f}", flush=True)
print(f"afterslip-filtered detections removed: {int(after.sum())} of {len(det)}")
json.dump(res, open(f"{OUT}/test_results.json", "w"), indent=1)
print(f"done in {time.time() - t0:.0f} s")

# %% [119] 2026-12-11 06:25 UTC | Inspect the saved zone tables and check that observed and expected counts agree overall near GPS sources (calibration)
import os, sys, json, pickle
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
sys.path.insert(0, "slowslip")
import importlib, forecast_test as ft; importlib.reload(ft)
OUT = f"{G}/slowslip"
zt = pickle.load(open(f"{OUT}/zone_tables.pkl", "rb"))
tables = zt["tables"]
src = pd.read_csv(f"{OUT}/sources.csv", index_col="src")
det = pd.read_csv(f"{OUT}/detections.csv")
res = json.load(open(f"{OUT}/test_results.json"))
z0 = next(iter(tables)); tb = tables[z0]
for k, v in tb.items():
    print(k, type(v).__name__, getattr(v, "shape", None) if not isinstance(v, dict) else {kk: getattr(vv, "shape", None) for kk, vv in v.items()})
print(tb["targets"].head(3).to_string())
Wn = len(sw); T2w = int(np.searchsorted(sw, T2d_))
rows = []
for z, tb in tables.items():
    for Mt in (5.5, 6.0, 7.0):
        E, N = tb["E"][Mt], tb["N"][Mt]
        rows.append((z, Mt, N[:, :T2w].sum(), E[:, :T2w].sum(), N[:, T2w:].sum(), E[:, T2w:].sum()))
cal = pd.DataFrame(rows, columns=["zone", "Mt", "Ntr", "Etr", "Nte", "Ete"])
s = cal.groupby("Mt")[["Ntr", "Etr", "Nte", "Ete"]].sum()
s["train N/E"] = s.Ntr / s.Etr; s["test N/E"] = s.Nte / s.Ete
print("all source-week cells (overlapping disks, so targets repeat):"); print(s.round(3).to_string())
c55 = cal[cal.Mt == 5.5].assign(r_tr=lambda d: d.Ntr / d.Etr, r_te=lambda d: d.Nte / d.Ete)
print(c55.sort_values("Etr", ascending=False).head(12).round(2).to_string(index=False))
print("weeks:", Wn, "first test week index", T2w, sw[T2w] if T2w < Wn else None)

# %% [120] 2026-12-11 06:26 UTC | Secondary checks for the slow-slip test: reproduce the result, null distributions, test-period ratio with Poisson interval, per-region counts, coverage share, power
from scipy import stats as sst
look = {z: np.full(len(src), -1, int) for z in tables}
for z, tb in tables.items():
    look[z][tb["active"]] = np.arange(len(tb["active"]))
slat, slon = src.lat.to_numpy(), src.lon.to_numpy()
def cells(days, srcs):
    al = ft.make_alarms(days, srcs, slat, slon)
    js, ks = ft.alarm_cells(al, Wn)
    return al, js, ks
def stats(days, srcs, Mt, detail=False):
    al, js, ks = cells(days, srcs)
    Ntr = Etr = Nte = Ete = 0.0; parts = []
    for z, tb in tables.items():
        rows = look[z][js]; m = rows >= 0
        r, k = rows[m], ks[m]
        E, Nn = tb["E"][Mt][r, k], tb["N"][Mt][r, k]
        tr = k < T2w
        Ntr += Nn[tr].sum(); Etr += E[tr].sum(); Nte += Nn[~tr].sum(); Ete += E[~tr].sum()
        if detail:
            parts.append(pd.DataFrame({"zone": z, "src": js[m], "k": k, "N": Nn, "E": E}))
    Gn = (Ntr + 1) / (Etr + 1)
    out = dict(N_train=Ntr, E_train=Etr, N_test=Nte, E_test=Ete, G=Gn, dLL=Nte * np.log(Gn) - (Gn - 1) * Ete, n_alarms=len(al))
    if detail:
        out["cells"] = pd.concat(parts, ignore_index=True)
    return out
ND = max(int(det.day.max()) + 1, 6162)
rng = np.random.default_rng(20261211)
offs = rng.integers(60, ND - 60, 1000)
m6 = []
for z in ZN:
    ev = zone_events(z); e6 = ev[ev.magnitude >= 6.0]
    m6.append(pd.DataFrame({"id": e6.id, "t": e6.t - S0w, "lat": e6.latitude, "lon": ((e6.longitude + zones[z]["L0"] + 180) % 360) - 180}))
m6 = pd.concat(m6).drop_duplicates("id")
after = np.zeros(len(det), bool)
for i, r in enumerate(det.itertuples()):
    w = m6[(m6.t <= r.day) & (m6.t >= r.day - 60)]
    if len(w):
        after[i] = (ft.dist_km(r.lat, r.lon, w.lat.to_numpy(), w.lon.to_numpy()) <= 300).any()
sets = {"all": det, "no_afterslip": det[~after]}
obs, nulls, null_ratio = {}, {}, {}
for lab, D_ in sets.items():
    d_, s_ = D_.day.to_numpy(), D_.src.to_numpy()
    o = stats(d_, s_, 5.5, detail=True); obs[lab] = o
    nl = [stats((d_ + off) % ND, s_, 5.5) for off in offs]
    nulls[lab] = np.array([x["dLL"] for x in nl])
    null_ratio[lab] = np.array([x["N_test"] / x["E_test"] for x in nl])
    p = (1 + (nulls[lab] >= o["dLL"]).sum()) / 1001
    pr = (1 + (null_ratio[lab] >= o["N_test"] / o["E_test"]).sum()) / 1001
    lo, hi = sst.chi2.ppf(0.025, 2 * o["N_test"]) / 2, sst.chi2.ppf(0.975, 2 * o["N_test"] + 2) / 2
    lo2, hi2 = sst.chi2.ppf(0.025, 2 * (o["N_train"] + o["N_test"])) / 2, sst.chi2.ppf(0.975, 2 * (o["N_train"] + o["N_test"]) + 2) / 2
    Eall = o["E_train"] + o["E_test"]
    print(f"{lab}: dLL {o['dLL']:+.2f} p {p:.3f} (reproduced) | null dLL median {np.median(nulls[lab]):+.2f}, p95 {np.percentile(nulls[lab], 95):+.2f}")
    print(f"   test N/E {o['N_test']:.0f}/{o['E_test']:.2f} = {o['N_test']/o['E_test']:.2f}, 95% Poisson CI {lo/o['E_test']:.2f}-{hi/o['E_test']:.2f}; "
          f"share of date-shifted alarm sets with a test ratio this high: {pr:.3f} (post hoc)")
    print(f"   train+test N/E {o['N_train']+o['N_test']:.0f}/{Eall:.2f} = {(o['N_train']+o['N_test'])/Eall:.2f}, 95% CI {lo2/Eall:.2f}-{hi2/Eall:.2f}")
# coverage: unique M5.5+ targets in all zones vs near an active GPS source vs inside alarm cells
tg = pd.read_csv("results/strong_etas_targets.csv")
print("targets file columns:", list(tg.columns)[:12], "periods:", tg.period.unique()[:5])
near = pd.concat([tb["targets"][["id", "t", "magnitude"]] for tb in tables.values()]).drop_duplicates("id")
for Mt in (5.5, 6.0, 7.0):
    a = tg[(tg.magnitude >= Mt)]
    ntr_all, nte_all = (a.period == a.period.unique()[0]).sum(), None
    nn = near[near.magnitude >= Mt]
    print(f"M{Mt}+: all-zone targets by period {a.groupby('period').size().to_dict()}; within 150 km of a GPS source: train {(nn.t < T2d_).sum()}, test {(nn.t >= T2d_).sum()}")
cl = obs["all"]["cells"].assign(region=lambda d: src.region.to_numpy()[d.src.to_numpy()], period=lambda d: np.where(d.k < T2w, "train", "test"))
reg = cl.groupby(["region", "period"])[["N", "E"]].sum().unstack("period").fillna(0)
reg.columns = [f"{a}_{b}" for a, b in reg.columns]
print(reg.round(2).sort_values("E_train", ascending=False).to_string())
# power: chance the pre-registered test passes (p<0.05) if alarms truly multiplied the rate by g
o = obs["all"]; thr = np.quantile(nulls["all"], 0.95); rs = np.random.default_rng(1)
power = {}
for g_ in (1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0):
    ntr = rs.poisson(g_ * o["E_train"], 20000); nte = rs.poisson(g_ * o["E_test"], 20000)
    Gs = (ntr + 1) / (o["E_train"] + 1); d = nte * np.log(Gs) - (Gs - 1) * o["E_test"]
    power[g_] = float((d > thr).mean())
print("power of the pre-registered test (all detections, M5.5):", {k: round(v, 2) for k, v in power.items()})

# %% [121] 2026-12-11 06:27 UTC | Count all M5.5+ targets per period, list the test-period quakes that fell inside alarms, and save the secondary results
tot = {}
for Mt in (5.5, 6.0, 7.0):
    ntr = nte = 0
    for z in ZN:
        ev = zone_events(z); tt = ev.t[(ev.magnitude >= Mt) & (ev.t >= S0w) & (ev.t < S0w + 7 * W)].to_numpy()
        ntr += int((tt < T2d_).sum()); nte += int((tt >= T2d_).sum())
    tot[Mt] = (ntr, nte)
print("all-zone targets (train, test):", tot)
# which test-period quakes fell inside alarm cells
rows = []
c = obs["all"]["cells"]; c = c[(c.k >= T2w) & (c.N > 0)]
al_all, js_all, ks_all = cells(det.day.to_numpy(), det.src.to_numpy())
for r in c.itertuples():
    tb = tables[r.zone]; tg = tb["targets"]
    wk = ((tg.t.to_numpy() - S0w) // 7).astype(int)
    hit = tg[(wk == r.k) & (tg.magnitude >= 5.5) & tg.near_src.map(lambda s: r.src in set(s))]
    for e in hit.itertuples():
        rows.append(dict(region=src.region.iloc[r.src], src=r.src, week=str((D0 + pd.Timedelta(days=float(sw[r.k]))).date()),
                         quake_time=str(e.time)[:16], M=e.magnitude, lat=e.latitude, E_cell=round(r.E, 3)))
hits = pd.DataFrame(rows).drop_duplicates(["quake_time", "M"])
print(hits.to_string(index=False))
# the detections that opened the Sumatra test alarms
ds = det[(det.region == "sum") & (det.day >= (T2d_ - S0w))][["date", "z", "T", "src", "lat", "lon"]]
print(ds.to_string(index=False))
sec = {lab: {k: (float(v) if not isinstance(v, pd.DataFrame) else None) for k, v in o.items() if k != "cells"} for lab, o in obs.items()}
for lab in sec:
    sec[lab]["p"] = float((1 + (nulls[lab] >= obs[lab]["dLL"]).sum()) / 1001)
    sec[lab]["null_dLL_median"] = float(np.median(nulls[lab])); sec[lab]["null_dLL_p95"] = float(np.percentile(nulls[lab], 95))
sec["power_all_M5.5"] = power
sec["targets_all_zones"] = {str(k): v for k, v in tot.items()}
sec["targets_near_gps_source"] = {str(Mt): [int(((near.magnitude >= Mt) & (near.t < T2d_)).sum()), int(((near.magnitude >= Mt) & (near.t >= T2d_)).sum())] for Mt in (5.5, 6.0, 7.0)}
json.dump(sec, open(f"{OUT}/test_secondary.json", "w"), indent=1)
np.savez(f"{OUT}/test_nulls.npz", offs=offs, null_all=nulls["all"], null_noaft=nulls["no_afterslip"], ratio_all=null_ratio["all"], ratio_noaft=null_ratio["no_afterslip"])
hits.to_csv(f"{OUT}/test_alarm_hits.csv", index=False)
print("saved")

# %% [122] 2026-12-11 06:28 UTC | Post-hoc check of the Sumatra excess: date-shift Sumatra detections only and compare quakes and distinct alarms with a quake in the test period
def region_stats(days, srcs, Mt=5.5):
    al, js, ks = cells(days, srcs)
    # alarm id per cell, to count distinct alarms that caught at least one quake
    out = dict(Ntr=0., Etr=0., Nte=0., Ete=0.)
    alarm_hit_te = set(); alarm_hit_tr = set()
    # rebuild cell -> alarm index map
    aid = []
    for i, a in enumerate(al):
        ks_a = np.arange(int(np.floor(a[0] / 7)) + 1, int(np.floor(a[1] / 7)) + 1) if False else None
    for z, tb in tables.items():
        rows = look[z][js]; m = rows >= 0
        r, k = rows[m], ks[m]
        E, Nn = tb["E"][Mt][r, k], tb["N"][Mt][r, k]
        tr = k < T2w
        out["Ntr"] += Nn[tr].sum(); out["Etr"] += E[tr].sum(); out["Nte"] += Nn[~tr].sum(); out["Ete"] += E[~tr].sum()
        for jj, kk, nn in zip(js[m], k, Nn):
            if nn > 0:
                (alarm_hit_tr if kk < T2w else alarm_hit_te).add((jj, kk // 4))
    out["hit_te"] = len(alarm_hit_te); out["hit_tr"] = len(alarm_hit_tr)
    return out
for reg_ in ("sum", "alu", "ryu", "kur"):
    D_ = det[det.region == reg_]; d_, s_ = D_.day.to_numpy(), D_.src.to_numpy()
    o = region_stats(d_, s_)
    nl = [region_stats((d_ + off) % ND, s_) for off in offs]
    rt = np.array([x["Nte"] / max(x["Ete"], 1e-9) for x in nl]); ht = np.array([x["hit_te"] for x in nl])
    rtr = np.array([x["Ntr"] / max(x["Etr"], 1e-9) for x in nl])
    print(f"{reg_}: {len(D_)} detections | test N/E {o['Nte']:.0f}/{o['Ete']:.2f}, share of shifts with ratio >= this {np.mean(rt >= o['Nte']/o['Ete']):.3f}; "
          f"distinct alarm-months with a quake {o['hit_te']} (shift median {np.median(ht):.0f}, share >= {np.mean(ht >= o['hit_te']):.3f}) | "
          f"train N/E {o['Ntr']:.0f}/{o['Etr']:.2f}, share >= {np.mean(rtr >= o['Ntr']/max(o['Etr'],1e-9)):.3f}")

# %% [123] 2026-12-11 06:29 UTC | Check whether Sumatra detections that preceded quakes were themselves preceded by nearby quakes (possible contamination of the GPS signal)
allev = []
for z in ZN:
    ev = zone_events(z)
    allev.append(pd.DataFrame({"id": ev.id, "t": ev.t - S0w, "M": ev.magnitude, "lat": ev.latitude,
                               "lon": ((ev.longitude + zones[z]["L0"] + 180) % 360) - 180, "depth": ev.depth}))
allev = pd.concat(allev).drop_duplicates("id").sort_values("t").reset_index(drop=True)
print("catalog magnitude floor near Sumatra:", allev[(allev.lat.between(-6, 6)) & (allev.lon.between(94, 106))].M.min())
D_ = det[det.region == "sum"].copy()
al_s, js_s, ks_s = cells(D_.day.to_numpy(), D_.src.to_numpy())
rows = []
for r in D_.itertuples():
    near = allev[(ft.dist_km(r.lat, r.lon, allev.lat.to_numpy(), allev.lon.to_numpy()) <= 150)]
    pre = near[(near.t > r.day - r.T - 10) & (near.t <= r.day)]
    post = near[(near.t > r.day) & (near.t <= r.day + 28) & (near.M >= 5.5)]
    rows.append(dict(date=r.date, z=round(r.z, 1), T=r.T, src=r.src, period="test" if r.day >= T2d_ - S0w else "train",
                     n_pre45=int((pre.M >= 4.5).sum()), maxM_pre=float(pre.M.max()) if len(pre) else np.nan,
                     n_post55=len(post), maxM_post=float(post.M.max()) if len(post) else np.nan))
tab = pd.DataFrame(rows)
tab["hit"] = tab.n_post55 > 0
print(tab.groupby(["period", "hit"]).agg(n=("z", "size"), z_med=("z", "median"), pre45_mean=("n_pre45", "mean"),
                                          share_pre_M5=("maxM_pre", lambda s: float((s >= 5.0).mean()))).round(2).to_string())
print(tab[tab.hit].to_string(index=False))

# %% [124] 2026-12-11 06:30 UTC | Sensitivity of the Sumatra excess to the alarm radius, alarm length, detection threshold and target magnitude, one change at a time (post hoc)
import time
sys.path.insert(0, "etasfast"); sys.path.insert(0, "etasfast/bench")
from etasfast import forecast as efc
from etasfast.core import time_integral
from score_fast import _Strong
g = globals()
sum_src = set(np.where(src.region.to_numpy() == "sum")[0])
zs_sum = [z for z, tb in tables.items() if sum_src & set(tb["active"].tolist())]
print("zones holding Sumatra sources:", zs_sum)
tabR = {150.0: {z: tables[z] for z in zs_sum}}
t0 = time.time()
for R in (100.0, 200.0):
    ft.R_ALARM = R; tabR[R] = {}
    for z in zs_sum:
        pj = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json"))
        tabR[R][z] = ft.zone_tables(z, pj, g, src, (5.5, 6.0), _Strong, efc, time_integral)
ft.R_ALARM = 150.0
print(f"tables for R=100,200 in {time.time()-t0:.0f} s")
def reg_stats(days, srcs, tabs, Mt):
    al = ft.make_alarms(days, srcs, slat, slon); js, ks = ft.alarm_cells(al, Wn)
    o = dict(Ntr=0., Etr=0., Nte=0., Ete=0.)
    for z, tb in tabs.items():
        lk = np.full(len(src), -1, int); lk[tb["active"]] = np.arange(len(tb["active"]))
        rows_ = lk[js]; m = rows_ >= 0; r, k = rows_[m], ks[m]
        E, Nn = tb["E"][Mt][r, k], tb["N"][Mt][r, k]; tr = k < T2w
        o["Ntr"] += Nn[tr].sum(); o["Etr"] += E[tr].sum(); o["Nte"] += Nn[~tr].sum(); o["Ete"] += E[~tr].sum()
    return o
variants = [("pre-registered settings", 150.0, 28, 5.0, 5.5), ("radius 100 km", 100.0, 28, 5.0, 5.5), ("radius 200 km", 200.0, 28, 5.0, 5.5),
            ("alarm 14 days", 150.0, 14, 5.0, 5.5), ("alarm 56 days", 150.0, 56, 5.0, 5.5), ("detections z>=6", 150.0, 28, 6.0, 5.5),
            ("detections z>=7", 150.0, 28, 7.0, 5.5), ("targets M6+", 150.0, 28, 5.0, 6.0)]
Ds = det[det.region == "sum"]
sens = []
for lab, R, days_, zmin, Mt in variants:
    ft.ALARM_DAYS = days_
    D_ = Ds[Ds.z >= zmin]; d_, s_ = D_.day.to_numpy(), D_.src.to_numpy()
    o = reg_stats(d_, s_, tabR[R], Mt)
    nl = [reg_stats((d_ + off) % ND, s_, tabR[R], Mt) for off in offs]
    rte = np.array([x["Nte"] / max(x["Ete"], 1e-9) for x in nl]); rtr = np.array([x["Ntr"] / max(x["Etr"], 1e-9) for x in nl])
    sens.append(dict(variant=lab, detections=len(D_), test_N=o["Nte"], test_E=round(o["Ete"], 2), test_ratio=round(o["Nte"] / o["Ete"], 2),
                     test_p=round(float(np.mean(rte >= o["Nte"] / o["Ete"])), 3), train_N=o["Ntr"], train_E=round(o["Etr"], 2),
                     train_ratio=round(o["Ntr"] / o["Etr"], 2), train_p=round(float(np.mean(rtr >= o["Ntr"] / o["Etr"])), 3)))
ft.ALARM_DAYS = 28
sens = pd.DataFrame(sens); print(sens.to_string(index=False))
sens.to_csv(f"{OUT}/sumatra_sensitivity.csv", index=False)

# %% [125] 2026-12-11 06:32 UTC | Draw the slow-slip test figure: worldwide observed vs expected inside alarms, and the Sumatra timeline of detections and quakes
# (helper-library setup for figure styling and paper lookups omitted)
import matplotlib.pyplot as plt, matplotlib.dates as mdates
from PIL import Image
apply_figure_style()
print("cwd", os.getcwd())
# ---- data for panel b: Sumatra quakes (M5.5+, within 150 km of a Sumatra source) and the ones inside alarm cells
tq = []
for z in zs_sum:
    tg = tables[z]["targets"]
    m = (tg.magnitude >= 5.5) & tg.near_src.map(lambda s: bool(sum_src & set(s)))
    tq.append(tg[m][["id", "t", "magnitude", "latitude"]])
tq = pd.concat(tq).drop_duplicates("id")
tq["week"] = ((tq.t - S0w) // 7).astype(int)
cs = obs["all"]["cells"]; cs = cs[cs.src.isin(sum_src) & (cs.N > 0)]
caught = set()
for r in cs.itertuples():
    tg = tables[r.zone]["targets"]
    wk = ((tg.t.to_numpy() - S0w) // 7).astype(int)
    caught |= set(tg[(wk == r.k) & (tg.magnitude >= 5.5) & tg.near_src.map(lambda s: r.src in set(s))].id)
tq["caught"] = tq.id.isin(caught)
tq["date"] = D0 + pd.to_timedelta(tq.t, unit="D")
Ds_ = det[det.region == "sum"].assign(date=lambda d: pd.to_datetime(d.date))
print("Sumatra M5.5+ near sources:", len(tq), "caught in alarms:", int(tq.caught.sum()), "| detections:", len(Ds_))
# ---- figure
# Methods: slow_slip_test.png
# 1. Slow-slip detections: 413 causal GPS detections (2010-2026) from 3,283 Nevada Geodetic Laboratory stations, sources on the Slab2 plate interface.
# 2. Each detection opens a 150-km, 28-day alarm (nearby detections extend a running alarm); quakes counted are M5.5+ in the weeks starting inside the alarm.
# 3. Expected counts are the strong-ETAS weekly forecasts for the same alarm areas and weeks.
# 4. Panel a: observed / expected with exact 95% Poisson intervals, all detections and with detections within 60 days after a nearby M6+ removed.
# 5. Panel b: Sumatra-Java detections and the M5.5+ quakes within 150 km of a Sumatra GPS source, by date and latitude; filled circles fell inside an alarm.
ALARM = "#D55E00"; BASE = "#0072B2"; GREY = "0.55"
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1, 2.3], wspace=0.32))
xs = {"2010-2019": 0, "2020-2026": 1}
for lab, col, dx, name in (("all", BASE, -0.09, "all detections"), ("no_afterslip", ALARM, 0.09, "after-slip removed")):
    o = obs[lab]
    for per, N_, E_ in (("2010-2019", o["N_train"], o["E_train"]), ("2020-2026", o["N_test"], o["E_test"])):
        lo_, hi_ = sst.chi2.ppf(0.025, 2 * N_) / 2 / E_, sst.chi2.ppf(0.975, 2 * N_ + 2) / 2 / E_
        ax1.errorbar(xs[per] + dx, N_ / E_, yerr=[[N_ / E_ - lo_], [hi_ - N_ / E_]], fmt="o", color=col, ms=5, lw=1.2, capsize=0,
                     label=name if per == "2010-2019" else None)
ax1.axhline(1, color=GREY, lw=0.8, ls="--")
ax1.set_xticks([0, 1]); ax1.set_xticklabels(["2010-2019\n(fit)", "2020-2026\n(test)"])
ax1.set_xlim(-0.5, 1.5); ax1.set_ylim(0, 3.2)
ax1.set_ylabel("Quakes / model expectation")
ax1.set_title("Worldwide: no reliable boost", loc="left")
ax1.legend(loc="upper left", frameon=False, handletextpad=0.2, borderaxespad=0.2)
ax2.scatter(tq.date[~tq.caught], tq.latitude[~tq.caught], s=9 + 6 * (tq.magnitude[~tq.caught] - 5.5) ** 2 * 4, facecolors="none", edgecolors=GREY, lw=0.6, label="M5.5+ quake", zorder=2)
ax2.scatter(tq.date[tq.caught], tq.latitude[tq.caught], s=9 + 6 * (tq.magnitude[tq.caught] - 5.5) ** 2 * 4, color=ALARM, edgecolors="white", lw=0.4, label="quake inside an alarm", zorder=4)
ax2.scatter(Ds_.date, Ds_.lat, marker="|", s=40, color=BASE, lw=1.0, label="GPS detection", zorder=3)
ax2.axvline(pd.Timestamp("2020-01-01"), color=GREY, lw=0.8, ls="--")
ax2.set_ylabel("Latitude (°)"); ax2.set_title("Sumatra: alarms caught 18 quakes, 5.8 expected", loc="left")
ax2.xaxis.set_major_locator(mdates.YearLocator(2)); ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax2.set_xlim(pd.Timestamp("2010-01-01"), pd.Timestamp("2027-01-01"))
ax2.legend(loc="lower left", frameon=False, ncol=3, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.1)
yl = ax2.get_ylim(); ax2.set_ylim(yl[0] - 2.5, yl[1] + 0.5)
ax2.margins(x=0.02)
panel_letter(ax1, "a"); panel_letter(ax2, "b", dx=-0.08)
fig.savefig("slow_slip_test.png")
plt.close(fig)

# %% [126] 2026-12-11 06:32 UTC | Redraw the slow-slip test figure with even legend markers and run the layout checks
apply_figure_style()
# Methods: slow_slip_test.png
# 1. Slow-slip detections: 413 causal GPS detections (2010-2026) from 3,283 Nevada Geodetic Laboratory stations, sources on the Slab2 plate interface.
# 2. Each detection opens a 150-km, 28-day alarm (nearby detections extend a running alarm); quakes counted are M5.5+ in the weeks starting inside the alarm.
# 3. Expected counts are the strong-ETAS weekly forecasts for the same alarm areas and weeks.
# 4. Panel a: observed / expected with exact 95% Poisson intervals, all detections and with detections within 60 days after a nearby M6+ removed.
# 5. Panel b: Sumatra-Java detections and the M5.5+ quakes within 150 km of a Sumatra GPS source, by date and latitude; filled circles fell inside an alarm.
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1, 2.3], wspace=0.32))
for lab, col, dx, name in (("all", BASE, -0.09, "all detections"), ("no_afterslip", ALARM, 0.09, "after-slip removed")):
    o = obs[lab]
    for per, N_, E_ in (("2010-2019", o["N_train"], o["E_train"]), ("2020-2026", o["N_test"], o["E_test"])):
        lo_, hi_ = sst.chi2.ppf(0.025, 2 * N_) / 2 / E_, sst.chi2.ppf(0.975, 2 * N_ + 2) / 2 / E_
        ax1.errorbar(xs[per] + dx, N_ / E_, yerr=[[N_ / E_ - lo_], [hi_ - N_ / E_]], fmt="o", color=col, ms=5, lw=1.2, capsize=0,
                     label=name if per == "2010-2019" else None)
ax1.axhline(1, color=GREY, lw=0.8, ls="--")
ax1.set_xticks([0, 1]); ax1.set_xticklabels(["2010-2019\n(fit)", "2020-2026\n(test)"])
ax1.set_xlim(-0.5, 1.5); ax1.set_ylim(0, 3.2)
ax1.set_ylabel("Quakes / model expectation")
ax1.set_title("Worldwide: no reliable boost", loc="left")
ax1.legend(loc="upper left", frameon=False, handletextpad=0.2, borderaxespad=0.2)
sz = lambda m: 9 + 24 * (m - 5.5) ** 2
ax2.scatter(tq.date[~tq.caught], tq.latitude[~tq.caught], s=sz(tq.magnitude[~tq.caught]), facecolors="none", edgecolors=GREY, lw=0.6, label="M5.5+ quake", zorder=2)
ax2.scatter(tq.date[tq.caught], tq.latitude[tq.caught], s=sz(tq.magnitude[tq.caught]), color=ALARM, edgecolors="white", lw=0.4, label="quake inside an alarm", zorder=4)
ax2.scatter(Ds_.date, Ds_.lat, marker="|", s=40, color=BASE, lw=1.0, label="GPS detection", zorder=3)
ax2.axvline(pd.Timestamp("2020-01-01"), color=GREY, lw=0.8, ls="--")
ax2.set_ylabel("Latitude (°)"); ax2.set_title("Sumatra: alarms caught 18 quakes, 5.8 expected", loc="left")
ax2.xaxis.set_major_locator(mdates.YearLocator(2)); ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax2.set_xlim(pd.Timestamp("2009-10-01"), pd.Timestamp("2027-03-01"))
lg = ax2.legend(loc="lower left", frameon=False, ncol=3, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.1, scatterpoints=1)
for h in lg.legend_handles[:2]:
    h.set_sizes([25])
yl = ax2.get_ylim(); ax2.set_ylim(yl[0] - 2.5, yl[1] + 0.5)
panel_letter(ax1, "a"); panel_letter(ax2, "b", dx=-0.08)
fig.savefig("slow_slip_test.png")
scratch = pathlib.Path(os.environ.get("QUAKE_WORKDIR", ".")).absolute() / ".cache"
scratch.mkdir(parents=True, exist_ok=True)
final_w, min_pt = 7.2, 7
found = render_check(fig, final_width_in=final_w, min_pt=min_pt)
findings = {k: v for k, v in found.items() if v}
saved_dpi = round(Image.open("slow_slip_test.png").info.get("dpi", (0,))[0], 1) or 400
saved_w = round(Image.open("slow_slip_test.png").size[0] / saved_dpi, 2)
print(f"layout check: {saved_w} in wide (target {final_w} in);", f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")):
    stale.unlink(missing_ok=True)
im = Image.open("slow_slip_test.png"); w = round(final_w * 100)
im.resize((w, round(im.height * w / im.width))).save(scratch / "whole.png")
for letter, box in panel_crops(fig, dpi=saved_dpi).items():
    Image.open("slow_slip_test.png").crop(box).save(scratch / f"crop_{letter}.png")
print(f"saved in {scratch}: whole.png", *sorted(p.name for p in scratch.glob("crop_*.png")))
plt.close(fig)

# %% [127] 2026-12-11 06:33 UTC | Give panel a's legend more headroom and re-run the layout check
apply_figure_style()
# Methods: slow_slip_test.png
# 1. Slow-slip detections: 413 causal GPS detections (2010-2026) from 3,283 Nevada Geodetic Laboratory stations, sources on the Slab2 plate interface.
# 2. Each detection opens a 150-km, 28-day alarm (nearby detections extend a running alarm); quakes counted are M5.5+ in the weeks starting inside the alarm.
# 3. Expected counts are the strong-ETAS weekly forecasts for the same alarm areas and weeks.
# 4. Panel a: observed / expected with exact 95% Poisson intervals, all detections and with detections within 60 days after a nearby M6+ removed.
# 5. Panel b: Sumatra-Java detections and the M5.5+ quakes within 150 km of a Sumatra GPS source, by date and latitude; filled circles fell inside an alarm.
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1, 2.3], wspace=0.32))
for lab, col, dx, name in (("all", BASE, -0.09, "all detections"), ("no_afterslip", ALARM, 0.09, "after-slip removed")):
    o = obs[lab]
    for per, N_, E_ in (("2010-2019", o["N_train"], o["E_train"]), ("2020-2026", o["N_test"], o["E_test"])):
        lo_, hi_ = sst.chi2.ppf(0.025, 2 * N_) / 2 / E_, sst.chi2.ppf(0.975, 2 * N_ + 2) / 2 / E_
        ax1.errorbar(xs[per] + dx, N_ / E_, yerr=[[N_ / E_ - lo_], [hi_ - N_ / E_]], fmt="o", color=col, ms=5, lw=1.2, capsize=0,
                     label=name if per == "2010-2019" else None)
ax1.axhline(1, color=GREY, lw=0.8, ls="--")
ax1.set_xticks([0, 1]); ax1.set_xticklabels(["2010-2019\n(fit)", "2020-2026\n(test)"])
ax1.set_xlim(-0.5, 1.5); ax1.set_ylim(0, 3.7)
ax1.set_ylabel("Quakes / model expectation")
ax1.set_title("Worldwide: no reliable boost", loc="left")
ax1.legend(loc="upper left", frameon=False, handletextpad=0.2, borderaxespad=0.1)
ax2.scatter(tq.date[~tq.caught], tq.latitude[~tq.caught], s=sz(tq.magnitude[~tq.caught]), facecolors="none", edgecolors=GREY, lw=0.6, label="M5.5+ quake", zorder=2)
ax2.scatter(tq.date[tq.caught], tq.latitude[tq.caught], s=sz(tq.magnitude[tq.caught]), color=ALARM, edgecolors="white", lw=0.4, label="quake inside an alarm", zorder=4)
ax2.scatter(Ds_.date, Ds_.lat, marker="|", s=40, color=BASE, lw=1.0, label="GPS detection", zorder=3)
ax2.axvline(pd.Timestamp("2020-01-01"), color=GREY, lw=0.8, ls="--")
ax2.set_ylabel("Latitude (°)"); ax2.set_title("Sumatra: alarms caught 18 quakes, 5.8 expected", loc="left")
ax2.xaxis.set_major_locator(mdates.YearLocator(2)); ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax2.set_xlim(pd.Timestamp("2009-10-01"), pd.Timestamp("2027-03-01"))
lg = ax2.legend(loc="lower left", frameon=False, ncol=3, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.1, scatterpoints=1)
for h in lg.legend_handles[:2]:
    h.set_sizes([25])
yl = ax2.get_ylim(); ax2.set_ylim(yl[0] - 2.5, yl[1] + 0.5)
panel_letter(ax1, "a"); panel_letter(ax2, "b", dx=-0.08)
fig.savefig("slow_slip_test.png")
found = render_check(fig, final_width_in=final_w, min_pt=min_pt)
findings = {k: v for k, v in found.items() if v}
saved_w = round(Image.open("slow_slip_test.png").size[0] / saved_dpi, 2)
print(f"layout check: {saved_w} in wide (target {final_w} in);", f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")):
    stale.unlink(missing_ok=True)
im = Image.open("slow_slip_test.png"); w = round(final_w * 100)
im.resize((w, round(im.height * w / im.width))).save(scratch / "whole.png")
for letter, box in panel_crops(fig, dpi=saved_dpi).items():
    Image.open("slow_slip_test.png").crop(box).save(scratch / f"crop_{letter}.png")
plt.close(fig)

# %% [128] 2026-12-11 06:33 UTC | Check how many GPS stations near the Sumatra sources report data each year (does the network go quiet after 2023?)
su = pd.read_csv(f"{OUT}/stations_used.csv")
print(su.columns.tolist()[:10], len(su))
gi = pd.read_csv(f"{G}/gps_stations_all.csv")
ss = src.iloc[sorted(sum_src)]
from scipy.spatial import cKDTree as _T
tr_ = _T(ft.xyz(ss.lat.to_numpy(), ss.lon.to_numpy()))
d_, _ = tr_.query(ft.xyz(gi.lat.to_numpy(), ((gi.lon.to_numpy() + 180) % 360) - 180), k=1)
near_st = gi[d_ <= ft.chord(200)].copy()
near_st["beg"] = pd.to_datetime(near_st.beg); near_st["end"] = pd.to_datetime(near_st.end)
print("stations within 200 km of a Sumatra source:", len(near_st))
yrs = range(2008, 2027)
print({y: int(((near_st.beg <= f"{y}-07-01") & (near_st.end >= f"{y}-07-01")).sum()) for y in yrs})
print(near_st.sort_values("end").tail(8)[["sta", "lat", "lon", "beg", "end"]].to_string(index=False))

# %% [129] 2026-12-11 06:33 UTC | Same station-count check with mixed date formats parsed
near_st["beg"] = pd.to_datetime(near_st.beg, format="mixed"); near_st["end"] = pd.to_datetime(near_st.end, format="mixed")
print("stations within 200 km of a Sumatra source:", len(near_st))
print({y: int(((near_st.beg <= pd.Timestamp(f"{y}-07-01")) & (near_st.end >= pd.Timestamp(f"{y}-07-01"))).sum()) for y in yrs})
print(near_st.sort_values("end").tail(6)[["sta", "lat", "lon", "beg", "end"]].to_string(index=False))
used = set(su.sta)
nu = near_st[near_st.sta.isin(used)]
print("of them used by the detector:", len(nu), {y: int(((nu.beg <= pd.Timestamp(f"{y}-07-01")) & (nu.end >= pd.Timestamp(f"{y}-07-01"))).sum()) for y in yrs})

# %% [130] 2026-12-11 06:33 UTC | Same station-count check, defining the year range
yrs = range(2008, 2027)
cnt = lambda df: {y: int(((df.beg <= pd.Timestamp(f"{y}-07-01")) & (df.end >= pd.Timestamp(f"{y}-07-01"))).sum()) for y in yrs}
print("stations within 200 km of a Sumatra source, active mid-year:", cnt(near_st))
used = set(su.sta); nu = near_st[near_st.sta.isin(used)]
print("of them used by the detector:", len(nu), cnt(nu))
print(near_st.sort_values("end").tail(6)[["sta", "lat", "lon", "beg", "end"]].to_string(index=False))

# %% [131] 2026-12-11 06:34 UTC | Count separate alarm episodes with quakes in Sumatra for both periods and the combined date-shift share
D_ = det[det.region == "sum"]; d_, s_ = D_.day.to_numpy(), D_.src.to_numpy()
o = region_stats(d_, s_)
nl = [region_stats((d_ + off) % ND, s_) for off in offs]
tot_r = np.array([(x["Ntr"] + x["Nte"]) / (x["Etr"] + x["Ete"]) for x in nl])
print(f"Sumatra alarm-months with a quake: fit {o['hit_tr']}, test {o['hit_te']}; shift medians {np.median([x['hit_tr'] for x in nl]):.0f}, {np.median([x['hit_te'] for x in nl]):.0f}")
print(f"combined N/E {(o['Ntr']+o['Nte']):.0f}/{(o['Etr']+o['Ete']):.2f}; share of shifts >= {np.mean(tot_r >= (o['Ntr']+o['Nte'])/(o['Etr']+o['Ete'])):.3f}")
print("share of alarm-months with a quake, both periods:", np.mean([x['hit_tr'] + x['hit_te'] >= o['hit_tr'] + o['hit_te'] for x in nl]))
print("information gain per quake (pre-registered secondary), M5.5:", np.exp(obs['all']['dLL'] / 1017), " M6:", np.exp(res['all_M6.0']['dLL'] / 299))

# %% [132] 2026-12-11 06:36 UTC | List NGL stations near the Sumatra plate interface with 2005-2009 data and check which files are already on disk
import glob as _g
SLAB = f"{G}/slab2/x/Slab2Distribute_Mar2018/Slab2_TXT"
sdep = pd.read_csv(_g.glob(f"{SLAB}/sum_slab2_dep_*.xyz")[0], header=None, names=["lon", "lat", "z"]).dropna()
sdep["lon180"] = (sdep.lon + 180) % 360 - 180
pts = sdep.iloc[::20]
gi["beg"] = pd.to_datetime(gi.beg, format="mixed"); gi["end"] = pd.to_datetime(gi.end, format="mixed")
trs = _T(ft.xyz(pts.lat.to_numpy(), pts.lon180.to_numpy()))
dd, _ = trs.query(ft.xyz(gi.lat.to_numpy(), ((gi.lon.to_numpy() + 180) % 360) - 180), k=1)
cand = gi[(dd <= ft.chord(500)) & (gi.beg < pd.Timestamp("2009-01-01")) & (gi.end > pd.Timestamp("2006-01-01"))].copy()
TEN = f"{G}/tenv3"
cand["have"] = [os.path.exists(f"{TEN}/{s}.tenv3") for s in cand.sta]
cand["days_in_window"] = [(min(e, pd.Timestamp("2010-01-01")) - max(b, pd.Timestamp("2005-01-01"))).days for b, e in zip(cand.beg, cand.end)]
print(len(cand), "candidate stations;", int(cand.have.sum()), "on disk;", int((~cand.have).sum()), "missing")
print("with >= 3 years in the window:", int((cand.days_in_window >= 3 * 365).sum()), "of which on disk:", int(((cand.days_in_window >= 3 * 365) & cand.have).sum()))
print(cand[~cand.have & (cand.days_in_window >= 3 * 365)][["sta", "lat", "lon", "beg", "end", "nsol"]].to_string(index=False))

# %% [133] 2026-12-11 06:36 UTC | Run the frozen slow-slip detector on Sumatra GPS data from 2005-2009 (replication window), before any comparison with earthquakes
import hashlib, tempfile
sys.path.insert(0, ".")
import importlib, detector as dm
importlib.reload(dm)
print("detector sha256", hashlib.sha256(open("slowslip/detector.py", "rb").read()).hexdigest()[:16])
from fastprecursor.greens import okada_point
REP0, REP1 = "2005-01-01", "2010-01-01"
dm.MJD0 = dm.mjd(REP0); mjd1 = dm.mjd(REP1); NDr = mjd1 - dm.MJD0
def step_mask_from(sites, steps_file, ND, start):
    """dm.step_mask with the window start as a parameter (frozen copy counts from 2010-01-01)."""
    idx = {s: k for k, s in enumerate(sites)}; SM = np.zeros((len(sites), ND), bool)
    for line in open(steps_file):
        p = line.split()
        if len(p) >= 3 and p[0] in idx:
            try:
                yy, mm, dd_ = int(p[1][:2]), dm.MON[p[1][2:5]], int(p[1][5:7])
                y = 2000 + yy if yy < 80 else 1900 + yy
                d0 = (pd.Timestamp(y, mm, dd_) - pd.Timestamp(start)).days
            except Exception:
                continue
            if 0 <= d0 < ND:
                SM[idx[p[0]], d0] = True
    return SM
t0 = time.time()
sites, E_, N_ = dm.load_series(cand.sta.tolist(), TEN, mjd1)
stt = cand.set_index("sta").loc[sites]
st_lat, st_lon = stt.lat.to_numpy(), ((stt.lon.to_numpy() + 180) % 360) - 180
SM = step_mask_from(sites, f"{os.environ['QUAKE_WORKDIR']}/.cache/cascadia/steps.txt", NDr, REP0)
print(f"{len(sites)} stations kept, {NDr} days, {int(SM.sum())} step days, {time.time()-t0:.0f} s")
tmp = tempfile.mkdtemp()
for f in _g.glob(f"{SLAB}/sum_slab2_*_02.24.18.xyz"):
    os.symlink(f, f"{tmp}/{os.path.basename(f)}")
src_r = dm.slab_sources(tmp, st_lat, st_lon)
print("replication sources:", len(src_r), src_r.region.unique())
NB = dm.neighbours(st_lat, st_lon)
Zs = []
for T in dm.TS:
    ae, an = dm.ramp_fit_causal(E_, N_, SM, T)
    Wt, R = dm.weights_residuals(ae, an, NB)
    Zs.append(dm.stack_z(Wt, R, st_lat, st_lon, src_r, okada_point))
Zall_r = np.stack(Zs)
det_r = dm.detect(Zall_r, src_r)
det_r = det_r.join(src_r, on="src")
det_r["date"] = (pd.Timestamp(REP0) + pd.to_timedelta(det_r.day, unit="D")).dt.date.astype(str)
RO = f"{OUT}/replication_2005_2009"; os.makedirs(RO, exist_ok=True)
src_r.to_csv(f"{RO}/sources.csv", index_label="src"); det_r.to_csv(f"{RO}/detections.csv", index=False)
pd.DataFrame({"sta": sites, "lat": st_lat, "lon": st_lon}).to_csv(f"{RO}/stations_used.csv", index=False)
print(f"{len(det_r)} detections in {time.time()-t0:.0f} s; per year:", det_r.date.str[:4].value_counts().sort_index().to_dict())
print("sha256 detections", hashlib.sha256(open(f"{RO}/detections.csv", "rb").read()).hexdigest()[:16])

# %% [134] 2026-12-11 06:36 UTC | Run the frozen slow-slip detector on Sumatra GPS data from 2005-2009 (replication window), with the Okada module path fixed
sys.path.insert(0, "fastprecursor")
from fastprecursor.greens import okada_point
t0 = time.time()
sites, E_, N_ = dm.load_series(cand.sta.tolist(), TEN, mjd1)
stt = cand.set_index("sta").loc[sites]
st_lat, st_lon = stt.lat.to_numpy(), ((stt.lon.to_numpy() + 180) % 360) - 180
SM = step_mask_from(sites, f"{os.environ['QUAKE_WORKDIR']}/.cache/cascadia/steps.txt", NDr, REP0)
print(f"{len(sites)} stations kept, {NDr} days, {int(SM.sum())} step days, {time.time()-t0:.0f} s")
tmp = tempfile.mkdtemp()
for f in _g.glob(f"{SLAB}/sum_slab2_*_02.24.18.xyz"):
    os.symlink(f, f"{tmp}/{os.path.basename(f)}")
src_r = dm.slab_sources(tmp, st_lat, st_lon)
print("replication sources:", len(src_r), src_r.region.unique())
NB = dm.neighbours(st_lat, st_lon)
Zs = []
for T in dm.TS:
    ae, an = dm.ramp_fit_causal(E_, N_, SM, T)
    Wt, R = dm.weights_residuals(ae, an, NB)
    Zs.append(dm.stack_z(Wt, R, st_lat, st_lon, src_r, okada_point))
Zall_r = np.stack(Zs)
det_r = dm.detect(Zall_r, src_r)
det_r = det_r.join(src_r, on="src")
det_r["date"] = (pd.Timestamp(REP0) + pd.to_timedelta(det_r.day, unit="D")).dt.date.astype(str)
RO = f"{OUT}/replication_2005_2009"; os.makedirs(RO, exist_ok=True)
src_r.to_csv(f"{RO}/sources.csv", index_label="src"); det_r.to_csv(f"{RO}/detections.csv", index=False)
pd.DataFrame({"sta": sites, "lat": st_lat, "lon": st_lon}).to_csv(f"{RO}/stations_used.csv", index=False)
print(f"{len(det_r)} detections in {time.time()-t0:.0f} s; per year:", det_r.date.str[:4].value_counts().sort_index().to_dict())
print("sha256 detections", hashlib.sha256(open(f"{RO}/detections.csv", "rb").read()).hexdigest()[:16])

# %% [135] 2026-12-11 06:37 UTC | Clear the stale package import and run the frozen detector on Sumatra 2005-2009
for k in [k for k in sys.modules if k.startswith("fastprecursor")]:
    del sys.modules[k]
while "." in sys.path:
    sys.path.remove(".")
from fastprecursor.greens import okada_point
print(okada_point.__module__)
t0 = time.time()
sites, E_, N_ = dm.load_series(cand.sta.tolist(), TEN, mjd1)
stt = cand.set_index("sta").loc[sites]
st_lat, st_lon = stt.lat.to_numpy(), ((stt.lon.to_numpy() + 180) % 360) - 180
SM = step_mask_from(sites, f"{os.environ['QUAKE_WORKDIR']}/.cache/cascadia/steps.txt", NDr, REP0)
print(f"{len(sites)} stations kept, {NDr} days, {int(SM.sum())} step days, {time.time()-t0:.0f} s")
tmp = tempfile.mkdtemp()
for f in _g.glob(f"{SLAB}/sum_slab2_*_02.24.18.xyz"):
    os.symlink(f, f"{tmp}/{os.path.basename(f)}")
src_r = dm.slab_sources(tmp, st_lat, st_lon)
print("replication sources:", len(src_r), src_r.region.unique())
NB = dm.neighbours(st_lat, st_lon)
Zs = []
for T in dm.TS:
    ae, an = dm.ramp_fit_causal(E_, N_, SM, T)
    Wt, R = dm.weights_residuals(ae, an, NB)
    Zs.append(dm.stack_z(Wt, R, st_lat, st_lon, src_r, okada_point))
Zall_r = np.stack(Zs)
det_r = dm.detect(Zall_r, src_r)
det_r = det_r.join(src_r, on="src")
det_r["date"] = (pd.Timestamp(REP0) + pd.to_timedelta(det_r.day, unit="D")).dt.date.astype(str)
RO = f"{OUT}/replication_2005_2009"; os.makedirs(RO, exist_ok=True)
src_r.to_csv(f"{RO}/sources.csv", index_label="src"); det_r.to_csv(f"{RO}/detections.csv", index=False)
pd.DataFrame({"sta": sites, "lat": st_lat, "lon": st_lon}).to_csv(f"{RO}/stations_used.csv", index=False)
print(f"{len(det_r)} detections in {time.time()-t0:.0f} s; per year:", det_r.date.str[:4].value_counts().sort_index().to_dict())
print("sha256 detections", hashlib.sha256(open(f"{RO}/detections.csv", "rb").read()).hexdigest()[:16])

# %% [136] 2026-12-11 06:37 UTC | Run the frozen detector on Sumatra 2005-2009 with all settings defined in one cell
REP0, REP1 = "2005-01-01", "2010-01-01"
dm.MJD0 = dm.mjd(REP0); mjd1 = dm.mjd(REP1); NDr = mjd1 - dm.MJD0
def step_mask_from(sites, steps_file, ND, start):
    """dm.step_mask with the window start as a parameter (frozen copy counts from 2010-01-01)."""
    idx = {s: k for k, s in enumerate(sites)}; SM = np.zeros((len(sites), ND), bool)
    for line in open(steps_file):
        p = line.split()
        if len(p) >= 3 and p[0] in idx:
            try:
                yy, mm, dd_ = int(p[1][:2]), dm.MON[p[1][2:5]], int(p[1][5:7])
                y = 2000 + yy if yy < 80 else 1900 + yy
                d0 = (pd.Timestamp(y, mm, dd_) - pd.Timestamp(start)).days
            except Exception:
                continue
            if 0 <= d0 < ND:
                SM[idx[p[0]], d0] = True
    return SM
t0 = time.time()
sites, E_, N_ = dm.load_series(cand.sta.tolist(), TEN, mjd1)
stt = cand.set_index("sta").loc[sites]
st_lat, st_lon = stt.lat.to_numpy(), ((stt.lon.to_numpy() + 180) % 360) - 180
SM = step_mask_from(sites, f"{os.environ['QUAKE_WORKDIR']}/.cache/cascadia/steps.txt", NDr, REP0)
print(f"{len(sites)} stations kept, {NDr} days, {int(SM.sum())} step days, {time.time()-t0:.0f} s")
tmp = tempfile.mkdtemp()
for f in _g.glob(f"{SLAB}/sum_slab2_*_02.24.18.xyz"):
    os.symlink(f, f"{tmp}/{os.path.basename(f)}")
src_r = dm.slab_sources(tmp, st_lat, st_lon)
print("replication sources:", len(src_r), src_r.region.unique())
NB = dm.neighbours(st_lat, st_lon)
Zs = []
for T in dm.TS:
    ae, an = dm.ramp_fit_causal(E_, N_, SM, T)
    Wt, R = dm.weights_residuals(ae, an, NB)
    Zs.append(dm.stack_z(Wt, R, st_lat, st_lon, src_r, okada_point))
Zall_r = np.stack(Zs)
det_r = dm.detect(Zall_r, src_r)
det_r = det_r.join(src_r, on="src")
det_r["date"] = (pd.Timestamp(REP0) + pd.to_timedelta(det_r.day, unit="D")).dt.date.astype(str)
RO = f"{OUT}/replication_2005_2009"; os.makedirs(RO, exist_ok=True)
src_r.to_csv(f"{RO}/sources.csv", index_label="src"); det_r.to_csv(f"{RO}/detections.csv", index=False)
pd.DataFrame({"sta": sites, "lat": st_lat, "lon": st_lon}).to_csv(f"{RO}/stations_used.csv", index=False)
print(f"{len(det_r)} detections in {time.time()-t0:.0f} s; per year:", det_r.date.str[:4].value_counts().sort_index().to_dict())
print("sha256 detections", hashlib.sha256(open(f"{RO}/detections.csv", "rb").read()).hexdigest()[:16])

# %% [137] 2026-12-11 06:37 UTC | Debug the empty source list: check the Slab2 files linked and station counts near Sumatra slab points
print(os.listdir(tmp))
print([os.path.basename(f) for f in _g.glob(f"{SLAB}/sum_*")])
print(stt[["lat", "lon", "beg", "end"]].head(25).to_string())

# %% [138] 2026-12-11 06:37 UTC | Link the right Slab2 Sumatra files and finish the 2005-2009 detector run
for f in _g.glob(f"{SLAB}/sum_slab2_*.xyz"):
    os.symlink(f, f"{tmp}/{os.path.basename(f)}")
t0 = time.time()
src_r = dm.slab_sources(tmp, st_lat, st_lon)
print("replication sources:", len(src_r), src_r.region.unique(), src_r.depth.value_counts().to_dict())
Zs = []
for T in dm.TS:
    ae, an = dm.ramp_fit_causal(E_, N_, SM, T)
    Wt, R = dm.weights_residuals(ae, an, NB)
    Zs.append(dm.stack_z(Wt, R, st_lat, st_lon, src_r, okada_point))
Zall_r = np.stack(Zs)
det_r = dm.detect(Zall_r, src_r)
det_r = det_r.join(src_r, on="src")
det_r["date"] = (pd.Timestamp(REP0) + pd.to_timedelta(det_r.day, unit="D")).dt.date.astype(str)
src_r.to_csv(f"{RO}/sources.csv", index_label="src"); det_r.to_csv(f"{RO}/detections.csv", index=False)
pd.DataFrame({"sta": sites, "lat": st_lat, "lon": st_lon}).to_csv(f"{RO}/stations_used.csv", index=False)
print(f"{len(det_r)} detections in {time.time()-t0:.0f} s; per year:", det_r.date.str[:4].value_counts().sort_index().to_dict())
print("sources with finite z:", int(np.isfinite(Zall_r).any(axis=(0, 2)).sum()), "| z>=5 days:", int((np.nanmax(Zall_r, 0) >= 5).sum()))
print("sha256 detections", hashlib.sha256(open(f"{RO}/detections.csv", "rb").read()).hexdigest()[:16])

# %% [139] 2026-12-11 06:37 UTC | Pre-registered Sumatra replication test: strong-ETAS expected vs observed M5.5+ in 2005-2009 alarm cells, with the date-shift null
t0 = time.time()
day05 = (pd.Timestamp(REP0) - D0).days
sw_rep = day05 + 7.0 * np.arange(261)
g_rep = dict(globals()); g_rep["sw"] = sw_rep
tables_r = {}
for z in zs_sum:
    pj = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json"))
    tb = ft.zone_tables(z, pj, g_rep, src_r, (5.5, 6.0), _Strong, efc, time_integral)
    if len(tb["active"]):
        tables_r[z] = tb
        r_ = tb["zone_direct"] / tb["Ds_sum"]
        print(z, "active sources", len(tb["active"]), "zone check median", round(float(np.median(r_)), 3))
print(f"tables {time.time()-t0:.0f} s")
slat_r, slon_r = src_r.lat.to_numpy(), src_r.lon.to_numpy()
lk_r = {z: np.full(len(src_r), -1, int) for z in tables_r}
for z, tb in tables_r.items():
    lk_r[z][tb["active"]] = np.arange(len(tb["active"]))
def rep_stats(days, srcs, Mt=5.5):
    al = ft.make_alarms(days, srcs, slat_r, slon_r); js, ks = ft.alarm_cells(al, len(sw_rep))
    o = dict(N=0., E=0., hits=set())
    for z, tb in tables_r.items():
        rows_ = lk_r[z][js]; m = rows_ >= 0; r, k = rows_[m], ks[m]
        E, Nn = tb["E"][Mt][r, k], tb["N"][Mt][r, k]
        o["N"] += Nn.sum(); o["E"] += E.sum()
        o["hits"] |= {(j, kk // 4) for j, kk, nn in zip(js[m], k, Nn) if nn > 0}
    o["hits"] = len(o["hits"]); o["n_alarms"] = len(al)
    return o
# after-slip filter: no M6+ within 300 km in the 60 days before the detection
ev6 = allev[allev.M >= 6.0].assign(tr=lambda d: d.t + S0w - day05)
aft_r = np.array([((ev6.tr <= r.day) & (ev6.tr >= r.day - 60) & (ft.dist_km(r.lat, r.lon, ev6.lat.to_numpy(), ev6.lon.to_numpy()) <= 300)).any() for r in det_r.itertuples()])
print("detections:", len(det_r), "after-slip flagged:", int(aft_r.sum()))
rng_r = np.random.default_rng(20261211); offs_r = rng_r.integers(60, NDr - 60, 1000)
rep = {}
for lab, D_ in (("primary: after-slip removed", det_r[~aft_r]), ("all detections", det_r)):
    for Mt in (5.5, 6.0):
        d_, s_ = D_.day.to_numpy(), D_.src.to_numpy()
        o = rep_stats(d_, s_, Mt)
        nl = [rep_stats((d_ + off) % NDr, s_, Mt) for off in offs_r]
        rr = np.array([x["N"] / x["E"] if x["E"] > 0 else 0 for x in nl]); hh = np.array([x["hits"] for x in nl])
        Robs = o["N"] / o["E"] if o["E"] > 0 else np.nan
        p = (1 + (rr >= Robs).sum()) / 1001
        rep[f"{lab} M{Mt}"] = dict(n_det=len(D_), n_alarms=o["n_alarms"], N=o["N"], E=o["E"], R=Robs, p=p, hits=o["hits"], hits_null_median=float(np.median(hh)),
                                   p_hits=float((1 + (hh >= o["hits"]).sum()) / 1001))
        print(f"{lab:28s} M{Mt}: {len(D_)} detections, {o['n_alarms']} alarms | N/E {o['N']:.0f}/{o['E']:.2f} = {Robs:.2f}, p {p:.3f} | "
              f"alarm-months with a quake {o['hits']} (null median {np.median(hh):.0f}, p {(1 + (hh >= o['hits']).sum()) / 1001:.3f})")
json.dump(rep, open(f"{RO}/replication_results.json", "w"), indent=1)
print(det_r[["date", "z", "T", "lat", "lon"]].assign(after_slip=aft_r).to_string(index=False))

# %% [140] 2026-12-11 06:38 UTC | Restore the ETAS sub-bin constant that a station matrix overwrote, then run the replication test
NBst = NB; NB = 28
print("check st_lib NB/W/len(sw):", NB, W, len(sw))
t0 = time.time()
day05 = (pd.Timestamp(REP0) - D0).days
sw_rep = day05 + 7.0 * np.arange(261)
g_rep = dict(globals()); g_rep["sw"] = sw_rep
tables_r = {}
for z in zs_sum:
    pj = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json"))
    tb = ft.zone_tables(z, pj, g_rep, src_r, (5.5, 6.0), _Strong, efc, time_integral)
    if len(tb["active"]):
        tables_r[z] = tb
        r_ = tb["zone_direct"] / tb["Ds_sum"]
        print(z, "active sources", len(tb["active"]), "zone check median", round(float(np.median(r_)), 3))
print(f"tables {time.time()-t0:.0f} s")
slat_r, slon_r = src_r.lat.to_numpy(), src_r.lon.to_numpy()
lk_r = {z: np.full(len(src_r), -1, int) for z in tables_r}
for z, tb in tables_r.items():
    lk_r[z][tb["active"]] = np.arange(len(tb["active"]))
def rep_stats(days, srcs, Mt=5.5):
    al = ft.make_alarms(days, srcs, slat_r, slon_r); js, ks = ft.alarm_cells(al, len(sw_rep))
    o = dict(N=0., E=0., hits=set())
    for z, tb in tables_r.items():
        rows_ = lk_r[z][js]; m = rows_ >= 0; r, k = rows_[m], ks[m]
        E, Nn = tb["E"][Mt][r, k], tb["N"][Mt][r, k]
        o["N"] += Nn.sum(); o["E"] += E.sum()
        o["hits"] |= {(j, kk // 4) for j, kk, nn in zip(js[m], k, Nn) if nn > 0}
    o["hits"] = len(o["hits"]); o["n_alarms"] = len(al)
    return o
ev6 = allev[allev.M >= 6.0].assign(tr=lambda d: d.t + S0w - day05)
aft_r = np.array([((ev6.tr <= r.day) & (ev6.tr >= r.day - 60) & (ft.dist_km(r.lat, r.lon, ev6.lat.to_numpy(), ev6.lon.to_numpy()) <= 300)).any() for r in det_r.itertuples()])
print("detections:", len(det_r), "after-slip flagged:", int(aft_r.sum()))
rng_r = np.random.default_rng(20261211); offs_r = rng_r.integers(60, NDr - 60, 1000)
rep = {}
for lab, D_ in (("primary: after-slip removed", det_r[~aft_r]), ("all detections", det_r)):
    for Mt in (5.5, 6.0):
        d_, s_ = D_.day.to_numpy(), D_.src.to_numpy()
        o = rep_stats(d_, s_, Mt)
        nl = [rep_stats((d_ + off) % NDr, s_, Mt) for off in offs_r]
        rr = np.array([x["N"] / x["E"] if x["E"] > 0 else 0 for x in nl]); hh = np.array([x["hits"] for x in nl])
        Robs = o["N"] / o["E"] if o["E"] > 0 else np.nan
        p = (1 + (rr >= Robs).sum()) / 1001
        rep[f"{lab} M{Mt}"] = dict(n_det=len(D_), n_alarms=o["n_alarms"], N=o["N"], E=o["E"], R=Robs, p=p, hits=o["hits"], hits_null_median=float(np.median(hh)),
                                   p_hits=float((1 + (hh >= o["hits"]).sum()) / 1001))
        print(f"{lab:28s} M{Mt}: {len(D_)} detections, {o['n_alarms']} alarms | N/E {o['N']:.0f}/{o['E']:.2f} = {Robs:.2f}, p {p:.3f} | "
              f"alarm-months with a quake {o['hits']} (null median {np.median(hh):.0f}, p {(1 + (hh >= o['hits']).sum()) / 1001:.3f})")
json.dump(rep, open(f"{RO}/replication_results.json", "w"), indent=1)
print(det_r[["date", "z", "T", "lat", "lon"]].assign(after_slip=aft_r).to_string(index=False))

# %% [141] 2026-12-11 06:40 UTC | Check which machine-learning libraries are available and the size of the zone catalogs
for mod in ("sklearn", "lightgbm", "xgboost", "torch"):
    try:
        m_ = __import__(mod); print(mod, getattr(m_, "__version__", "?"))
    except Exception as e:
        print(mod, "missing")
sizes = []
for z in ZN:
    ev = zone_events(z)
    sizes.append((z, len(ev), int((ev.magnitude >= 4.95).sum()), round(ZMC[z], 2)))
sz_ = pd.DataFrame(sizes, columns=["zone", "events", "M5", "mc"])
print("zones", len(sz_), "| events total", sz_.events.sum(), "| largest", sz_.sort_values("events").tail(3).to_string(index=False))
print("mc range", sz_.mc.min(), sz_.mc.max())

# %% [142] 2026-12-11 06:43 UTC | Build gridded strong-ETAS expectations and catalog features for all 57 zones; save training sample, validation and test rows
import os, sys, json, time
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
sys.path.insert(0, "etasfast"); sys.path.insert(0, "etasfast/bench"); sys.path.insert(0, "aicat")
from etasfast import forecast as efc
from etasfast.core import time_integral
from score_fast import _Strong
import grid as gd
g = globals()
AO = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "aicat"); os.makedirs(AO, exist_ok=True)
T2w = int(np.searchsorted(sw, T2d_)); V0w = int(np.searchsorted(sw, (pd.Timestamp("2017-01-01") - D0).days))
print("weeks: train 0 -", V0w - 1, "| validation", V0w, "-", T2w - 1, "| test", T2w, "-", len(sw) - 1)
rng = np.random.default_rng(0)
t0 = time.time(); info = []
for zi, z in enumerate(ZN):
    pj = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json"))
    zg = gd.zone_grid(z, pj, g, _Strong, efc, time_integral)
    Xa, N, E = gd.features(zg, S0w)
    C = zg["cells"].size
    cc, kk = np.meshgrid(np.arange(C), np.arange(len(sw)), indexing="ij")
    cols = np.stack([N[5.0], E[5.0], N[5.5], E[5.5], N[6.0], E[6.0], N[7.0], E[7.0], kk.astype(np.float32), cc.astype(np.float32),
                     np.full(cc.shape, zi, np.float32)], -1)
    tr = (kk < T2w) & (E[5.0] > 0)
    keep = tr & ((N[5.0] > 0) | (rng.random(tr.shape) < 0.1))
    wts = np.where(N[5.0] > 0, 1.0, 10.0).astype(np.float32)
    np.savez(f"{AO}/zone_{zi:02d}.npz", Xs=Xa[keep], Ys=cols[keep], ws=wts[keep],
             Xv=Xa[:, V0w:T2w].reshape(-1, Xa.shape[-1]), Yv=cols[:, V0w:T2w].reshape(-1, cols.shape[-1]),
             Xt=Xa[:, T2w:].reshape(-1, Xa.shape[-1]), Yt=cols[:, T2w:].reshape(-1, cols.shape[-1]))
    ck = zg["check"][N_ext:] if (N_ext := gd.N_EXT) else zg["check"]
    info.append(dict(zone=z, cells=C, check_med=float(np.nanmedian(ck)), check_min=float(np.nanmin(ck)), check_max=float(np.nanmax(ck)),
                     N5_train=float(N[5.0][:, :T2w].sum()), E5_train=float(E[5.0][:, :T2w].sum()), N6_test=float(N[6.0][:, T2w:].sum()),
                     E6_test=float(E[6.0][:, T2w:].sum())))
    if zi % 10 == 0:
        print(f"{zi} {z}: {C} cells, check {info[-1]['check_med']:.3f}, {time.time()-t0:.0f} s", flush=True)
info = pd.DataFrame(info); info.to_csv(f"{AO}/zones_info.csv", index=False)
print(f"done {time.time()-t0:.0f} s; cells {info.cells.sum()}; check median range {info.check_med.min():.3f}-{info.check_med.max():.3f}, "
      f"min {info.check_min.min():.3f} max {info.check_max.max():.3f}")
print("train M5.0 N/E", info.N5_train.sum(), round(info.E5_train.sum(), 1), "| test M6 N/E", info.N6_test.sum(), round(info.E6_test.sum(), 1))

# %% [143] 2026-12-11 06:44 UTC | Model selection on 2010-2019 only: fit boosted-tree gain models on 2010-2016, score each on 2017-2019 M5.5+ quakes, pick settings, tree count and shrinkage
import os, sys, glob, json, time, pickle
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
sys.path.insert(0, "aicat"); import grid as gd
AO = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "aicat")
V0w, T2w = 366, 522
d = [np.load(f) for f in sorted(glob.glob(f"{AO}/zone_*.npz"))]
Xs = np.concatenate([x["Xs"] for x in d]); Ys = np.concatenate([x["Ys"] for x in d]); ws = np.concatenate([x["ws"] for x in d])
Xv = np.concatenate([x["Xv"] for x in d]); Yv = np.concatenate([x["Yv"] for x in d])
print("sample rows", len(Xs), "| validation rows", len(Xv), "| features", Xs.shape[1])
fit = Ys[:, 8] < V0w
Xf, yf, wf = Xs[fit], Ys[fit, 0] / Ys[fit, 1], Ys[fit, 1] * ws[fit]
Nv, Ev = Yv[:, 2].astype(np.float64), Yv[:, 3].astype(np.float64)
print(f"fit rows {fit.sum()} (quakes M5.0+: {Ys[fit,0].sum():.0f}) | validation M5.5+ quakes {Nv.sum():.0f}, expected {Ev.sum():.1f}")
def vscore(G):
    return float(np.sum(Nv * np.log(G)) - np.sum((G - 1) * Ev))
rows = []; t0 = time.time()
for L in (7, 15, 31):
    for msl in (200, 1000):
        for l2 in (0.0, 1.0):
            est = HistGradientBoostingRegressor(loss="poisson", learning_rate=0.05, max_iter=600, max_leaf_nodes=L, min_samples_leaf=msl,
                                                l2_regularization=l2, early_stopping=False, random_state=0)
            est.fit(Xf, yf, sample_weight=wf)
            best = (-np.inf, 0)
            for i, G in enumerate(est.staged_predict(Xv)):
                if (i + 1) % 25 == 0:
                    s = vscore(G)
                    rows.append(dict(leaves=L, min_leaf=msl, l2=l2, trees=i + 1, score=s))
            print(f"L{L} m{msl} l2={l2}: best {max(r['score'] for r in rows if r['leaves']==L and r['min_leaf']==msl and r['l2']==l2):+.2f} "
                  f"at {max((r for r in rows if r['leaves']==L and r['min_leaf']==msl and r['l2']==l2), key=lambda r: r['score'])['trees']} trees, {time.time()-t0:.0f} s", flush=True)
sel = pd.DataFrame(rows); sel.to_csv(f"{AO}/selection_grid.csv", index=False)
b = sel.loc[sel.score.idxmax()]
print("chosen:", b.to_dict())
est = HistGradientBoostingRegressor(loss="poisson", learning_rate=0.05, max_iter=int(b.trees), max_leaf_nodes=int(b.leaves), min_samples_leaf=int(b.min_leaf),
                                    l2_regularization=float(b.l2), early_stopping=False, random_state=0).fit(Xf, yf, sample_weight=wf)
f_v = np.log(est.predict(Xv))
al = {a: vscore(np.exp(a * f_v)) for a in (0.25, 0.5, 0.75, 1.0)}
print("alpha scores (validation M5.5+, nats):", {k: round(v, 2) for k, v in al.items()})
a_best = max(al, key=al.get)
nq = Nv.sum()
print(f"chosen alpha {a_best}; validation gain per M5.5+ quake {np.exp(al[a_best] / nq):.4f}")
# M6+ validation, for information only
N6v, E6v = Yv[:, 4].astype(float), Yv[:, 5].astype(float)
s6 = float(np.sum(N6v * a_best * f_v) - np.sum((np.exp(a_best * f_v) - 1) * E6v))
print(f"validation M6+: {N6v.sum():.0f} quakes, score {s6:+.2f}, gain per quake {np.exp(s6 / N6v.sum()):.4f}")
json.dump(dict(leaves=int(b.leaves), min_leaf=int(b.min_leaf), l2=float(b.l2), trees=int(b.trees), alpha=a_best,
               val_score_M55=al[a_best], val_gain_M55=float(np.exp(al[a_best] / nq)), val_score_M6=s6), open(f"{AO}/chosen.json", "w"), indent=1)

# %% [144] 2026-12-11 06:48 UTC | Refit the chosen model on all 2010-2019 rows, freeze it, then run the single pre-registered test on 2020-2026 with block-bootstrap intervals
import os, sys, glob, json, pickle
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
sys.path.insert(0, "aicat"); import grid as gd
AO = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "aicat")
V0w, T2w = 366, 522
ch = json.load(open(f"{AO}/chosen.json"))
d = [np.load(f) for f in sorted(glob.glob(f"{AO}/zone_*.npz"))]
Xs = np.concatenate([x["Xs"] for x in d]); Ys = np.concatenate([x["Ys"] for x in d]); ws = np.concatenate([x["ws"] for x in d])
est = HistGradientBoostingRegressor(loss="poisson", learning_rate=0.05, max_iter=ch["trees"], max_leaf_nodes=ch["leaves"], min_samples_leaf=ch["min_leaf"],
                                    l2_regularization=ch["l2"], early_stopping=False, random_state=0).fit(Xs, Ys[:, 0] / Ys[:, 1], sample_weight=Ys[:, 1] * ws)
pickle.dump(dict(model=est, alpha=ch["alpha"], features=gd.FEATURES), open(f"{AO}/final_model.pkl", "wb"))
import hashlib; print("final model frozen, sha256", hashlib.sha256(open(f"{AO}/final_model.pkl", "rb").read()).hexdigest()[:16])
# calibration-only comparison (diagnostic): one constant gain fitted on 2010-2019
Gc = Ys[:, 0].sum() / (Ys[:, 1] * ws).sum()
print(f"2010-2019 M5.0+ observed/expected (constant gain) = {Gc:.4f}")
# ---------------- test, run once ----------------
Xt = np.concatenate([x["Xt"] for x in d]); Yt = np.concatenate([x["Yt"] for x in d])
f_t = ch["alpha"] * np.log(est.predict(Xt)); G = np.exp(f_t)
wk = Yt[:, 8].astype(int) - T2w; blk = wk // 13; nb = blk.max() + 1
zone = Yt[:, 10].astype(int)
rng = np.random.default_rng(1); B = 2000; bidx = rng.integers(0, nb, (B, nb))
out = {}
for lab, iN, iE, base in (("M6+", 4, 5, 2.07), ("M5.5+", 2, 3, None), ("M7+", 6, 7, 1.45)):
    N, E = Yt[:, iN].astype(np.float64), Yt[:, iE].astype(np.float64)
    contrib = N * f_t - (G - 1) * E
    s, n = contrib.sum(), N.sum()
    sb = np.bincount(blk, weights=contrib, minlength=nb)[bidx].sum(1); nbq = np.bincount(blk, weights=N, minlength=nb)[bidx].sum(1)
    igb = np.exp(sb / nbq); lo, hi = np.percentile(igb, [2.5, 97.5])
    pz = pd.Series(contrib).groupby(zone).sum(); nz = pd.Series(N).groupby(zone).sum()
    pz = pz[nz > 0]
    sc = float(np.sum(N * np.log(Gc)) - np.sum((Gc - 1) * E))
    out[lab] = dict(quakes=int(n), expected_strong=float(E.sum()), expected_model=float((G * E).sum()), score=float(s), gain=float(np.exp(s / n)), ci=[float(lo), float(hi)],
                    zones_won=int((pz > 0).sum()), zones_scored=int(len(pz)), gain_over_map=(float(base * np.exp(s / n)) if base else None),
                    calibration_only_gain=float(np.exp(sc / n)))
    print(f"{lab}: {n:.0f} quakes | expected strong {E.sum():.1f}, model {(G*E).sum():.1f} | score {s:+.2f} nats | gain per quake {np.exp(s/n):.4f} "
          f"(95% {lo:.4f}-{hi:.4f}) | zones won {int((pz > 0).sum())}/{len(pz)} | constant-gain-only {np.exp(sc/n):.4f}"
          + (f" | over the map {base*np.exp(s/n):.3f}x (strong alone {base}x)" if base else ""))
json.dump(dict(chosen=ch, test=out), open(f"{AO}/test_results.json", "w"), indent=1)
print("G on test rows: 1st/50th/99th percentile", np.percentile(G, [1, 50, 99]).round(3), "| max", round(float(G.max()), 2))

# %% [145] 2026-12-11 06:49 UTC | Descriptive checks of the test result with the frozen model: drop-one-zone robustness, score over time, changes by forecast rate, feature importance
import os, sys, glob, json, pickle
import numpy as np, pandas as pd
sys.path.insert(0, "aicat"); import grid as gd
AO = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "aicat")
T2w = 522
fm = pickle.load(open(f"{AO}/final_model.pkl", "rb")); est, alpha = fm["model"], fm["alpha"]
d = [np.load(f) for f in sorted(glob.glob(f"{AO}/zone_*.npz"))]
Xt = np.concatenate([x["Xt"] for x in d]); Yt = np.concatenate([x["Yt"] for x in d])
f_t = alpha * np.log(est.predict(Xt)); G = np.exp(f_t)
wk = Yt[:, 8].astype(int) - T2w; zone = Yt[:, 10].astype(int)
info = pd.read_csv(f"{AO}/zones_info.csv")
N6, E6 = Yt[:, 4].astype(float), Yt[:, 5].astype(float)
c6 = N6 * f_t - (G - 1) * E6
print(f"check: M6+ score {c6.sum():+.2f}, gain {np.exp(c6.sum()/N6.sum()):.4f}")
pz = pd.DataFrame({"zone": info.zone.to_numpy()[zone], "s": c6, "n": N6}).groupby("zone").sum()
pz = pz[pz.n > 0].sort_values("s")
print("M6+ score by zone, top 5:", pz.tail(5).round(2).to_dict("index"))
print("bottom 3:", pz.head(3).round(2).to_dict("index"))
tot_s, tot_n = c6.sum(), N6.sum()
drop = {z_: np.exp((tot_s - r.s) / (tot_n - r.n)) for z_, r in pz.iterrows()}
print(f"gain per M6+ quake with any one zone left out: min {min(drop.values()):.4f} ({min(drop, key=drop.get)}), max {max(drop.values()):.4f}")
cum6 = np.cumsum(np.bincount(wk, weights=c6)); n6w = np.cumsum(np.bincount(wk, weights=N6))
N55, E55 = Yt[:, 2].astype(float), Yt[:, 3].astype(float); c55 = N55 * f_t - (G - 1) * E55
cum55 = np.cumsum(np.bincount(wk, weights=c55))
print("M6+ cumulative score at the end of each year:", {2020 + i: round(float(cum6[min(52 * (i + 1), len(cum6)) - 1]), 1) for i in range(7)})
lE = np.log10(np.maximum(E55, 1e-12)); q = np.quantile(lE[E55 > 0], np.linspace(0, 1, 11)); dec = np.clip(np.searchsorted(q, lE, side="right") - 1, 0, 9)
tab = pd.DataFrame({"dec": dec, "N": N55, "E": E55, "GE": G * E55}).groupby("dec").sum()
tab["obs/strong"] = tab.N / tab.E; tab["model/strong"] = tab.GE / tab.E
print(tab.round(3).to_string())
rs = np.random.default_rng(2); base = c55.sum(); imp = {}
for j, fn in enumerate(gd.FEATURES):
    Xp = Xt.copy(); Xp[:, j] = Xp[rs.permutation(len(Xp)), j]
    fp = alpha * np.log(est.predict(Xp)); imp[fn] = base - float(np.sum(N55 * fp - (np.exp(fp) - 1) * E55))
imp = pd.Series(imp).sort_values(ascending=False); print("score lost when one feature is shuffled (nats, M5.5+):"); print(imp.head(8).round(1).to_string())
np.savez(f"{AO}/test_diag.npz", cum6=cum6, cum55=cum55, n6w=n6w, dec_obs=tab["obs/strong"].to_numpy(), dec_model=tab["model/strong"].to_numpy(),
         dec_N=tab.N.to_numpy(), dec_E=tab.E.to_numpy(), dec_edges=q)
imp.to_csv(f"{AO}/test_feature_importance.csv"); pz.to_csv(f"{AO}/test_score_by_zone_M6.csv")

# %% [146] 2026-12-11 06:52 UTC | Draw the step 3 figure: gain per quake over strong ETAS, score through time, and what the model corrects
import glob as _glob, os, pathlib, json
import numpy as np, pandas as pd
# (helper-library setup for figure styling and paper lookups omitted)
import matplotlib.pyplot as plt
from PIL import Image
from scipy import stats as sst
AO = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "aicat")
tr = json.load(open(f"{AO}/test_results.json"))["test"]; dg = np.load(f"{AO}/test_diag.npz")
apply_figure_style()
# Methods: ai_catalog_test.png
# 1. Strong ETAS weekly forecasts (fitted on 2000-2019) integrated over 1-degree cells in 57 subduction zones; 3,456 cells x 883 weeks.
# 2. A boosted-tree model (24 catalog features, all from quakes before each week) multiplies the forecast; trained on 2010-2019, settings chosen on 2017-2019, frozen.
# 3. Panel a: gain per quake over strong ETAS on 2020-2026, exp(score / quakes), with 95% intervals from 2,000 block-bootstrap resamples of 13-week blocks.
# 4. Panel b: running total of the M6+ score (log-likelihood gain, nats) through the test years.
# 5. Panel c: M5.5+ quakes divided by strong ETAS's expectation, in the busiest 10% of cell-weeks by strong-ETAS rate and in the rest (exact 95% Poisson intervals), with the model's average correction.
BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "0.55"
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1, 1.35, 1], wspace=0.45))
ax = axs[0]
for i, lab in enumerate(("M5.5+", "M6+", "M7+")):
    r = tr[lab]; ax.errorbar(i, r["gain"], yerr=[[r["gain"] - r["ci"][0]], [r["ci"][1] - r["gain"]]], fmt="o", color=BLUE, ms=5, lw=1.2, capsize=0)
    ax.text(i, r["ci"][1] + 0.006, f"n={r['quakes']}", ha="center", va="bottom", fontsize=7, color=GREY)
ax.axhline(1, color=GREY, lw=0.8, ls="--")
ax.set_xticks(range(3)); ax.set_xticklabels(["M5.5+", "M6+", "M7+"]); ax.set_xlim(-0.5, 2.5); ax.set_ylim(0.98, 1.17)
ax.set_ylabel("Gain per quake vs strong ETAS"); ax.set_title("AI beats strong ETAS", loc="left")
ax = axs[1]
t = pd.Timestamp("2020-01-03") + pd.to_timedelta(7 * np.arange(len(dg["cum6"])), unit="D")
ax.plot(t, dg["cum6"], color=BLUE, lw=1.6)
ax.axhline(0, color=GREY, lw=0.8, ls="--")
ax.set_ylabel("M6+ score gain (nats)"); ax.set_title("Gain builds up across years", loc="left")
import matplotlib.dates as mdates
ax.xaxis.set_major_locator(mdates.YearLocator(2)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.margins(x=0.02)
ax = axs[2]
N = dg["dec_N"]; E = dg["dec_E"]; GE = dg["dec_model"] * dg["dec_E"]
grp = [("busiest\n10%", N[9], E[9], GE[9]), ("other\n90%", N[:9].sum(), E[:9].sum(), GE[:9].sum())]
for i, (lab, n_, e_, ge_) in enumerate(grp):
    lo, hi = sst.chi2.ppf(0.025, 2 * n_) / 2 / e_, sst.chi2.ppf(0.975, 2 * n_ + 2) / 2 / e_
    ax.errorbar(i, n_ / e_, yerr=[[n_ / e_ - lo], [hi - n_ / e_]], fmt="o", color=GREY, ms=5, lw=1.2, capsize=0, label="quakes / strong ETAS" if i == 0 else None)
    ax.plot([i - 0.22, i + 0.22], [ge_ / e_] * 2, color=ORANGE, lw=2.2, label="AI correction" if i == 0 else None)
ax.axhline(1, color=GREY, lw=0.8, ls="--")
ax.set_xticks([0, 1]); ax.set_xticklabels([g_[0] for g_ in grp]); ax.set_xlim(-0.6, 1.6); ax.set_ylim(0.6, 1.5)
ax.set_ylabel("Ratio to strong ETAS"); ax.set_title("Trims hot spots", loc="left")
ax.legend(loc="upper left", frameon=False, handlelength=1.2, borderaxespad=0.1)
panel_letter(axs[0], "a", dx=-0.32); panel_letter(axs[1], "b", dx=-0.25); panel_letter(axs[2], "c", dx=-0.32)
fig.savefig("ai_catalog_test.png")
scratch = pathlib.Path(os.environ.get("QUAKE_WORKDIR", ".")).absolute() / ".cache"
final_w, min_pt = 7.2, 7
found = render_check(fig, final_width_in=final_w, min_pt=min_pt)
findings = {k: v for k, v in found.items() if v}
saved_dpi = round(Image.open("ai_catalog_test.png").info.get("dpi", (0,))[0], 1) or 400
saved_w = round(Image.open("ai_catalog_test.png").size[0] / saved_dpi, 2)
print(f"layout check: {saved_w} in wide (target {final_w} in);", f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")):
    stale.unlink(missing_ok=True)
im = Image.open("ai_catalog_test.png"); w = round(final_w * 100)
im.resize((w, round(im.height * w / im.width))).save(scratch / "whole.png")
for letter, box in panel_crops(fig, dpi=saved_dpi).items():
    Image.open("ai_catalog_test.png").crop(box).save(scratch / f"crop_{letter}.png")
plt.close(fig)

# %% [147] 2026-12-11 06:52 UTC | Tidy panel a's tick labels on the step 3 figure and re-run the layout check
apply_figure_style()
# Methods: ai_catalog_test.png
# 1. Strong ETAS weekly forecasts (fitted on 2000-2019) integrated over 1-degree cells in 57 subduction zones; 3,456 cells x 883 weeks.
# 2. A boosted-tree model (24 catalog features, all from quakes before each week) multiplies the forecast; trained on 2010-2019, settings chosen on 2017-2019, frozen.
# 3. Panel a: gain per quake over strong ETAS on 2020-2026, exp(score / quakes), with 95% intervals from 2,000 block-bootstrap resamples of 13-week blocks.
# 4. Panel b: running total of the M6+ score (log-likelihood gain, nats) through the test years.
# 5. Panel c: M5.5+ quakes divided by strong ETAS's expectation, in the busiest 10% of cell-weeks by strong-ETAS rate and in the rest (exact 95% Poisson intervals), with the model's average correction.
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1, 1.35, 1], wspace=0.45))
ax = axs[0]
for i, lab in enumerate(("M5.5+", "M6+", "M7+")):
    r = tr[lab]; ax.errorbar(i, r["gain"], yerr=[[r["gain"] - r["ci"][0]], [r["ci"][1] - r["gain"]]], fmt="o", color=BLUE, ms=5, lw=1.2, capsize=0)
    ax.text(i, r["ci"][1] + 0.006, f"n={r['quakes']}", ha="center", va="bottom", fontsize=7, color=GREY)
ax.axhline(1, color=GREY, lw=0.8, ls="--")
ax.set_xticks(range(3)); ax.set_xticklabels(["M5.5+", "M6+", "M7+"]); ax.set_xlim(-0.5, 2.5); ax.set_ylim(0.98, 1.17)
ax.set_yticks([1.0, 1.05, 1.10, 1.15]); ax.set_yticklabels(["1.00", "1.05", "1.10", "1.15"])
ax.set_ylabel("Gain per quake vs strong ETAS"); ax.set_title("AI beats strong ETAS", loc="left")
ax = axs[1]
ax.plot(t, dg["cum6"], color=BLUE, lw=1.6)
ax.axhline(0, color=GREY, lw=0.8, ls="--")
ax.set_ylabel("M6+ score gain (nats)"); ax.set_title("Gain builds up across years", loc="left")
ax.xaxis.set_major_locator(mdates.YearLocator(2)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.margins(x=0.02)
ax = axs[2]
for i, (lab, n_, e_, ge_) in enumerate(grp):
    lo, hi = sst.chi2.ppf(0.025, 2 * n_) / 2 / e_, sst.chi2.ppf(0.975, 2 * n_ + 2) / 2 / e_
    ax.errorbar(i, n_ / e_, yerr=[[n_ / e_ - lo], [hi - n_ / e_]], fmt="o", color=GREY, ms=5, lw=1.2, capsize=0, label="quakes / strong ETAS" if i == 0 else None)
    ax.plot([i - 0.22, i + 0.22], [ge_ / e_] * 2, color=ORANGE, lw=2.2, label="AI correction" if i == 0 else None)
ax.axhline(1, color=GREY, lw=0.8, ls="--")
ax.set_xticks([0, 1]); ax.set_xticklabels([g_[0] for g_ in grp]); ax.set_xlim(-0.6, 1.6); ax.set_ylim(0.6, 1.5)
ax.set_ylabel("Ratio to strong ETAS"); ax.set_title("Trims hot spots", loc="left")
ax.legend(loc="upper left", frameon=False, handlelength=1.2, borderaxespad=0.1)
panel_letter(axs[0], "a", dx=-0.32); panel_letter(axs[1], "b", dx=-0.25); panel_letter(axs[2], "c", dx=-0.32)
fig.savefig("ai_catalog_test.png")
found = render_check(fig, final_width_in=final_w, min_pt=min_pt)
findings = {k: v for k, v in found.items() if v}
print("layout check:", f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")):
    stale.unlink(missing_ok=True)
for letter, box in panel_crops(fig, dpi=saved_dpi).items():
    Image.open("ai_catalog_test.png").crop(box).save(scratch / f"crop_{letter}.png")
plt.close(fig)

# %% [148] 2026-12-11 06:52 UTC | Post-hoc check: fit a two-parameter flattening of strong ETAS (rate to a power) on 2010-2019 and score it on 2020-2026
import os, glob, json
import numpy as np
AO = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "aicat")
d = [np.load(f) for f in sorted(glob.glob(f"{AO}/zone_*.npz"))]
Ys = np.concatenate([x["Ys"] for x in d]); ws = np.concatenate([x["ws"] for x in d]).astype(float)
Yt = np.concatenate([x["Yt"] for x in d])
N, E = Ys[:, 0].astype(float), Ys[:, 1].astype(float)
def ll(k):
    c = N.sum() / np.sum(ws * E ** k)
    return np.sum(N * np.log(c * E ** k)) - c * np.sum(ws * E ** k), c
ks = np.linspace(0.70, 1.10, 81); L = [ll(k)[0] for k in ks]
kb = ks[int(np.argmax(L))]; cb = ll(kb)[1]
print(f"fitted on 2010-2019: kappa {kb:.3f}, c {cb:.3f}")
E5t = Yt[:, 1].astype(float)
with np.errstate(divide="ignore", invalid="ignore"):
    Gt = np.where(E5t > 0, cb * E5t ** (kb - 1), 1.0)
res = {}
for lab, iN, iE in (("M5.5+", 2, 3), ("M6+", 4, 5), ("M7+", 6, 7)):
    n, e = Yt[:, iN].astype(float), Yt[:, iE].astype(float)
    s = np.sum(n * np.log(Gt)) - np.sum((Gt - 1) * e)
    res[lab] = float(np.exp(s / n.sum()))
ai = json.load(open(f"{AO}/test_results.json"))["test"]
print("gain per quake on 2020-2026, flattening only:", {k: round(v, 4) for k, v in res.items()}, "| AI model:", {k: round(ai[k]["gain"], 4) for k in res})
json.dump(dict(kappa=float(kb), c=float(cb), gain=res), open(f"{AO}/posthoc_flatten.json", "w"), indent=1)

# %% [149] 2026-12-11 06:54 UTC | Confirm which sequence makes the 2025 jump in the score (largest weekly jump and the biggest quake that week)
import os, numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
dg = np.load(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "aicat", "test_diag.npz"))
jumps = np.diff(np.concatenate([[0], dg["cum6"]]))
top = np.argsort(jumps)[-3:][::-1]
for k in top:
    ws_ = pd.Timestamp("2020-01-03") + pd.Timedelta(days=7 * int(k))
    print(f"week starting {ws_.date()}: +{jumps[k]:.2f} nats")
ev = zone_events("OK/PA#0"); ev = ev[(ev.magnitude >= 7.0)]
ev["date"] = (D0 + pd.to_timedelta(ev.t, unit="D")).dt.date
print(ev[ev.t >= T2d_][["date", "magnitude", "latitude", "longitude"]].to_string(index=False))

# %% [150] 2026-12-11 06:54 UTC | Odds the frozen AI model gave, relative to strong ETAS, in the cells where M6+ quakes struck in the week of the 2025 Kamchatka M8.8
import os, sys, pickle
import numpy as np, pandas as pd
sys.path.insert(0, "aicat"); import grid as gd
AO = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "aicat")
dg = np.load(f"{AO}/test_diag.npz"); jumps = np.diff(np.concatenate([[0], dg["cum6"]]))
fm = pickle.load(open(f"{AO}/final_model.pkl", "rb"))
info = pd.read_csv(f"{AO}/zones_info.csv"); zi = int(np.nonzero(info.zone.to_numpy() == "OK/PA#0")[0][0])
dz = np.load(f"{AO}/zone_{zi:02d}.npz"); Xt, Yt = dz["Xt"], dz["Yt"]
k = 522 + int(np.argmax(jumps))
sel = Yt[:, 8].astype(int) == k
G = np.exp(fm["alpha"] * np.log(fm["model"].predict(Xt[sel]))); Y = Yt[sel]; hit = Y[:, 4] > 0
print(f"week index {k}: {int(Y[:,4].sum())} M6+ quakes in {hit.sum()} cells")
print("model odds vs strong ETAS in those cells:", np.round(G[hit], 2))
print("strong ETAS expected M6+ in those cells:", np.round(Y[hit, 5], 3), "| quakes:", Y[hit, 4].astype(int))
print("zone-wide expected M6+ that week: strong", round(float(Y[:, 5].sum()), 2), "| model", round(float((G * Y[:, 5]).sum()), 2))
fi = [gd.FEATURES.index(f) for f in ("mmax_blk_4", "n_zone_1", "log10_days_since_M6_blk")]
print("hit-cell features (largest quake nearby past 4 weeks, log zone quakes last week, log10 days since M6 nearby):", Xt[sel][hit][:, fi].round(2).tolist())

# %% [151] 2026-12-11 06:56 UTC | Pre-registered backtest: frozen AI correction scored against strong ETAS on 2005-2009, which no model was trained or selected on
import os, sys, json, time, pickle, hashlib
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
sys.path.insert(0, "etasfast"); sys.path.insert(0, "etasfast/bench"); sys.path.insert(0, "aicat")
from etasfast import forecast as efc
from etasfast.core import time_integral
from score_fast import _Strong
import importlib, grid as gd; importlib.reload(gd)
g = globals()
AO = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "aicat")
print("model sha256", hashlib.sha256(open(f"{AO}/final_model.pkl", "rb").read()).hexdigest()[:16])
fm = pickle.load(open(f"{AO}/final_model.pkl", "rb")); est, alpha = fm["model"], fm["alpha"]
gd.N_EXT = 522
S05 = S0w - 7.0 * 261
print("backtest weeks start", (D0 + pd.Timedelta(days=S05)).date(), "to", (D0 + pd.Timedelta(days=S05 + 7 * 260)).date())
t0 = time.time(); X_, Y_ = [], []
for zi, z in enumerate(ZN):
    pj = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json"))
    zg = gd.zone_grid(z, pj, g, _Strong, efc, time_integral)
    if zi == 0:   # the code change must leave the 2020-2026 features as they were
        Xa_chk, _, _ = gd.features(zg, S0w)
        old = np.load(f"{AO}/zone_00.npz")["Xt"]
        new = Xa_chk[:, 522:].reshape(-1, Xa_chk.shape[-1])
        print("check vs saved 2020-2026 features, max abs difference:", float(np.nanmax(np.abs(new - old))), "| NaN pattern equal:", bool((np.isnan(new) == np.isnan(old)).all()))
    Xa, N, E = gd.features(zg, S05, n_weeks=261, e_off=261)
    C = zg["cells"].size
    cc, kk = np.meshgrid(np.arange(C), np.arange(261), indexing="ij")
    X_.append(Xa.reshape(-1, Xa.shape[-1]))
    Y_.append(np.stack([N[5.5], E[5.5], N[6.0], E[6.0], N[7.0], E[7.0], kk, np.full(cc.shape, zi)], -1).reshape(-1, 8).astype(np.float64))
Xb, Yb = np.concatenate(X_), np.concatenate(Y_)
print(f"features built in {time.time()-t0:.0f} s: {len(Xb)} rows")
f_b = alpha * np.log(est.predict(Xb)); G = np.exp(f_b)
blk = Yb[:, 6].astype(int) // 13; nb = blk.max() + 1; zone = Yb[:, 7].astype(int)
rng = np.random.default_rng(1); bidx = rng.integers(0, nb, (2000, nb))
out = {}
for lab, iN, iE in (("M6+", 2, 3), ("M5.5+", 0, 1), ("M7+", 4, 5)):
    N, E = Yb[:, iN], Yb[:, iE]
    c = N * f_b - (G - 1) * E; s, n = c.sum(), N.sum()
    sb = np.bincount(blk, weights=c, minlength=nb)[bidx].sum(1); nq = np.bincount(blk, weights=N, minlength=nb)[bidx].sum(1)
    lo, hi = np.percentile(np.exp(sb / nq), [2.5, 97.5])
    pz = pd.DataFrame({"z": zone, "s": c, "n": N}).groupby("z").sum(); pz = pz[pz.n > 0]
    loo = np.exp((s - pz.s) / (n - pz.n))
    out[lab] = dict(quakes=int(n), expected_strong=float(E.sum()), expected_model=float((G * E).sum()), score=float(s), gain=float(np.exp(s / n)),
                    ci=[float(lo), float(hi)], zones_won=int((pz.s > 0).sum()), zones_scored=int(len(pz)), loo_min=float(loo.min()), loo_max=float(loo.max()))
    print(f"{lab}: {n:.0f} quakes | strong expected {E.sum():.1f}, model {(G*E).sum():.1f} | score {s:+.2f} | gain per quake {np.exp(s/n):.4f} "
          f"(95% {lo:.4f}-{hi:.4f}) | zones won {(pz.s > 0).sum()}/{len(pz)} | leave-one-zone-out {loo.min():.4f}-{loo.max():.4f}")
json.dump(out, open(f"{AO}/backtest_2005_2009.json", "w"), indent=1)
cum = np.cumsum(np.bincount(Yb[:, 6].astype(int), weights=Yb[:, 2] * f_b - (G - 1) * Yb[:, 3]))
np.save(f"{AO}/backtest_cum6.npy", cum)
print("M6+ running score at each year end:", {2005 + i: round(float(cum[min(52 * (i + 1), len(cum)) - 1]), 1) for i in range(5)})

# %% [152] 2026-12-11 06:57 UTC | Update panel a of the step 3 figure with the 2005-2009 replication beside the 2020-2026 test
import glob as _glob, os, pathlib, json
import numpy as np, pandas as pd
# (helper-library setup for figure styling and paper lookups omitted)
import matplotlib.pyplot as plt, matplotlib.dates as mdates
from PIL import Image
from scipy import stats as sst
AO = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "aicat")
tr = json.load(open(f"{AO}/test_results.json"))["test"]; bt = json.load(open(f"{AO}/backtest_2005_2009.json")); dg = np.load(f"{AO}/test_diag.npz")
apply_figure_style()
# Methods: ai_catalog_test.png
# 1. Strong ETAS weekly forecasts (fitted on 2000-2019) integrated over 1-degree cells in 57 subduction zones; 3,456 cells.
# 2. A boosted-tree model (24 catalog features, all from quakes before each week) multiplies the forecast; trained on 2010-2019, settings chosen on 2017-2019, frozen.
# 3. Panel a: gain per quake over strong ETAS, exp(score / quakes), on the 2020-2026 test and the 2005-2009 replication (neither used for training or selection), 95% intervals from 2,000 block-bootstrap resamples of 13-week blocks.
# 4. Panel b: running total of the M6+ score (log-likelihood gain, nats) through 2020-2026.
# 5. Panel c: 2020-2026 M5.5+ quakes divided by strong ETAS's expectation, in the busiest 10% of cell-weeks by strong-ETAS rate and in the rest (exact 95% Poisson intervals), with the model's average correction.
BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "0.55"
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1.15, 1.3, 1], wspace=0.45))
ax = axs[0]
for i, lab in enumerate(("M5.5+", "M6+", "M7+")):
    for dx, res, col, name in ((-0.13, tr, BLUE, "2020-2026 test"), (0.13, bt, ORANGE, "2005-2009 replication")):
        r = res[lab]
        ax.errorbar(i + dx, r["gain"], yerr=[[r["gain"] - r["ci"][0]], [r["ci"][1] - r["gain"]]], fmt="o", color=col, ms=4.5, lw=1.2, capsize=0,
                    label=name if i == 0 else None)
ax.axhline(1, color=GREY, lw=0.8, ls="--")
ax.set_xticks(range(3)); ax.set_xticklabels(["M5.5+", "M6+", "M7+"]); ax.set_xlim(-0.5, 2.5); ax.set_ylim(0.95, 1.2)
ax.set_yticks([0.95, 1.0, 1.05, 1.10, 1.15]); ax.set_yticklabels(["0.95", "1.00", "1.05", "1.10", "1.15"])
ax.set_ylabel("Gain per quake vs strong ETAS"); ax.set_title("AI beats strong ETAS", loc="left")
ax.legend(loc="upper right", frameon=False, handletextpad=0.1, borderaxespad=0.1, fontsize=7)
ax = axs[1]
t = pd.Timestamp("2020-01-03") + pd.to_timedelta(7 * np.arange(len(dg["cum6"])), unit="D")
ax.plot(t, dg["cum6"], color=BLUE, lw=1.6)
ax.axhline(0, color=GREY, lw=0.8, ls="--")
ax.set_ylabel("M6+ score gain (nats)"); ax.set_title("Gain builds up, 2020-2026", loc="left")
ax.xaxis.set_major_locator(mdates.YearLocator(2)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y")); ax.margins(x=0.02)
ax = axs[2]
N = dg["dec_N"]; E = dg["dec_E"]; GE = dg["dec_model"] * dg["dec_E"]
grp = [("busiest\n10%", N[9], E[9], GE[9]), ("other\n90%", N[:9].sum(), E[:9].sum(), GE[:9].sum())]
for i, (lab, n_, e_, ge_) in enumerate(grp):
    lo, hi = sst.chi2.ppf(0.025, 2 * n_) / 2 / e_, sst.chi2.ppf(0.975, 2 * n_ + 2) / 2 / e_
    ax.errorbar(i, n_ / e_, yerr=[[n_ / e_ - lo], [hi - n_ / e_]], fmt="o", color=GREY, ms=5, lw=1.2, capsize=0, label="quakes / strong ETAS" if i == 0 else None)
    ax.plot([i - 0.22, i + 0.22], [ge_ / e_] * 2, color=ORANGE, lw=2.2, label="AI correction" if i == 0 else None)
ax.axhline(1, color=GREY, lw=0.8, ls="--")
ax.set_xticks([0, 1]); ax.set_xticklabels([g_[0] for g_ in grp]); ax.set_xlim(-0.6, 1.6); ax.set_ylim(0.6, 1.5)
ax.set_ylabel("Ratio to strong ETAS"); ax.set_title("Trims hot spots", loc="left")
ax.legend(loc="upper left", frameon=False, handlelength=1.2, borderaxespad=0.1)
panel_letter(axs[0], "a", dx=-0.30); panel_letter(axs[1], "b", dx=-0.26); panel_letter(axs[2], "c", dx=-0.32)
fig.savefig("ai_catalog_test.png")
scratch = pathlib.Path(os.environ.get("QUAKE_WORKDIR", ".")).absolute() / ".cache"
found = render_check(fig, final_width_in=7.2, min_pt=7)
findings = {k: v for k, v in found.items() if v}
print("layout check:", f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
saved_dpi = round(Image.open("ai_catalog_test.png").info.get("dpi", (0,))[0], 1) or 400
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")):
    stale.unlink(missing_ok=True)
im = Image.open("ai_catalog_test.png"); im.resize((720, round(im.height * 720 / im.width))).save(scratch / "whole.png")
for letter, box in panel_crops(fig, dpi=saved_dpi).items():
    Image.open("ai_catalog_test.png").crop(box).save(scratch / f"crop_{letter}.png")
plt.close(fig)

# %% [153] 2026-12-11 06:58 UTC | Check the last quake date in the zone catalogs and how the catalog was fetched
import os
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
last = max(float(zone_events(z).t.max()) for z in ZN)
print("last quake in the zone catalogs:", D0 + pd.Timedelta(days=last), "| study weeks end", (D0 + pd.Timedelta(days=float(sw[-1]) + 7)).date())
import glob
print([os.path.basename(p) for p in glob.glob(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "*"))][:30])

# %% [154] 2026-12-11 06:58 UTC | Count Nevada Geodetic Laboratory GPS stations in Japan with data in 2010-2026, to back the Japan suggestion
import os, pandas as pd
G_ = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "global")
gi = pd.read_csv(f"{G_}/gps_stations_all.csv")
gi["lon180"] = ((gi.lon + 180) % 360) - 180
gi["end"] = pd.to_datetime(gi.end, format="mixed"); gi["beg"] = pd.to_datetime(gi.beg, format="mixed")
jp = gi[gi.lat.between(24, 46) & gi.lon180.between(122, 149)]
act = jp[(jp.end >= "2020-01-01") & (jp.beg <= "2015-01-01")]
print("NGL stations in the Japan box:", len(jp), "| running 2015-2020 or longer:", len(act))
for name, (la0, la1, lo0, lo1) in {"California": (32, 42, -125, -114), "Cascadia": (40, 50, -128, -120), "Chile": (-45, -17, -76, -66), "New Zealand": (-48, -34, 166, 179)}.items():
    s = gi[gi.lat.between(la0, la1) & gi.lon180.between(lo0, lo1)]
    print(f"{name}: {len(s)} stations, {int(((s.end >= '2020-01-01') & (s.beg <= '2015-01-01')).sum())} running 2015-2020")

# %% [155] 2026-12-11 11:55 UTC | Scoping on 2010-2019: share of M6+ quakes triggered inside the same forecast week by a nearby earlier quake, plus the Kamchatka 2025 week
import os, sys
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
sys.path.insert(0, "slowslip"); import forecast_test as ft
rows = []
for z in ZN:
    ev = zone_events(z).sort_values("t")
    t, m, la, lo = ev.t.to_numpy(), ev.magnitude.to_numpy(), ev.latitude.to_numpy(), ev.longitude.to_numpy()
    tg = np.nonzero((m >= 6.0) & (t >= S0w) & (t < T2d_))[0]
    for j in tg:
        wk0 = S0w + 7 * np.floor((t[j] - S0w) / 7)                     # start of the target's forecast week
        prev = np.nonzero((t < t[j]) & (t >= wk0) & (m >= 5.0))[0]      # M5+ earlier in the same week
        near = prev[ft.dist_km(la[j], lo[j], la[prev], lo[prev]) <= 300] if prev.size else prev
        big = near[m[near] >= m[j] - 1.0] if near.size else near
        rows.append(dict(zone=z, M=m[j], same_week_trigger=bool(near.size), same_week_big=bool(big.size)))
r = pd.DataFrame(rows)
print(f"2010-2019 M6+ quakes: {len(r)}; with an M5+ within 300 km earlier in the same week: {r.same_week_trigger.mean():.1%}; "
      f"with one at most 1 magnitude smaller: {r.same_week_big.mean():.1%}")
print("M7+ only:", f"{r[r.M >= 7].same_week_trigger.mean():.1%} of {int((r.M >= 7).sum())}")
ev = zone_events("OK/PA#0"); ev["time"] = D0 + pd.to_timedelta(ev.t, unit="D")
wk = ev[(ev.time >= "2025-07-25") & (ev.time < "2025-08-01") & (ev.magnitude >= 6.0)].sort_values("time")
print(wk[["time", "magnitude"]].to_string(index=False))

# %% [156] 2026-12-11 12:36 UTC | Check the update-after-every-quake engine on one zone against the C rate, the weekly engine and its own plain mode
import os, sys, json, time, pickle
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
sys.path.insert(0, "forecast_v2")
import importlib, engine as eng, score as sc
importlib.reload(eng); importlib.reload(sc)
g = globals()
slab = eng.SlabStrike(f"{G}/slab2/x/Slab2Distribute_Mar2018/Slab2_TXT")
sizes = {z: len(zone_events(z)) for z in ZN}
z = sorted(sizes, key=sizes.get)[len(sizes) // 3]
t0 = time.time(); zd = eng.prep_zone(z, g, slab); print(z, sizes[z], "quakes; big quakes", zd["big"].size, "with strike", int(np.isfinite(zd["strike"]).sum()), f"{time.time()-t0:.1f} s")
t0 = time.time(); res = eng.run_strong(zd, sc.BOUNDS); print(f"plain run {time.time()-t0:.1f} s")
c_rate = rate(zd["t"], zd["la"], zd["lo"], zd["t"], zd["la"], zd["lo"], zd["mp"], zd["szn"].par)
ok = c_rate > 0
print("1) triggered rate vs C st_rate: max relative difference", float(np.max(np.abs(res["trig"][ok] / c_rate[ok] - 1))))
k0, a, c, om, tau, d, gm, rh = zd["par"]; t = zd["t"]
diffs = []
for w_ in (100, 400, 700):
    s0 = sw[w_]; p_ = t < s0
    direct = zd["bg_day"] * 7 + np.sum(zd["prod"][p_] * eng.TI(c, om, tau, s0 - t[p_], s0 + 7 - t[p_]))
    CF, Ntot = zd["szn"].week(s0)
    diffs.append(direct / (Ntot / CF) - 1)
print("2) expected count over a week from earlier quakes vs the weekly engine: relative differences", np.round(diffs, 12))
t0 = time.time(); res2 = eng.run_strong(zd, sc.BOUNDS, a0=1e12); print(f"spread-rate run {time.time()-t0:.1f} s")
print("3) spread-rate mode with a0=1e12 vs plain: rate", float(np.max(np.abs(res2["trig"][ok] / res["trig"][ok] - 1))),
      "| expected counts", float(np.max(np.abs(res2["Cb"] / np.where(res["Cb"] > 0, res["Cb"], 1) - 1))))

# %% [157] 2026-12-11 12:37 UTC | Set up the shared kernel and re-check the spread-rate recursion against plain strong ETAS after the log1p fix, on two zones
import os, sys, json, time, pickle
import numpy as np, pandas as pd
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
sys.path.insert(0, "forecast_v2")
import importlib, engine as eng, score as sc
importlib.reload(eng); importlib.reload(sc)
g = globals()
slab = eng.SlabStrike(f"{G}/slab2/x/Slab2Distribute_Mar2018/Slab2_TXT")
sizes = {z: len(zone_events(z)) for z in ZN}
for z_ in (sorted(sizes, key=sizes.get)[len(sizes) // 3], sorted(sizes, key=sizes.get)[-5]):
    zd_ = eng.prep_zone(z_, g, slab)
    t0 = time.time(); p0 = eng.run_strong(zd_, sc.BOUNDS); t1 = time.time(); p1 = eng.run_strong(zd_, sc.BOUNDS, a0=1e12); t2 = time.time()
    ok_ = p0["trig"] > 0
    print(z_, sizes[z_], "quakes | plain", round(t1 - t0, 1), "s, spread-rate", round(t2 - t1, 1), "s | rate diff",
          float(np.max(np.abs(p1["trig"][ok_] / p0["trig"][ok_] - 1))), "| expected-count diff", float(np.max(np.abs(p1["Cb"] / np.where(p0["Cb"] > 0, p0["Cb"], 1) - 1))))

# %% [158] 2026-12-11 12:37 UTC | Step 1: score strong ETAS updated after every quake (and basic ETAS) against each period's map, all 57 zones, development years only
O2 = os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "forecast_v2"); os.makedirs(O2, exist_ok=True)
t0 = time.time()
ZD, BASE, MAPS = {}, {}, {}
for z in ZN:
    zd = eng.prep_zone(z, g, slab); zd.pop("szn")
    ZD[z] = zd
    MAPS[z] = {w: eng.period_map(z, g, sc.MAP_END[w]) for w in sc.WINDOWS}
    BASE[z] = eng.basic_rates(zd, sc.BOUNDS)
print(f"zones prepared in {time.time()-t0:.0f} s")
def build(a0=np.inf, stretch=0.0, keep=False):
    recs, runs = [], {}
    for z in ZN:
        st_ = eng.run_strong(ZD[z], sc.BOUNDS, a0=a0, stretch=stretch, keep=keep)
        runs[z] = st_
        recs.append(sc.zone_record(ZD[z], g, eng, MAPS[z], st_, BASE[z]))
    return recs, runs
t0 = time.time(); R0, RUN0 = build(); print(f"plain strong ETAS, all zones: {time.time()-t0:.0f} s")
pickle.dump(dict(R0=R0), open(f"{O2}/records_plain.pkl", "wb"))
def report(recs, label, **kw):
    out = {}
    for w in ("fit", "check"):
        for Mt in (5.0, 5.5, 6.0, 7.0):
            out[(w, Mt)] = sc.gain(recs, w, Mt, **kw)
    # 2010-2019 combined, as in the study's weekly table
    for Mt in (6.0, 7.0):
        s = sum(sc.gain(recs, w, Mt, **kw)[1] for w in ("fit", "check")); n = sum(sc.gain(recs, w, Mt, **kw)[2] for w in ("fit", "check"))
        out[("2010-2019", Mt)] = (float(np.exp(s / n)), s, n)
    print(label, " | ".join(f"{w} M{Mt}: {v[0]:.2f}x ({v[2]})" for (w, Mt), v in out.items()))
    return out
g_strong = report(R0, "strong ETAS, updated after every quake vs map:")
g_basic = report(R0, "basic ETAS, updated after every quake vs map:", weights=(0.0, 1.0, 0.0))

# %% [159] 2026-12-11 12:39 UTC | Look for artifacts behind the big gain: calibration, the largest per-quake gains, possible duplicate catalog entries, and how much comes from very short delays
rows = []
for r, z in zip(R0, ZN):
    zd = ZD[z]; t = zd["t"]; m = zd["m"]
    for w in ("fit", "check"):
        W = r["win"][w]; sel = np.nonzero((t >= W["T1"]) & (t < W["T2"]) & (m >= 6.0 - 1e-9))[0]
        for j in sel:
            k0, a, c, om, tau, d, gm, rh = zd["par"]
            par = np.nonzero(t < t[j])[0]
            gij = zd["A"][par] * np.exp(-(t[j] - t[par]) / tau) * (t[j] - t[par] + c) ** (-(1 + om)) * (eng.hav_km(zd["la"][j], zd["lo"][j], zd["la"][par], zd["lo"][par]) ** 2 + zd["D"][par]) ** (-(1 + rh))
            top = par[np.argmax(gij)] if par.size else -1
            rows.append(dict(zone=z, w=w, M=m[j], lg=np.log(r["lam_s"][j] / (W["cref"] * W["u"][j])),
                             top_dt_min=(t[j] - t[top]) * 1440 if top >= 0 else np.nan, top_km=float(eng.hav_km(zd["la"][j], zd["lo"][j], zd["la"][top], zd["lo"][top])) if top >= 0 else np.nan,
                             top_M=m[top] if top >= 0 else np.nan, top_share=float(gij.max() / r["lam_s"][j]) if par.size else 0))
T = pd.DataFrame(rows)
print("M6+ quakes 2010-2019:", len(T), "| mean log gain vs map", round(T.lg.mean(), 2), "->", round(np.exp(T.lg.mean()), 1), "x before the expected-count term")
for w in ("fit", "check"):
    Lexp = sum(np.exp(-r["beta"] * (6.0 - r["mc"])) * r["win"][w]["Ls"] for r in R0); Lmap = sum(np.exp(-r["beta"] * (6.0 - r["mc"])) * r["win"][w]["Lm"] for r in R0)
    print(f"{w}: M6+ observed {int((T.w == w).sum())}, expected strong (updated) {Lexp:.1f}, map {Lmap:.1f}")
print("largest per-quake log gains:"); print(T.sort_values("lg", ascending=False).head(8)[["zone", "M", "lg", "top_dt_min", "top_km", "top_M", "top_share"]].round(2).to_string(index=False))
print("possible duplicates (main trigger within 2 min and 20 km):", int(((T.top_dt_min < 2) & (T.top_km < 20)).sum()))
for cut, lab in ((60, "1 hour"), (1440, "1 day"), (10080, "1 week")):
    s = T.top_dt_min < cut
    print(f"M6+ whose main trigger came less than {lab} before: {s.mean():.1%} of quakes, {T.lg[s].sum() / T.lg.sum():.1%} of the summed log gain")

# %% [160] 2026-12-11 12:40 UTC | Inspect the 12 possible duplicate catalog entries and score plain strong ETAS with reporting delays of 10 minutes, 1 hour and 1 day
dup = []
for z in ZN:
    zd = ZD[z]; t, m = zd["t"], zd["m"]
    ev = zone_events(z)
    for j in np.nonzero((t >= sc.B_FIT) & (t < sc.B_TEST) & (m >= 6.0 - 1e-9))[0]:
        p_ = np.nonzero((t < t[j]) & (t > t[j] - 2 / 1440))[0]
        for i in p_:
            dkm = float(eng.hav_km(zd["la"][j], zd["lo"][j], zd["la"][i], zd["lo"][i]))
            if dkm < 20:
                dup.append(dict(zone=z, id_i=ev.id.iloc[i], M_i=m[i], id_j=ev.id.iloc[j], M_j=m[j], dt_s=round((t[j] - t[i]) * 86400, 1), km=round(dkm, 1)))
print(pd.DataFrame(dup).to_string(index=False))
def plain_delay(zd, delay):
    t = zd["t"]; k0, a, c, om, tau, d, gm, rh = zd["par"]; trig = np.zeros(t.size)
    for k in range(1, t.size):
        dt = t[k] - t[:k]; p_ = np.nonzero(dt > delay)[0]
        if p_.size:
            trig[k] = np.sum(zd["A"][p_] * np.exp(-dt[p_] / tau) * (dt[p_] + c) ** (-(1 + om)) * (eng.hav_km(zd["la"][k], zd["lo"][k], zd["la"][p_], zd["lo"][p_]) ** 2 + zd["D"][p_]) ** (-(1 + rh)))
    Cb = np.array([np.sum(zd["prod"][t < T - delay] * eng.TI(c, om, tau, np.full(int((t < T - delay).sum()), delay), T - t[t < T - delay])) for T in sc.BOUNDS])
    return dict(trig=trig, Cb=Cb)
RD = {}
for delay, lab in ((10 / 1440, "10 min"), (1 / 24, "1 hour"), (1.0, "1 day")):
    recs = [sc.zone_record(ZD[z], g, eng, MAPS[z], plain_delay(ZD[z], delay), BASE[z]) for z in ZN]
    RD[lab] = recs
    s = sum(sc.gain(recs, w, 6.0)[1] for w in ("fit", "check")); s7 = sum(sc.gain(recs, w, 7.0)[1] for w in ("fit", "check"))
    print(f"strong ETAS updated with a {lab} delay, 2010-2019 vs map: M6+ {np.exp(s / 888):.2f}x, M7+ {np.exp(s7 / 95):.2f}x | "
          f"check years M6+ {sc.gain(recs, 'check', 6.0)[0]:.2f}x")

# %% [161] 2026-12-11 12:42 UTC | Step 2: sequence spread rates (gamma-Poisson productivity updates) for six prior strengths; choose on 2010-2016 M5.0+, check on 2017-2019
def dscore(recs_x, recs_0, w, Mt, lam_key="lam_s"):
    """score(model) - score(plain strong ETAS), both updated after every quake; no map involved."""
    s = 0.0; n = 0
    for rx, r0 in zip(recs_x, recs_0):
        W = r0["win"][w]; t, m = r0["t"], r0["m"]
        sel = (t >= W["T1"]) & (t < W["T2"]) & (m >= Mt - 1e-9)
        Pt = np.exp(-r0["beta"] * (Mt - r0["mc"]))
        s += np.sum(np.log(rx[lam_key][sel] / r0["lam_s"][sel])) - Pt * (rx["win"][w]["Ls"] - W["Ls"]); n += int(sel.sum())
    return float(s), n
pickle.dump(dict(ZD={z: {k: v for k, v in ZD[z].items() if k != "poly"} for z in ZN}, MAPS=MAPS, BASE=BASE), open(f"{O2}/zones_prepared.pkl", "wb"))
RT = {}
t0 = time.time()
for a0 in (0.5, 1.0, 2.0, 5.0, 10.0, 30.0):
    recs, _ = build(a0=a0)
    RT[a0] = recs
    f50 = dscore(recs, R0, "fit", 5.0); c55 = dscore(recs, R0, "check", 5.5); c60 = dscore(recs, R0, "check", 6.0)
    print(f"a0={a0:5.1f}: fit M5.0+ {f50[0]:+8.1f} nats ({np.exp(f50[0]/f50[1]):.4f}x per quake) | check M5.5+ {np.exp(c55[0]/c55[1]):.4f}x | check M6+ {np.exp(c60[0]/c60[1]):.4f}x  [{time.time()-t0:.0f} s]", flush=True)

# %% [162] 2026-12-11 12:46 UTC | Step 3: rupture-shaped aftershock zones for M6.5+ quakes at five stretch factors; choose on 2010-2016 M5.0+, check on 2017-2019
print("M6.5+ quakes with a Slab2 strike within 150 km:", sum(int(np.isfinite(ZD[z]["strike"]).sum()) for z in ZN), "of", sum(ZD[z]["big"].size for z in ZN))
RS = {}
t0 = time.time()
for s_ in (0.5, 1.0, 1.5, 2.0, 3.0):
    recs, _ = build(stretch=s_)
    RS[s_] = recs
    f50 = dscore(recs, R0, "fit", 5.0); c55 = dscore(recs, R0, "check", 5.5); c60 = dscore(recs, R0, "check", 6.0); c70 = dscore(recs, R0, "check", 7.0)
    print(f"stretch {s_:3.1f}: fit M5.0+ {f50[0]:+8.1f} nats ({np.exp(f50[0]/f50[1]):.4f}x per quake) | check M5.5+ {np.exp(c55[0]/c55[1]):.4f}x | "
          f"M6+ {np.exp(c60[0]/c60[1]):.4f}x | M7+ {np.exp(c70[0]/c70[1]):.4f}x  [{time.time()-t0:.0f} s]", flush=True)

# %% [163] 2026-12-11 12:47 UTC | Step 4: fit linear-pool weights for strong ETAS (stretched), basic ETAS and the map on 2010-2016 M5.0+, check on 2017-2019
from scipy.optimize import minimize
RB = RS[0.5]
def pool_terms(recs, w, Mt):
    """Per-target component rates and Pt-scaled expected counts, stacked over zones."""
    L, E = [], np.zeros(3)
    for r in recs:
        W = r["win"][w]; t, m = r["t"], r["m"]
        sel = (t >= W["T1"]) & (t < W["T2"]) & (m >= Mt - 1e-9)
        Pt = np.exp(-r["beta"] * (Mt - r["mc"]))
        L.append(np.stack([r["lam_s"][sel], r["rate_b"][sel] * W["u"][sel], W["cref"] * W["u"][sel]], 1))
        E += Pt * np.array([W["Ls"], W["Lb"], W["Lm"]])
    return np.concatenate(L), E
def pool_ll(wts, L, E):
    return float(np.sum(np.log(L @ wts)) - E @ wts)
Lf, Ef = pool_terms(RB, "fit", 5.0)
def obj(x):
    w = np.exp(np.concatenate([[0.0], x])); w /= w.sum()
    return -pool_ll(w, Lf, Ef)
best = None
for x0 in ([-3, -3], [-5, -2], [-2, -5], [-6, -6]):
    r_ = minimize(obj, np.array(x0, float), method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-6, maxiter=4000))
    if best is None or r_.fun < best.fun:
        best = r_
w_best = np.exp(np.concatenate([[0.0], best.x])); w_best /= w_best.sum()
print("weights (strong, basic, map):", np.round(w_best, 5))
base_w = np.array([1.0, 0.0, 0.0])
for w, Mt in (("fit", 5.0), ("check", 5.5), ("check", 6.0), ("check", 7.0)):
    L_, E_ = pool_terms(RB, w, Mt)
    d = pool_ll(w_best, L_, E_) - pool_ll(base_w, L_, E_)
    print(f"{w} M{Mt}+: blend vs stretched strong ETAS {d:+.2f} nats over {len(L_)} quakes = {np.exp(d / len(L_)):.4f}x per quake")
json.dump(dict(stretch=0.5, a0="inf", weights=w_best.tolist()), open(f"{O2}/chosen_v2.json", "w"), indent=1)

# %% [164] 2026-12-11 12:50 UTC | AI step data: per zone, cell-week expected counts of the blend (checked against the engine's totals), last night's 24 features plus the 2 new ones, for every week 2005-2026
sys.path.insert(0, "aicat"); sys.path.insert(0, "etasfast"); sys.path.insert(0, "etasfast/bench")
import grid as gd; importlib.reload(gd)
import cells as cl; importlib.reload(cl); importlib.reload(eng)
from etasfast import forecast as efc
from etasfast.core import time_integral
from score_fast import _Strong
for z in ZN:
    pj = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json")); ZD[z]["bm"] = background_model(pj, FITS)
ch2 = json.load(open(f"{O2}/chosen_v2.json")); WTS = tuple(ch2["weights"]); STR = ch2["stretch"]
gd.N_EXT = 522
weeks_all = S0w - 7.0 * 522 + 7.0 * np.arange(522 + 883)
S05 = S0w - 7.0 * 261
AD = f"{O2}/ai"; os.makedirs(AD, exist_ok=True)
t0 = time.time(); chk = []
for zi, z in enumerate(ZN):
    pj = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json"))
    zg = gd.zone_grid(z, pj, g, _Strong, efc, time_integral)
    assert np.allclose(zg["sw"], weeks_all)
    Xr, Nr, Er = gd.features(zg, S05, n_weeks=261, e_off=261)
    Xm, Nm, Em = gd.features(zg, S0w)
    bcw, parts = cl.blend_cell_weeks(ZD[z], zg, STR, WTS, MAPS[z], weeks_all)
    nf = cl.new_features(ZD[z], zg, weeks_all, parts["own"])
    # check: cell-week totals of each part against the engine's window totals (stretched strong, basic, map)
    st_ = RUN_STR[z] if "RUN_STR" in globals() else None
    X = np.concatenate([np.concatenate([Xr, nf[:, 261:522]], -1), np.concatenate([Xm, nf[:, 522:]], -1)], 1)
    Pt = lambda Mt: np.exp(-ZD[z]["beta"] * (Mt - ZD[z]["mc"]))
    B = bcw[:, 261:]
    C = zg["cells"].size
    kk = np.broadcast_to(np.arange(-261, 883)[None, :], (C, 1144)); cc = np.broadcast_to(np.arange(C)[:, None], (C, 1144))
    Y = np.stack([np.concatenate([Nr[5.0], Nm[5.0]], 1), B * Pt(5.0), np.concatenate([Nr[5.5], Nm[5.5]], 1), B * Pt(5.5),
                  np.concatenate([Nr[6.0], Nm[6.0]], 1), B * Pt(6.0), np.concatenate([Nr[7.0], Nm[7.0]], 1), B * Pt(7.0),
                  kk, cc, np.full((C, 1144), zi)], -1).astype(np.float64)
    np.savez(f"{AD}/zone_{zi:02d}.npz", X=X.astype(np.float32), Y=Y)
    for w, (T1, T2) in sc.WINDOWS.items():
        cols = (weeks_all >= T1) & (weeks_all < T2)
        r = [r_ for r_ in RB if r_["z"] == z][0]["win"][w]
        eng_tot = WTS[0] * r["Ls"] + WTS[1] * r["Lb"] + WTS[2] * r["Lm"]
        chk.append(dict(zone=z, w=w, ratio=float(bcw[:, cols].sum() / eng_tot)))
    if zi % 10 == 0:
        print(f"{zi} {z}: {C} cells, {time.time()-t0:.0f} s", flush=True)
chk = pd.DataFrame(chk)
print(f"built in {time.time()-t0:.0f} s; cell totals / engine totals per zone and window: median {chk.ratio.median():.6f}, "
      f"range {chk.ratio.min():.6f}-{chk.ratio.max():.6f}")
print(chk.sort_values("ratio").head(3).to_string(index=False)); print(chk.sort_values("ratio").tail(3).to_string(index=False))
chk.to_csv(f"{AD}/cell_total_check.csv", index=False)

# %% [165] 2026-12-11 12:54 UTC | AI step selection on 2010-2019 only: boosted-tree correction over the blended forecast updated after every quake; fit 2010-2016, choose on 2017-2019 M5.5+, then refit and freeze
import glob as _g2, hashlib
from sklearn.ensemble import HistGradientBoostingRegressor
FEAT = gd.FEATURES + cl.NEW_FEATURES
rng = np.random.default_rng(0)
Xs, Ys, ws_, Xv, Yv = [], [], [], [], []
for f in sorted(_g2.glob(f"{AD}/zone_*.npz")):
    d = np.load(f); X, Y = d["X"].reshape(-1, len(FEAT)), d["Y"].reshape(-1, 11)
    k = Y[:, 8]
    tr = (k >= 0) & (k < 522) & (Y[:, 1] > 0)
    keep = tr & ((Y[:, 0] > 0) | (rng.random(len(Y)) < 0.1))
    Xs.append(X[keep]); Ys.append(Y[keep]); ws_.append(np.where(Y[keep, 0] > 0, 1.0, 10.0))
    va = (k >= 366) & (k < 522)
    Xv.append(X[va]); Yv.append(Y[va])
Xs, Ys, ws_, Xv, Yv = map(np.concatenate, (Xs, Ys, ws_, Xv, Yv))
fit = Ys[:, 8] < 366
Xf, yf, wf = Xs[fit], Ys[fit, 0] / Ys[fit, 1], Ys[fit, 1] * ws_[fit]
Nv, Ev = Yv[:, 2], Yv[:, 3]
print(f"sample rows {len(Xs)} | fit rows {fit.sum()} (M5.0+ quakes {Ys[fit, 0].sum():.0f}) | validation rows {len(Xv)}, M5.5+ quakes {Nv.sum():.0f}, blend expected {Ev.sum():.1f}")
def vscore(G):
    return float(np.sum(Nv * np.log(G)) - np.sum((G - 1) * Ev))
rows = []; t0 = time.time()
for L in (7, 15, 31):
    for msl in (200, 1000):
        for l2 in (0.0, 1.0):
            est = HistGradientBoostingRegressor(loss="poisson", learning_rate=0.05, max_iter=600, max_leaf_nodes=L, min_samples_leaf=msl,
                                                l2_regularization=l2, early_stopping=False, random_state=0).fit(Xf, yf, sample_weight=wf)
            for i, G_ in enumerate(est.staged_predict(Xv)):
                if (i + 1) % 25 == 0:
                    rows.append(dict(leaves=L, min_leaf=msl, l2=l2, trees=i + 1, score=vscore(G_)))
            b_ = max((r for r in rows if (r["leaves"], r["min_leaf"], r["l2"]) == (L, msl, l2)), key=lambda r: r["score"])
            print(f"L{L} m{msl} l2={l2}: best {b_['score']:+.2f} at {b_['trees']} trees, {time.time()-t0:.0f} s", flush=True)
sel_ = pd.DataFrame(rows); sel_.to_csv(f"{AD}/selection_grid.csv", index=False)
b = sel_.loc[sel_.score.idxmax()]
est = HistGradientBoostingRegressor(loss="poisson", learning_rate=0.05, max_iter=int(b.trees), max_leaf_nodes=int(b.leaves), min_samples_leaf=int(b.min_leaf),
                                    l2_regularization=float(b.l2), early_stopping=False, random_state=0).fit(Xf, yf, sample_weight=wf)
f_v = np.log(est.predict(Xv))
al = {a_: vscore(np.exp(a_ * f_v)) for a_ in (0.25, 0.5, 0.75, 1.0)}
a_best = max(al, key=al.get)
print("chosen:", dict(b), "| alpha scores:", {k_: round(v, 2) for k_, v in al.items()}, "-> alpha", a_best,
      f"| validation gain per M5.5+ quake {np.exp(al[a_best] / Nv.sum()):.4f}")
s6 = float(np.sum(Yv[:, 4] * a_best * f_v) - np.sum((np.exp(a_best * f_v) - 1) * Yv[:, 5]))
print(f"validation M6+: {Yv[:, 4].sum():.0f} quakes, gain per quake {np.exp(s6 / Yv[:, 4].sum()):.4f}")
final = HistGradientBoostingRegressor(loss="poisson", learning_rate=0.05, max_iter=int(b.trees), max_leaf_nodes=int(b.leaves), min_samples_leaf=int(b.min_leaf),
                                      l2_regularization=float(b.l2), early_stopping=False, random_state=0).fit(Xs, Ys[:, 0] / Ys[:, 1], sample_weight=Ys[:, 1] * ws_)
pickle.dump(dict(model=final, alpha=a_best, features=FEAT, chosen=dict(b), val_gain_M55=float(np.exp(al[a_best] / Nv.sum())), val_gain_M6=float(np.exp(s6 / Yv[:, 4].sum()))),
            open(f"{AD}/final_model_v2.pkl", "wb"))
print("frozen, sha256", hashlib.sha256(open(f"{AD}/final_model_v2.pkl", "rb").read()).hexdigest()[:16])

# %% [166] 2026-12-11 12:59 UTC | Brute-force check on two zones: scalar-loop rates and quadrature expected counts against the engine, stretched kernels, no delay and a one-hour delay, basic ETAS too
importlib.reload(eng); import bruteforce as bf; importlib.reload(bf)
order_ = sorted(sizes, key=sizes.get)
cands = [z_ for z_ in order_ if 1200 <= sizes[z_] <= 2200 and np.isfinite(ZD[z_]["strike"]).sum() >= 8]
zchk = [order_[len(order_) // 3], cands[0]]
rng_ = np.random.default_rng(5); res_chk = []
for z_ in zchk:
    zd = ZD[z_]; t = zd["t"]
    pool = np.nonzero((t >= sc.B_FIT) & (t < sc.B_TEST))[0]
    js = np.unique(np.concatenate([rng_.choice(pool, min(120, pool.size), replace=False), pool[zd["m"][pool] >= 6.0]]))
    lines = bf.lines_for(zd, 0.5)
    for delay in (0.0, 1 / 24):
        e_ = eng.run_strong(zd, sc.BOUNDS, stretch=0.5, delay=delay)
        lam_e = zd["mu_ev"] + e_["trig"]
        lam_b = np.array([bf.rate_at(zd, j, lines, delay) for j in js])
        Ls_e = zd["bg_day"] * (sc.B_TEST - sc.B_CHECK) + e_["Cb"][3] - e_["Cb"][2]
        Ls_b = bf.expected(zd, e_["prod"], sc.B_CHECK, sc.B_TEST, delay)
        ba = eng.basic_rates(zd, sc.BOUNDS, delay)
        rb_b = np.array([bf.basic_at(zd, j, delay) for j in js])
        Lb_e = zd["basic"]["mu"] * (sc.B_TEST - sc.B_CHECK) + ba[1][3] - ba[1][2]
        Lb_b = bf.basic_expected(zd, sc.B_CHECK, sc.B_TEST, delay)
        res_chk.append(dict(zone=z_, quakes=t.size, stretched=len(lines), delay_h=delay * 24, rates_checked=js.size,
                            rate_max_rel=float(np.max(np.abs(lam_e[js] / lam_b - 1))), expected_rel=float(abs(Ls_e / Ls_b - 1)),
                            basic_rate_max_rel=float(np.max(np.abs(ba[0][js] / rb_b - 1))), basic_expected_rel=float(abs(Lb_e / Lb_b - 1))))
chk_df = pd.DataFrame(res_chk); print(chk_df.to_string(index=False))
print("PASS" if (chk_df[["rate_max_rel", "expected_rel", "basic_rate_max_rel", "basic_expected_rel"]].to_numpy() < 1e-8).all() else "FAIL")
chk_df.to_csv(f"{O2}/bruteforce_check.csv", index=False)

# %% [167] 2026-12-11 13:00 UTC | The pre-registered final test, run once: all rungs on 2020-2026 and 2005-2009 at four reporting delays, split by week, plus the study's weekly strong ETAS re-run per period
import evaluate as ev_
importlib.reload(eng); importlib.reload(sc); importlib.reload(cl); importlib.reload(ev_)
fm2 = pickle.load(open(f"{AD}/final_model_v2.pkl", "rb")); model2, alpha2 = fm2["model"], fm2["alpha"]
print("AI model sha256", hashlib.sha256(open(f"{AD}/final_model_v2.pkl", "rb").read()).hexdigest()[:16])
DELAYS = {"none": 0.0, "10 min": 10 / 1440, "1 hour": 1 / 24, "1 day": 1.0}
PER = {"test": (783, 1144), "rep": (0, 261)}
MTS = (5.5, 6.0, 7.0)
RES = {(P, dl): {Mt: None for Mt in MTS} for P in PER for dl in DELAYS}
WEEKLY = {P: {Mt: None for Mt in MTS} for P in PER}
def acc(store, key, val):
    store[key] = val if store[key] is None else {k: store[key][k] + val[k] for k in val}
t0 = time.time()
for zi, z in enumerate(ZN):
    pj = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json"))
    zg = gd.zone_grid(z, pj, g, _Strong, efc, time_integral)
    d_ = np.load(f"{AD}/zone_{zi:02d}.npz"); X, Y = d_["X"], d_["Y"]
    for P, (i0, i1) in PER.items():
        G = np.exp(alpha2 * np.log(model2.predict(X[:, i0:i1].reshape(-1, X.shape[-1])))).reshape(X.shape[0], i1 - i0)
        Ng = {5.5: Y[:, i0:i1, 2], 6.0: Y[:, i0:i1, 4], 7.0: Y[:, i0:i1, 6]}
        wsr = ev_.weekly_strong(z, g, P, MAPS[z], MTS)
        for Mt in MTS:
            acc(WEEKLY[P], Mt, dict(d=wsr[Mt][0], n=wsr[Mt][1]))
        for dl, dv in DELAYS.items():
            ut = ev_.updated_terms(ZD[z], zg, g, P, MAPS[z], dv, STR, WTS, G, Ng, MTS)
            for Mt in MTS:
                acc(RES[(P, dl)], Mt, ut[Mt])
    if zi % 10 == 0:
        print(f"{zi} {z}: {time.time()-t0:.0f} s", flush=True)
pickle.dump(dict(RES=RES, WEEKLY=WEEKLY), open(f"{O2}/final_test_weekly_terms.pkl", "wb"))
print(f"done in {time.time()-t0:.0f} s")

# %% [168] 2026-12-11 13:00 UTC | The pre-registered final test, run once (loop variables renamed so they no longer overwrite st_lib functions)
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read())
gd.N_EXT = 522
assert callable(P) and isinstance(W, int) and isinstance(G, str)
RES = {(per_, dl): {Mt: None for Mt in MTS} for per_ in PER for dl in DELAYS}
WEEKLY = {per_: {Mt: None for Mt in MTS} for per_ in PER}
t0 = time.time()
for zi, z in enumerate(ZN):
    pj = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json"))
    zg = gd.zone_grid(z, pj, g, _Strong, efc, time_integral)
    d_ = np.load(f"{AD}/zone_{zi:02d}.npz"); Xz, Yz = d_["X"], d_["Y"]
    for per_, (i0, i1) in PER.items():
        Gai = np.exp(alpha2 * np.log(model2.predict(Xz[:, i0:i1].reshape(-1, Xz.shape[-1])))).reshape(Xz.shape[0], i1 - i0)
        Ng = {5.5: Yz[:, i0:i1, 2], 6.0: Yz[:, i0:i1, 4], 7.0: Yz[:, i0:i1, 6]}
        wsr = ev_.weekly_strong(z, g, per_, MAPS[z], MTS)
        for Mt in MTS:
            acc(WEEKLY[per_], Mt, dict(d=wsr[Mt][0], n=wsr[Mt][1]))
        for dl, dv in DELAYS.items():
            ut = ev_.updated_terms(ZD[z], zg, g, per_, MAPS[z], dv, STR, WTS, Gai, Ng, MTS)
            for Mt in MTS:
                acc(RES[(per_, dl)], Mt, ut[Mt])
    if zi % 10 == 0:
        print(f"{zi} {z}: {time.time()-t0:.0f} s", flush=True)
pickle.dump(dict(RES=RES, WEEKLY=WEEKLY), open(f"{O2}/final_test_weekly_terms.pkl", "wb"))
print(f"done in {time.time()-t0:.0f} s")

# %% [169] 2026-12-11 13:08 UTC | Where are the infinite map terms? Count weeks with an infinite score per period, size and model; check engine and grid quake counts agree
for per_ in PER:
    for Mt in MTS:
        wkly = WEEKLY[per_][Mt]; r0 = RES[(per_, "none")][Mt]
        inf_w = {k: int(np.sum(~np.isfinite(r0[k]))) for k in ("plain", "rupture", "blend", "ai")}
        print(f"{per_} M{Mt}+: quakes engine {r0['n'].sum():.0f}, grid {r0['n_grid'].sum():.0f}, weekly scorer {wkly['n'].sum():.0f} | "
              f"weeks with an infinite score: weekly {int(np.sum(~np.isfinite(wkly['d'])))}, updated {inf_w}")

# %% [170] 2026-12-11 13:09 UTC | Primary results for 2020-2026: every rung against the map, the final forecast against strong ETAS updated the same way and against the weekly study model, with 13-week block intervals, at each delay
def contrast(dA, dB, n):
    return ev_.block_ci(dA - dB, n)
rows = []
for Mt in (6.0, 7.0, 5.5):
    wk_ = WEEKLY["test"][Mt]; n = wk_["n"]
    g_w, ci_w = ev_.block_ci(wk_["d"], n)
    rows.append(dict(Mt=Mt, delay="weekly (study)", rung="strong ETAS", gain_vs_map=g_w, ci=ci_w))
    for dl in DELAYS:
        r = RES[("test", dl)][Mt]
        assert np.allclose(r["n"], n)
        for key, lab in (("plain", "strong ETAS"), ("rupture", "+ rupture shapes"), ("blend", "+ blend"), ("ai", "+ AI")):
            gk, cik = ev_.block_ci(r[key], n)
            rows.append(dict(Mt=Mt, delay=dl, rung=lab, gain_vs_map=gk, ci=cik))
        for A, B, lab in (("ai", "plain", "final vs strong ETAS same delay"), ("rupture", "plain", "rupture vs plain"),
                          ("blend", "rupture", "blend vs rupture"), ("ai", "blend", "AI vs blend")):
            gk, cik = contrast(r[A], r[B], n)
            rows.append(dict(Mt=Mt, delay=dl, rung=lab, gain_vs_map=gk, ci=cik))
        gk, cik = contrast(r["ai"], wk_["d"], n)
        rows.append(dict(Mt=Mt, delay=dl, rung="final vs weekly study model", gain_vs_map=gk, ci=cik))
T_ = pd.DataFrame(rows); T_["lo"] = T_.ci.map(lambda c: c[0]); T_["hi"] = T_.ci.map(lambda c: c[1])
T_.drop(columns="ci").to_csv(f"{O2}/final_test_results_2020_2026.csv", index=False)
for Mt in (6.0, 7.0):
    print(f"\n=== 2020-2026, M{Mt}+ ({int(WEEKLY['test'][Mt]['n'].sum())} quakes) ===")
    sub = T_[T_.Mt == Mt]
    print(sub[["delay", "rung", "gain_vs_map", "lo", "hi"]].round(3).to_string(index=False))

# %% [171] 2026-12-11 13:09 UTC | Replication 2005-2009 without the map: the frozen forecast's contrasts with strong ETAS updated the same way and with the weekly study model, all four delays
importlib.reload(ev_)
exec(open(os.path.join(os.environ["QUAKE_WORKDIR"], ".cache", "etas", "st_lib.py")).read()); gd.N_EXT = 522
assert callable(P) and isinstance(G, str)
RES_R = {dl: {Mt: None for Mt in MTS} for dl in DELAYS}; WK_R = {Mt: None for Mt in MTS}
t0 = time.time(); i0, i1 = PER["rep"]
for zi, z in enumerate(ZN):
    pj = json.load(open(f"{FITS}/parameters_{safe(z)}_freebg_full.json"))
    zg = gd.zone_grid(z, pj, g, _Strong, efc, time_integral)
    d_ = np.load(f"{AD}/zone_{zi:02d}.npz"); Xz, Yz = d_["X"], d_["Y"]
    Gai = np.exp(alpha2 * np.log(model2.predict(Xz[:, i0:i1].reshape(-1, Xz.shape[-1])))).reshape(Xz.shape[0], i1 - i0)
    Ng = {5.5: Yz[:, i0:i1, 2], 6.0: Yz[:, i0:i1, 4], 7.0: Yz[:, i0:i1, 6]}
    wsr = ev_.weekly_strong(z, g, "rep", MAPS[z], MTS, use_map=False)
    for Mt in MTS:
        acc(WK_R, Mt, dict(d=wsr[Mt][0], n=wsr[Mt][1]))
    for dl, dv in DELAYS.items():
        ut = ev_.updated_terms(ZD[z], zg, g, "rep", MAPS[z], dv, STR, WTS, Gai, Ng, MTS, use_map=False)
        for Mt in MTS:
            acc(RES_R[dl], Mt, ut[Mt])
pickle.dump(dict(RES_R=RES_R, WK_R=WK_R), open(f"{O2}/final_rep_weekly_terms_mapfree.pkl", "wb"))
print(f"done in {time.time()-t0:.0f} s")
rows = []
for Mt in (6.0, 7.0, 5.5):
    n = WK_R[Mt]["n"]
    for dl in DELAYS:
        r = RES_R[dl][Mt]
        assert np.all(np.isfinite(r["ai"])) and np.allclose(r["n"], n)
        for A, B, lab in (("ai", "plain", "final vs strong ETAS same delay"), ("rupture", "plain", "rupture vs plain"),
                          ("blend", "rupture", "blend vs rupture"), ("ai", "blend", "AI vs blend")):
            gk, cik = ev_.block_ci(r[A] - r[B], n); rows.append(dict(Mt=Mt, delay=dl, contrast=lab, gain=gk, lo=cik[0], hi=cik[1]))
        gk, cik = ev_.block_ci(r["ai"] - WK_R[Mt]["d"], n); rows.append(dict(Mt=Mt, delay=dl, contrast="final vs weekly study model", gain=gk, lo=cik[0], hi=cik[1]))
        gk, cik = ev_.block_ci(r["plain"] - WK_R[Mt]["d"], n); rows.append(dict(Mt=Mt, delay=dl, contrast="strong updated vs weekly study model", gain=gk, lo=cik[0], hi=cik[1]))
TR = pd.DataFrame(rows); TR.to_csv(f"{O2}/final_rep_results_2005_2009.csv", index=False)
for Mt in (6.0, 7.0):
    print(f"\n=== 2005-2009, M{Mt}+ ({int(WK_R[Mt]['n'].sum())} quakes) ===")
    print(TR[TR.Mt == Mt][["delay", "contrast", "gain", "lo", "hi"]].round(3).to_string(index=False))

# %% [172] 2026-12-11 13:13 UTC | Draw the forecast v2 figure: gain per M6+ quake over the map by update speed, and what the new ideas add over strong ETAS updated the same way, in both periods
# (helper-library setup for figure styling and paper lookups omitted)
import matplotlib.pyplot as plt
from PIL import Image
apply_figure_style()
# Methods: forecast_v2_test.png
# 1. Strong ETAS (the study's 2000-2019 fits) scored on every M6+ quake in 57 subduction zones, by exact rate at each quake minus expected count, against the study's map; 2020-2026: 511 quakes.
# 2. "Updated" forecasts use every earlier quake, counted only after a reporting delay (none, 10 minutes, 1 hour, 1 day); weekly is the study's forecast issued once a week.
# 3. Final forecast: strong ETAS with rupture-shaped zones for M6.5+ quakes, blended with basic ETAS and the map (weights from 2010-2016), times a weekly boosted-tree correction (trained 2010-2019); frozen before the test.
# 4. Intervals: 95%, from 2,000 resamples of 13-week blocks.
# 5. Panel b: final forecast against strong ETAS updated with the same delay, on 2020-2026 and on 2005-2009 (both untouched when the forecast was built).
BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "0.55"
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.35))
cats = ["weekly", "1 day", "1 hour", "10 min", "none"]
labels = ["weekly", "1 day", "1 hour", "10 min", "instant"]
sub = T_[T_.Mt == 6.0]
def get(delay, rung):
    r = sub[(sub.delay == delay) & (sub.rung == rung)].iloc[0]; return r.gain_vs_map, r.lo, r.hi
for i, cname in enumerate(cats):
    if cname == "weekly":
        v, lo, hi = get("weekly (study)", "strong ETAS")
        a1.errorbar(i, v, yerr=[[v - lo], [hi - v]], fmt="o", color=BLUE, ms=5, lw=1.2, capsize=0)
        continue
    v, lo, hi = get(cname, "strong ETAS")
    a1.errorbar(i - 0.12, v, yerr=[[v - lo], [hi - v]], fmt="o", color=BLUE, ms=5, lw=1.2, capsize=0, label="strong ETAS" if i == 1 else None)
    v, lo, hi = get(cname, "+ AI")
    a1.errorbar(i + 0.12, v, yerr=[[v - lo], [hi - v]], fmt="s", color=ORANGE, ms=5, lw=1.2, capsize=0, label="final forecast" if i == 1 else None)
a1.axhline(10, color=GREY, lw=0.8, ls="--"); a1.text(-0.35, 10.6, "10x goal", fontsize=7, color=GREY, va="bottom")
a1.set_yscale("log"); a1.set_ylim(1, 40); a1.set_yticks([1, 2, 5, 10, 20]); a1.set_yticklabels(["1", "2", "5", "10", "20"])
a1.set_xticks(range(5)); a1.set_xticklabels(labels); a1.set_xlim(-0.5, 4.5)
a1.set_xlabel("Update speed (delay after each quake)"); a1.set_ylabel("Gain per M6+ quake vs map")
a1.set_title("10x needs near-instant updates", loc="left")
a1.legend(loc="upper left", frameon=False, handletextpad=0.2, borderaxespad=0.1)
dls = ["1 day", "1 hour", "10 min", "none"]
for j, dl in enumerate(dls):
    r = sub[(sub.delay == dl) & (sub.rung == "final vs strong ETAS same delay")].iloc[0]
    a2.errorbar(j - 0.12, r.gain_vs_map, yerr=[[r.gain_vs_map - r.lo], [r.hi - r.gain_vs_map]], fmt="o", color=ORANGE, ms=5, lw=1.2, capsize=0, label="2020-2026 test" if j == 0 else None)
    rr = TR[(TR.Mt == 6.0) & (TR.delay == dl) & (TR.contrast == "final vs strong ETAS same delay")].iloc[0]
    a2.errorbar(j + 0.12, rr.gain, yerr=[[rr.gain - rr.lo], [rr.hi - rr.gain]], fmt="o", mfc="white", color=ORANGE, ms=5, lw=1.2, capsize=0, label="2005-2009 replication" if j == 0 else None)
a2.axhline(1, color=GREY, lw=0.8, ls="--")
a2.set_xticks(range(4)); a2.set_xticklabels(["1 day", "1 hour", "10 min", "instant"]); a2.set_xlim(-0.5, 3.5); a2.set_ylim(0.96, 1.12)
a2.set_xlabel("Update speed"); a2.set_ylabel("Final / strong ETAS, per M6+ quake")
a2.set_title("New ideas add 2-4%", loc="left")
a2.legend(loc="upper left", frameon=False, handletextpad=0.2, borderaxespad=0.1)
panel_letter(a1, "a", dx=-0.16); panel_letter(a2, "b", dx=-0.27)
fig.savefig("forecast_v2_test.png")
scratch = pathlib.Path(os.environ.get("QUAKE_WORKDIR", ".")).absolute() / ".cache"
found = render_check(fig, final_width_in=7.2, min_pt=7)
findings = {k: v for k, v in found.items() if v}
print("layout check:", f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
saved_dpi = round(Image.open("forecast_v2_test.png").info.get("dpi", (0,))[0], 1) or 400
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")):
    stale.unlink(missing_ok=True)
im = Image.open("forecast_v2_test.png"); im.resize((720, round(im.height * 720 / im.width))).save(scratch / "whole.png")
for letter, box in panel_crops(fig, dpi=saved_dpi).items():
    Image.open("forecast_v2_test.png").crop(box).save(scratch / f"crop_{letter}.png")
plt.close(fig)
print(os.getcwd())

# %% [173] 2026-12-11 13:22 UTC | Load lit-review helpers; find arXiv IDs and verify candidate DOIs
# (helper-library setup for figure styling and paper lookups omitted)

# arXiv IDs for titles we have (rule 8: IDs of known titles), one joined query
r = arxiv_papers(query='ti:"Global earthquake forecasts" OR ti:"flexible and scalable earthquake forecasting" OR ti:"Adaptive smoothing of seismicity in time, space and magnitude"', max_results=20)
for p in r["papers"]:
    print(p["id"], "|", p["title"][:90], "|", [a for a in p["authors"]][:3], "|", p.get("journal_ref"), "|", p.get("doi"))

# Look up DOIs we don't have yet
for ref in ["Helmstetter Werner 2014 Adaptive smoothing of seismicity in time, space, and magnitude for time-dependent earthquake forecasts for California Bulletin of the Seismological Society of America",
            "Page van der Elst Hardebeck Felzer Michael 2016 Three ingredients for improved global aftershock forecasts tectonic region time-dependent catalog incompleteness intersequence variability",
            "Brehmer Kraus Gneiting Herrmann Marzocchi Enhancing the statistical evaluation of earthquake forecasts an application to Italy"]:
    print(crossref_lookup(ref))

# %% [174] 2026-12-11 13:23 UTC | Verify candidate DOIs and look up missing ones (Crossref only)
# (helper-library setup for figure styling and paper lookups omitted)

for ref in ["Helmstetter Werner 2014 Adaptive smoothing of seismicity in time, space, and magnitude for time-dependent earthquake forecasts for California Bulletin of the Seismological Society of America",
            "Page van der Elst Hardebeck Felzer Michael 2016 Three ingredients for improved global aftershock forecasts tectonic region time-dependent catalog incompleteness intersequence variability",
            "Brehmer Kraus Gneiting Herrmann Marzocchi Enhancing the statistical evaluation of earthquake forecasts an application to Italy"]:
    print(crossref_lookup(ref))

dois = ["10.1111/j.1365-246X.2010.04857.x","10.1785/0120090340","10.1038/s41598-023-38033-9",
        "10.48550/arXiv.2410.08226","10.1029/2023GL103909","10.1029/2023EF003777","10.1785/0220180031",
        "10.1140/epjst/e2020-000259-3","10.1785/0220240209","10.1029/2023RG000823","10.5047/eps.2010.12.010",
        "10.1186/s40623-025-02241-6","10.4401/ag-5350","10.1785/0120200026","10.48550/arXiv.2607.26918",
        "10.1785/0220220230","10.1785/0120050067"]
res = verify_dois(dois)
for d in dois:
    v = res[d]
    print(d, "|", v.get("ok"), "|", (v.get("title") or "")[:80], "|", (v.get("authors") or "")[:40] if isinstance(v.get("authors"), str) else (v.get("authors") or [])[:2], "|", v.get("year"), "|", v.get("journal"), "| retr:", v.get("retracted"), v.get("retraction_marks"), "| lifted:", v.get("lifted_marks"), "| other:", v.get("other_notices"), "| err:", v.get("error"))

# %% [175] 2026-12-11 13:27 UTC | Convert published and our gains to common units (factor per quake, nats, bits)
import math, json
ln2 = math.log(2)
rows = []
def add(src, setting, val, unit, note=""):
    if unit == "bits":   nats = val*ln2
    elif unit == "nats": nats = val
    elif unit == "x":    nats = math.log(val)
    rows.append(dict(source=src, setting=setting, factor=round(math.exp(nats),2), nats=round(nats,3), bits=round(nats/ln2,3), note=note))

# Kagan, Bird & Jackson 2010 (bits/event vs spatially varying, time-constant Poisson; retrospective fits, causal intensity)
for lab, v in [("CMT Mw>=5.55 all zones",1.03),("CMT Mw>=5.55 trenches",1.18),("CMT trenches, aftershocks removed",0.997),
               ("PDE m>=5.3 trenches",1.83),("PDE m>=5.0 all zones",1.90),("PDE m>=5.0 trenches",1.99),("PDE m>=4.7 trenches",2.052)]:
    add("Kagan, Bird & Jackson 2010", lab, v, "bits")
# Zhuang 2011 Japan next-day, info gain per event 0.974 (natural log)
add("Zhuang 2011", "Japan next-day M>=4, Sep-Oct 2003", 0.974, "nats")
# Werner 2011 next-day California
add("Werner 2011", "California next-day M>=3.95 (input M>=2)", 6.0, "x")
# Taroni 2018: IG totals over 97 targets vs MPS04_AFTER
for lab, ig in [("ETAS_LM",290.03),("STEP_NG",106.70),("STEP_LG",105.73)]:
    add("Taroni 2018", f"Italy 1-day M>=3.95, {lab} (IG {ig}/97)", ig/97, "nats")
print("check Taroni LLe diff vs IG diff/97:", round((290.03-106.70)/97,3), "vs", round(-12.18-(-14.07),3))

# Helmstetter & Werner 2014: G vs uniform Poisson; divide by 91-day G (6.483) or G_LT 4.6 to approximate gain over a long-term map
HW = {0.04:213.0, 1:47.37, 10:16.69, 91:6.483}
for T,g in HW.items():
    print(f"H&W 2014 ETAS T={T} d: G_vs_uniform={g}, /G(91d)={g/6.483:.1f}, /G_LT(4.6)={g/4.6:.1f}")
print("H&W ensemble over ETAS: 1h", round(216.2/213.0,4), " 1d", round(48.59/47.37,4))
# FERN Table 1 (bits per event, test): differences vs ETAS
fern = {"A":(2.278,2.308,2.395),"B":(2.616,2.573,2.749),"C":(1.395,1.717,1.803)}
for r,(e,f,fp) in fern.items():
    print(f"FERN region {r}: FERN-ETAS {f-e:+.3f} bits (x{2**(f-e):.3f}); FERN+-ETAS {fp-e:+.3f} bits (x{2**(fp-e):.3f})")

# Ours (M6+, 2020-2026 test, over the period map)
for lab, x in [("weekly strong ETAS",2.069),("instant, plain ETAS",11.36),("instant, final model",11.81),
               ("10 min delay, final",8.37),("1 h delay, final",6.03),("1 day delay, final",2.53),
               ("final vs ETAS same updating (instant)",1.039),("blend increment",1.020),("weekly AI correction (last night)",1.057)]:
    add("ours", lab, x, "x")
for r in rows: print(json.dumps(r))

# %% [176] 2026-12-11 13:28 UTC | Verify the remaining DOIs before they enter the review
# (helper-library setup for figure styling and paper lookups omitted)
dois = ["10.1007/s00024-010-0075-3","10.1785/0120130105"]
res = verify_dois(dois, full=True)
for d in dois:
    v = res[d]
    print(d, "|", v.get("ok"), "|", v.get("title"), "|", v.get("authors"), "|", v.get("year"), v.get("issue_year"), "|", v.get("journal"), "| retr:", v.get("retracted"), v.get("retraction_marks"), "| lifted:", v.get("lifted_marks"), "| other:", v.get("other_notices"), "| err:", v.get("error"))
# year shown in the GJI record vs its issue year
v = verify_dois(["10.1111/j.1365-246X.2010.04857.x"], full=True)["10.1111/j.1365-246X.2010.04857.x"]
print("GJI:", v.get("year"), v.get("issue_year"), v.get("volume"), v.get("page"))

# %% [177] 2026-12-11 13:30 UTC | Run the lit-review style pass on the saved review
# (helper-library setup for figure styling and paper lookups omitted)
txt = open("results/sota_comparison_review.md").read()
print(style_pass(txt))
ds = extract_dois(txt); print(len(ds), ds)
print("em dashes:", txt.count("—"), "en dashes:", txt.count("–"))

# %% [178] 2026-12-11 13:45 UTC | Set up the ETAS library and look at the cached per-zone data
import os, sys, json, pickle, time
import numpy as np, pandas as pd
W = os.environ["QUAKE_WORKDIR"]
for p in ["forecast_v2", "etasfast", "slowslip", "aicat"]:
    if p not in sys.path: sys.path.insert(0, p)
g = {}
exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
import engine as eng, score as sc
t0 = time.time()
ZP = pickle.load(open(f"{W}/.cache/forecast_v2/zones_prepared.pkl", "rb"))
print(type(ZP), len(ZP), round(time.time()-t0,1), "s")
k0 = list(ZP)[0] if isinstance(ZP, dict) else 0
zd0 = ZP[k0]
print(k0, sorted(zd0.keys()) if isinstance(zd0, dict) else type(zd0))
RP = pickle.load(open(f"{W}/.cache/forecast_v2/records_plain.pkl", "rb"))
print(type(RP), len(RP)); r0 = RP[0] if isinstance(RP, list) else RP[list(RP)[0]]
print(sorted(r0.keys()), {w: sorted(v.keys()) for w, v in r0["win"].items()}["fit"])
print(json.load(open(f"{W}/.cache/forecast_v2/chosen_v2.json")))

# %% [179] 2026-12-11 13:45 UTC | Inspect the structure of the cached per-zone data
print(list(ZP.keys()))
for k, v in ZP.items():
    print(k, type(v), (len(v) if hasattr(v, "__len__") else v) if not isinstance(v, dict) else list(v)[:3])
z0 = list(ZP["ZD"].keys())[0]
zd0 = ZP["ZD"][z0]
print(type(zd0), sorted(zd0.keys()) if isinstance(zd0, dict) else None)
print(list(RP.keys()))
v = RP[list(RP.keys())[0]]
print(type(v), len(v)); r0 = v[0]; print(type(r0), sorted(r0.keys()) if isinstance(r0, dict) else None)
print(sorted(r0["win"]["fit"].keys()))

# %% [180] 2026-12-11 13:50 UTC | Build the ceiling dataset: ETAS controls and M5+ targets with catalog features, 2005-2019, 1-hour delay
import importlib, time, os, sys, json, pickle
import numpy as np, pandas as pd
sys.path.insert(0, "forecast_v3")
import ceiling as cg; importlib.reload(cg)
W = os.environ["QUAKE_WORKDIR"]
OUT = f"{W}/.cache/forecast_v3/ceiling"; os.makedirs(OUT, exist_ok=True)
ZN = list(ZP["ZD"].keys())
T1, T2, DELAY = sc.B_REP, sc.B_TEST, 1.0 / 24.0
print("maps structure:", type(ZP["MAPS"][ZN[0]]), list(ZP["MAPS"][ZN[0]].keys()))

# expected counts per zone to set the control density
t0 = time.time(); EX, LAM = {}, {}
for z in ZN:
    EX[z] = cg.zone_extras(g, z)
    wb, Lbg, E = cg.expected_parts(g, ZP["ZD"][z], EX[z], T1, T2, DELAY)
    LAM[z] = Lbg + E.sum()
tot = sum(LAM.values()); R_CTRL = 150000.0 / tot
print(f"expected M>=mc quakes 2005-2019 (1 h delay): {tot:.0f}; controls per expected quake r = {R_CTRL:.3f}; {time.time()-t0:.0f} s")

# %% [181] 2026-12-11 13:50 UTC | Sample ETAS controls, collect targets, compute all features per zone and save
t0 = time.time()
SLAB = cg.Slab(f"{W}/.cache/global/slab2/x/Slab2Distribute_Mar2018")
CATS = {z: cg.raw_catalog(g, z) for z in ZN}
GA = cg.GlobalActivity(list(CATS.values()))
print(f"slab + catalogs loaded {time.time()-t0:.0f} s")

def build_zone(zi, z, delay, T1, T2, r, seed):
    zd, ex, cat = ZP["ZD"][z], EX[z], CATS[z]
    rng = np.random.default_rng(seed)
    ct, cla, clo, Lam = cg.sample_controls(g, zd, ex, T1, T2, delay, r, rng)
    sel = (zd["t"] >= T1) & (zd["t"] < T2) & (zd["m"] >= 4.95)
    qt = np.concatenate([zd["t"][sel], ct]); qla = np.concatenate([zd["la"][sel], cla]); qlo = np.concatenate([zd["lo"][sel], clo])
    is_t = np.r_[np.ones(int(sel.sum()), bool), np.zeros(ct.size, bool)]
    mag = np.r_[zd["m"][sel], np.full(ct.size, np.nan)]
    F = cg.tidy(cg.catalog_features(qt, qla, qlo, delay, cat))
    trig = cg.trig_at(g, zd, qt, qla, qlo, delay)
    mu = g["bg_density"](ex["bm"], qla, qlo)
    F["log10_lamE"] = np.log10(mu + trig); F["bshare"] = mu / (mu + trig); F["log10_mu"] = np.log10(mu)
    lon_real = ((qlo + zd["L0"] + 180) % 360) - 180
    F["slab_depth"], F["slab_dip"], F["dist_trench"] = SLAB(qla, lon_real)
    for k, v in GA(qt, delay).items(): F[k] = v
    F["zone"] = zi
    F["t"] = qt; F["la"] = qla; F["lo"] = qlo; F["is_target"] = is_t; F["mag"] = mag
    F["Pt5"] = np.exp(-zd["beta"] * (5.0 - zd["mc"])); F["Pt6"] = np.exp(-zd["beta"] * (6.0 - zd["mc"]))
    F["Lam_over_n"] = Lam / max(ct.size, 1)
    return F, Lam, ct.size

parts = []
for zi, z in enumerate(ZN):
    F, Lam, nc = build_zone(zi, z, DELAY, T1, T2, R_CTRL, 1000 + zi)
    parts.append(F)
D = pd.concat(parts, ignore_index=True)
D.to_parquet(f"{OUT}/ceiling_2005_2019_delay1h.parquet")
nt = int(D.is_target.sum()); n6 = int((D.mag >= 5.95).sum())
print(f"rows {len(D)}: controls {len(D)-nt}, M5+ targets {nt}, M6+ targets {n6}; {time.time()-t0:.0f} s")
print("features:", [c for c in D.columns if c not in ("t","la","lo","is_target","mag","Pt5","Pt6","Lam_over_n")].__len__())

# %% [182] 2026-12-11 13:50 UTC | Sample ETAS controls, collect targets, compute all features per zone and save
t0 = time.time()
SLAB = cg.Slab(f"{W}/.cache/global/slab2/x/Slab2Distribute_Mar2018/Slab2_TXT")
CATS = {z: cg.raw_catalog(g, z) for z in ZN}
GA = cg.GlobalActivity(list(CATS.values()))
print(f"slab + catalogs loaded {time.time()-t0:.0f} s")
parts, NC = [], {}
for zi, z in enumerate(ZN):
    F, Lam, nc = build_zone(zi, z, DELAY, T1, T2, R_CTRL, 1000 + zi)
    parts.append(F); NC[z] = (Lam, nc)
D = pd.concat(parts, ignore_index=True)
D.to_parquet(f"{OUT}/ceiling_2005_2019_delay1h.parquet")
nt = int(D.is_target.sum()); n6 = int((D.mag >= 5.95).sum())
print(f"rows {len(D)}: controls {len(D)-nt}, M5+ targets {nt}, M6+ targets {n6}; {time.time()-t0:.0f} s")

# %% [183] 2026-12-11 13:51 UTC | Sample ETAS controls, collect targets, compute all features per zone and save
def build_zone(zi, z, delay, T1, T2, r, seed):
    zd, ex, cat = ZP["ZD"][z], EX[z], CATS[z]
    rng = np.random.default_rng(seed)
    ct, cla, clo, Lam = cg.sample_controls(g, zd, ex, T1, T2, delay, r, rng)
    sel = (zd["t"] >= T1) & (zd["t"] < T2) & (zd["m"] >= 4.95)
    qt = np.concatenate([zd["t"][sel], ct]); qla = np.concatenate([zd["la"][sel], cla]); qlo = np.concatenate([zd["lo"][sel], clo])
    is_t = np.r_[np.ones(int(sel.sum()), bool), np.zeros(ct.size, bool)]
    mag = np.r_[zd["m"][sel], np.full(ct.size, np.nan)]
    F = cg.tidy(cg.catalog_features(qt, qla, qlo, delay, cat))
    trig = cg.trig_at(g, zd, qt, qla, qlo, delay)
    mu = g["bg_density"](ex["bm"], qla, qlo)
    F["log10_lamE"] = np.log10(mu + trig); F["bshare"] = mu / (mu + trig); F["log10_mu"] = np.log10(mu)
    lon_real = ((qlo + zd["L0"] + 180) % 360) - 180
    F["slab_depth"], F["slab_dip"], F["dist_trench"] = SLAB(qla, lon_real)
    for k, v in GA(qt, delay).items(): F[k] = v
    F["zone"] = zi
    F["t"] = qt; F["la"] = qla; F["lo"] = qlo; F["is_target"] = is_t; F["mag"] = mag
    F["Pt5"] = np.exp(-zd["beta"] * (5.0 - zd["mc"])); F["Pt6"] = np.exp(-zd["beta"] * (6.0 - zd["mc"]))
    F["Lam_over_n"] = Lam / max(ct.size, 1)
    return F, Lam, ct.size

t0 = time.time(); parts, NC = [], {}
for zi, z in enumerate(ZN):
    F, Lam, nc = build_zone(zi, z, DELAY, T1, T2, R_CTRL, 1000 + zi)
    parts.append(F); NC[z] = (Lam, nc)
D = pd.concat(parts, ignore_index=True)
D.to_parquet(f"{OUT}/ceiling_2005_2019_delay1h.parquet")
nt = int(D.is_target.sum()); n6 = int((D.mag >= 5.95).sum())
print(f"rows {len(D)}: controls {len(D)-nt}, M5+ targets {nt}, M6+ targets {n6}; {time.time()-t0:.0f} s")

# %% [184] 2026-12-11 13:52 UTC | Fix infinite log values, save the dataset, and check controls against ETAS expected counts
D["log10_mu"] = np.log10(np.maximum(10 ** D["log10_mu"].astype(float), 1e-14))
print("non-finite per column:", {c: int((~np.isfinite(D[c].astype(float))).sum()) for c in D.columns if D[c].dtype != bool and (~np.isfinite(D[c].astype(float))).sum() > 0 and c not in ("mag",)})
D.to_pickle(f"{OUT}/ceiling_2005_2019_delay1h.pkl")
nt = int(D.is_target.sum()); n6 = int((D.mag >= 5.95).sum())
print(f"rows {len(D)}: controls {len(D)-nt}, M5+ targets {nt}, M6+ targets {n6}")
# check 1: controls per year x expected-per-control vs analytic expected counts per year (3 busy zones and total)
yrs = np.arange(2005, 2020)
tb = np.array([g["tday"](f"{y}-01-01") for y in yrs] + [g["tday"]("2020-01-01")])
tot_c, tot_a, tot_o = np.zeros(len(yrs)), np.zeros(len(yrs)), np.zeros(len(yrs))
for zi, z in enumerate(ZN):
    Dz = D[(D.zone == zi) & (~D.is_target)]
    hc = np.histogram(Dz.t, tb)[0] * Dz.Lam_over_n.iloc[0] if len(Dz) else np.zeros(len(yrs))
    ha = np.array([sum(cg.expected_parts(g, ZP["ZD"][z], EX[z], tb[i], tb[i+1], DELAY)[1:2]) + cg.expected_parts(g, ZP["ZD"][z], EX[z], tb[i], tb[i+1], DELAY)[2].sum() for i in range(len(yrs))])
    zd = ZP["ZD"][z]; ho = np.histogram(zd["t"], tb)[0]
    tot_c += hc; tot_a += ha; tot_o += ho
print("year  controls/r  analytic  observed (M>=mc, all zones)")
for i, y in enumerate(yrs):
    print(y, f"{tot_c[i]:9.0f} {tot_a[i]:9.0f} {tot_o[i]:9.0f}")

# %% [185] 2026-12-11 13:52 UTC | Split ETAS's 2010-2019 M6+ targets into sequence and background quakes at 1-hour and instant updating
rows = []
for zi, z in enumerate(ZN):
    zd, ex = ZP["ZD"][z], EX[z]
    sel = (zd["t"] >= sc.B_FIT) & (zd["t"] < sc.B_TEST) & (zd["m"] >= 5.95)
    if not sel.any(): continue
    qt, qla, qlo = zd["t"][sel], zd["la"][sel], zd["lo"][sel]
    mu = g["bg_density"](ex["bm"], qla, qlo)
    smap, cref = ZP["MAPS"][z]["fit"]
    lam_map = cref * g["bg_density"](smap, qla, qlo)
    for dname, dl in (("1h", 1.0 / 24.0), ("instant", 0.0)):
        trig = cg.trig_at(g, zd, qt, qla, qlo, dl)
        for i in range(qt.size):
            rows.append(dict(zone=z, delay=dname, t=qt[i], m=zd["m"][sel][i], mu=mu[i], trig=trig[i], lam_map=lam_map[i]))
S = pd.DataFrame(rows)
S["bshare"] = S.mu / (S.mu + S.trig)
S["ln_etas_over_map"] = np.log((S.mu + S.trig) / S.lam_map)
S["group"] = np.where(S.bshare >= 0.5, "background-like", "sequence")
S.to_pickle(f"{OUT}/split_2010_2019_m6.pkl")
for dname in ("1h", "instant"):
    s = S[S.delay == dname]
    print(f"\n{dname}: {len(s)} M6+ targets 2010-2019; bshare quartiles {np.round(np.quantile(s.bshare, [0.25, 0.5, 0.75]), 3)}")
    for gname, gg in s.groupby("group"):
        print(f"  {gname:16s} n={len(gg):4d} ({len(gg)/len(s):.0%})  mean ln(ETAS/map) at targets = {gg.ln_etas_over_map.mean():+.2f} (x{np.exp(gg.ln_etas_over_map.mean()):.2f})")
f_b = (S[S.delay == "1h"].group == "background-like").mean()
print("\nGain per background-like quake needed for 5x overall (1 h), if sequence quakes gain Gs:")
for Gs in (1.0, 1.5, 3.0, 5.0):
    print(f"  Gs={Gs}: background-like quakes need x{np.exp((np.log(5) - (1 - f_b) * np.log(Gs)) / f_b):.1f}")

# %% [186] 2026-12-11 13:52 UTC | Time one small cross-validated fit of the catalog correction
import ceilfit as cf; importlib.reload(cf)
D = cf.add_folds(D, T1, T2)
print("features:", len(cf.feature_cols(D)))
P1 = dict(learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1.0)
t0 = time.time()
cv = cf.cross_validate(D, 5.0, P1)
print(cv.round(2)); print(f"CV gain per M6+ quake over ETAS: x{np.exp(cv.score.sum()/cv.n6.sum()):.3f}; {time.time()-t0:.0f} s")

# %% [187] 2026-12-11 13:54 UTC | Ceiling sweep: cross-validated and in-sample gains over ETAS by model capacity, plus feature ablations
import itertools
FC = cf.feature_cols(D)
CAP = {"C1 small": dict(learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1.0),
       "C2 medium": dict(learning_rate=0.05, max_iter=400, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0),
       "C3 large": dict(learning_rate=0.05, max_iter=800, max_leaf_nodes=63, min_samples_leaf=20, l2_regularization=0.5),
       "C4 memorizer": dict(learning_rate=0.1, max_iter=1500, max_leaf_nodes=255, min_samples_leaf=2, l2_regularization=0.0)}
res = []
# alpha only (constant correction), cross-validated and in-sample
def alpha_only(tr, te):
    a = cf.alpha_for(np.zeros(len(tr)), tr); return cf.score6(np.zeros(len(te)), te, a)
s_cv = sum(alpha_only(D[D.fold != k], D[D.fold == k])[0] for k in range(5)); s_in, n_in = alpha_only(D, D)[:2]
res.append(dict(model="constant only", cv=np.exp(s_cv / n_in), insample=np.exp(s_in / n_in)))
print(res[-1], flush=True)
for name, P in CAP.items():
    t0 = time.time()
    cvg = np.nan
    if name != "C4 memorizer":
        cv = cf.cross_validate(D, 5.0, P); cvg = np.exp(cv.score.sum() / cv.n6.sum())
    m, K = cf.fit(cf.rows_for(D, 5.0), 5.0, P); f = cf.f_of(m, K, D); a = cf.alpha_for(f, D)
    s, n, lift, comp = cf.score6(f, D, a)
    res.append(dict(model=name, cv=cvg, insample=np.exp(s / n)))
    print(res[-1], f"{time.time()-t0:.0f} s", flush=True)
pd.DataFrame(res).to_csv(f"{OUT}/ceiling_capacity.csv", index=False)

# ablations at C1: which feature groups carry the held-out gain
GROUPS = {"ETAS internals": ["log10_lamE", "bshare", "log10_mu"],
          "recent nearby quakes": [c for c in FC if c.startswith(("log1p_n_", "mmax_", "log10_days_", "log10_dist_", "log10_mom_"))],
          "long-term local": ["mean_exc_r150", "mean_dep_r75", "slab_depth", "slab_dip", "dist_trench", "zone"],
          "global activity": [c for c in FC if c.startswith("log1p_global")]}
abl = []
for gname, cols in GROUPS.items():
    keep = cols + (["zone"] if "zone" not in cols else [])
    Dg = D[keep + [c for c in cf.META if c in D.columns]]
    cv = cf.cross_validate(Dg, 5.0, CAP["C1 small"])
    abl.append(dict(only=gname, n_features=len(cols), cv=np.exp(cv.score.sum() / cv.n6.sum())))
    print(abl[-1], flush=True)
pd.DataFrame(abl).to_csv(f"{OUT}/ceiling_ablation.csv", index=False)

# %% [188] 2026-12-11 13:56 UTC | Check that the zone-assignment code reproduces the study's zone catalogs from the M4.5+ download
import os, sys, json, glob
import numpy as np, pandas as pd
sys.path.insert(0, "forecast_v3")
import comcat as cc
W = os.environ["QUAKE_WORKDIR"]; G = f"{W}/.cache/global"
zones = json.load(open(f"{G}/zones/zones.json"))
safe = lambda z: z.replace("/", "-").replace("\\", "_").replace("#", "_")
df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{G}/comcat_m45/*.csv"))], ignore_index=True)
print("downloaded rows", len(df), "types:", df["type"].value_counts().to_dict())
A = cc.assign_to_zones(df, zones)
mism = []
for z in zones:
    old = set(pd.read_csv(f"{G}/zones/cat_{safe(z)}.csv").id); new = set(A[z].id)
    if old != new: mism.append((z, len(old), len(new), len(old - new), len(new - old)))
print("zones with differences:", len(mism)); print(mism[:10])

# %% [189] 2026-12-11 13:56 UTC | Download ComCat M4.0+ quakes 1973-2026 (same site as before) for the smaller-quake and hindcast steps
import os, sys, time
import pandas as pd
sys.path.insert(0, "forecast_v3")
import comcat as cc
W = os.environ["QUAKE_WORKDIR"]
OUTD = f"{W}/.cache/forecast_v3/comcat_m40"; os.makedirs(OUTD, exist_ok=True)
t0 = time.time(); n_tot = 0; log = []
for y0, y1, per in ((1973, 2000, 2), (2000, 2027, 4)):
    for a, b in cc.periods(y0, y1, per):
        path = f"{OUTD}/{a[:10]}_{b[:10]}.csv"
        try:
            n = cc.fetch_csv(a, b, 4.0, path)
        except ValueError:      # over the row limit: split in two
            mid = (pd.Timestamp(a) + (pd.Timestamp(b) - pd.Timestamp(a)) / 2).strftime("%Y-%m-%dT%H:%M:%S")
            n = cc.fetch_csv(a, mid, 4.0, f"{OUTD}/{a[:10]}_{mid[:10]}a.csv") + cc.fetch_csv(mid, b, 4.0, f"{OUTD}/{mid[:10]}_{b[:10]}b.csv")
        n_tot += n; log.append((a, b, n))
        if n >= 19000: print("near limit:", a, b, n, flush=True)
print(f"{len(log)} queries, {n_tot} rows, {time.time()-t0:.0f} s")
pd.DataFrame(log, columns=["start", "end", "rows"]).to_csv(f"{OUTD}/_queries.csv", index=False)

# %% [190] 2026-12-11 13:59 UTC | Assign the M4.0+ download to the 57 zones and estimate completeness by zone and decade
import os, sys, json, glob, pickle
import numpy as np, pandas as pd
sys.path.insert(0, "forecast_v3")
import comcat as cc
W = os.environ["QUAKE_WORKDIR"]; G = f"{W}/.cache/global"; OUTD = f"{W}/.cache/forecast_v3/comcat_m40"
zones = json.load(open(f"{G}/zones/zones.json"))
zt = pd.read_csv(f"{G}/zones/zone_table.csv").set_index("zone")
df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUTD}/*.csv")) if not f.endswith("_queries.csv")], ignore_index=True)
df = df.drop_duplicates("id")
print("rows", len(df), "years", df.time.str[:4].min(), "-", df.time.str[:4].max())
A = cc.assign_to_zones(df, zones)
D0 = pd.Timestamp("1990-01-01")
rows = []
for z, sub in A.items():
    sub = sub.copy(); sub["time"] = pd.to_datetime(sub.time).dt.tz_localize(None); sub["magnitude"] = np.round(sub.magnitude, 1)
    sub["t"] = (sub.time - D0) / pd.Timedelta(days=1)
    A[z] = sub.sort_values("t").reset_index(drop=True)
    for dec in (1973, 1980, 1990, 2000, 2010, 2020):
        s = sub[(sub.time.dt.year >= dec) & (sub.time.dt.year < dec + (7 if dec == 1973 else 10))]
        if len(s) < 30: rows.append(dict(zone=z, decade=dec, n=len(s), mc_maxc=np.nan)); continue
        h = s.magnitude.round(1).value_counts().sort_index()
        rows.append(dict(zone=z, decade=dec, n=len(s), mc_maxc=float(h.idxmax()) + 0.2))   # max curvature + 0.2
C = pd.DataFrame(rows)
pickle.dump(A, open(f"{OUTD}/../zone_m40.pkl", "wb"))
C.to_csv(f"{OUTD}/../completeness_by_decade.csv", index=False)
piv = C.pivot(index="zone", columns="decade", values="mc_maxc")
print("zones by completeness estimate (max curvature + 0.2), per decade:")
print(piv.apply(lambda col: col.value_counts().sort_index().to_dict()))
n_sub = sum(int(((a.magnitude < zt.loc[z, "mc"] - 0.05) & (a.magnitude >= 3.95)).sum()) for z, a in A.items())
n_pre = sum(int(((a.t < 0) & (a.magnitude >= 4.45)).sum()) for z, a in A.items())
print(f"quakes below each zone's completeness (M4.0+): {n_sub}; pre-1990 M4.5+ quakes: {n_pre}")

# %% [191] 2026-12-11 14:00 UTC | Refit strong ETAS on 2000-2009 for every zone (the baseline for steps 3 to 5)
import os, sys, json, pickle, time
import numpy as np, pandas as pd
W = os.environ["QUAKE_WORKDIR"]
for p in ["forecast_v3", "forecast_v2", "etasfast", "slowslip", "aicat"]:
    if p not in sys.path: sys.path.insert(0, p)
g = {}; exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
import etasfast as ef
import variants as vr
ZN = g["ZN"]; t0 = time.time(); FITS0 = {}
for z in ZN:
    FITS0[z] = vr.fit_2000_2009(g, ef, z)
out = f"{W}/.cache/forecast_v3/fits_2000_2009.pkl"
pickle.dump(FITS0, open(out, "wb"))
full = {z: json.load(open(f"{g['FITS']}/parameters_{g['safe'](z)}_freebg_full.json"))["final_parameters"] for z in ZN}
d = pd.DataFrame({k: [FITS0[z]["theta"][k] - full[z][k] for z in ZN] for k in ("log10_k0", "a", "log10_c", "omega", "log10_tau", "log10_d", "gamma", "rho")}, index=ZN)
print(f"{len(ZN)} zones refitted in {time.time()-t0:.0f} s; median change from the 2000-2019 fit:")
print(d.median().round(3).to_dict())
print("iterations:", pd.Series([FITS0[z]["n_iter"] for z in ZN]).describe()[["min", "50%", "max"]].to_dict())

# %% [192] 2026-12-11 14:01 UTC | Steps 3-5: fit smaller-quake triggers, magnitude-dependent Omori and tectonic background on 2000-2009
import os, sys, json, pickle, time
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
W = os.environ["QUAKE_WORKDIR"]
for p in ["forecast_v3", "forecast_v2", "etasfast", "slowslip", "aicat"]:
    if p not in sys.path: sys.path.insert(0, p)
g = {}; exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
import variants as vr, steps345 as s5, ceiling as cg, engine as eng
ZN = g["ZN"]; V3 = f"{W}/.cache/forecast_v3"
FITS0 = pickle.load(open(f"{V3}/fits_2000_2009.pkl", "rb")); A = pickle.load(open(f"{V3}/zone_m40.pkl", "rb"))
t0 = time.time(); ZM = {}
for z in ZN:
    f = FITS0[z]; mc = f["mc"]; ids = set(g["zone_events"](z).id)
    a = A[z]; a = a[(a.magnitude < mc - 0.05) & (a.magnitude >= 3.95) & (a.t >= 0) & (~a.id.isin(ids))]
    sub = dict(t=a.t.to_numpy(), la=a.latitude.to_numpy(), lo=a.longitude.to_numpy(), m=a.magnitude.to_numpy())
    ZM[z] = vr.ZoneModel(g, z, f["theta"], f["bg_la"], f["bg_lo"], f["pbg"] / f["T"], f["bw_sq"], mc, g["BETA"][z], sub=sub)
print(f"zone models {time.time()-t0:.0f} s; sub-completeness parents from 1990: {sum(len(ZM[z].sub['t']) for z in ZN if ZM[z].sub is not None)}", flush=True)

# ---------- fitting data (2000-2009, instant, all M >= mc) ----------
t0 = time.time(); P = {}
for z in ZN:
    zm = ZM[z]; qt, qla, qlo = s5.fit_targets(zm)
    P[z] = dict(mu=zm.mu(qla, qlo), tm=zm.trig(qt, qla, qlo, 0.0), ts=zm.trig(qt, qla, qlo, 0.0, which="sub"),
                bgL=zm.bg_day * (s5.FIT2 - s5.FIT1), cm=zm.comp_window(s5.FIT1, s5.FIT2, 0.0), cs=zm.comp_window(s5.FIT1, s5.FIT2, 0.0, which="sub"),
                qt=qt, qla=qla, qlo=qlo)
nobs = sum(len(P[z]["mu"]) for z in ZN); nexp = sum(P[z]["bgL"] + P[z]["cm"] for z in ZN)
print(f"fit data {time.time()-t0:.0f} s: {nobs} quakes 2000-2009, baseline expects {nexp:.0f}", flush=True)

# ---------- step 3 ----------
F3 = s5.fit_sub(list(P.values()))
print("step 3 fit:", F3, flush=True)

# ---------- step 4: grid over w1, kappa refitted at each ----------
t0 = time.time(); grid = np.round(np.arange(-0.10, 0.161, 0.04), 3); ll4 = {}
for w1 in grid:
    Pw = [dict(mu=P[z]["mu"], tm=ZM[z].trig(P[z]["qt"], P[z]["qla"], P[z]["qlo"], 0.0, w1=w1), bgL=P[z]["bgL"],
               cm=ZM[z].comp_window(s5.FIT1, s5.FIT2, 0.0, w1=w1)) for z in ZN]
    ll4[w1] = s5.best_kappa(Pw)
    print(f"  w1={w1:+.3f}: kappa={ll4[w1][0]:.3f} loglik={ll4[w1][1]:.1f}  ({time.time()-t0:.0f} s)", flush=True)
w_best = max(ll4, key=lambda k: ll4[k][1])
# refine with a parabola through the best grid point and its neighbours
i = list(grid).index(w_best)
if 0 < i < len(grid) - 1:
    x3 = grid[i-1:i+2]; y3 = np.array([ll4[x][1] for x in x3]); cpar = np.polyfit(x3, y3, 2)
    w_ref = float(np.clip(-cpar[1] / (2 * cpar[0]), x3[0], x3[2])) if cpar[0] < 0 else float(w_best)
else:
    w_ref = float(w_best)
Pw = [dict(mu=P[z]["mu"], tm=ZM[z].trig(P[z]["qt"], P[z]["qla"], P[z]["qlo"], 0.0, w1=w_ref), bgL=P[z]["bgL"],
           cm=ZM[z].comp_window(s5.FIT1, s5.FIT2, 0.0, w1=w_ref)) for z in ZN]
k_ref, ll_ref = s5.best_kappa(Pw)
F4 = dict(w1=w_ref, kappa=k_ref, dll=ll_ref - ll4[0.0][1] if 0.0 in ll4 else np.nan, ll0_kappa=ll4.get(0.0, (np.nan,))[0])
print("step 4 fit:", F4, flush=True)

# ---------- step 5: tectonic covariates ----------
SLAB = cg.Slab(f"{W}/.cache/global/slab2/x/Slab2Distribute_Mar2018/Slab2_TXT")
def covariates(z, la, lo):
    zm = ZM[z]; a = A[z]; old = a[(a.t < s5.FIT2)]
    lon_real = ((lo + zm.L0 + 180) % 360) - 180
    dep, dip, dist = SLAB(la, lon_real)
    has = np.isfinite(dep).astype(float)
    xyz_q = eng._xyz(la, lo); 
    o45 = old[old.magnitude >= 4.45]; o6 = old[old.magnitude >= 5.95]
    n45 = np.zeros(len(la)); mom6 = np.zeros(len(la))
    if len(o45):
        tr = cKDTree(eng._xyz(o45.latitude.to_numpy(), o45.longitude.to_numpy()))
        n45 = np.array([len(x) for x in tr.query_ball_point(xyz_q, 2 * np.sin(50.0 / (2 * 6371.0)))], float)
    if len(o6):
        tr6 = cKDTree(eng._xyz(o6.latitude.to_numpy(), o6.longitude.to_numpy())); mo = 10 ** (1.5 * (o6.magnitude.to_numpy() - 6.0))
        mom6 = np.array([mo[x].sum() for x in tr6.query_ball_point(xyz_q, 2 * np.sin(100.0 / (2 * 6371.0)))])
    return np.column_stack([has, np.nan_to_num(dep) / 100.0, np.nan_to_num(dip) / 45.0, np.log10(dist + 10.0) / 3.0,
                            np.log10(1.0 + n45) / 3.0, np.log10(1.0 + mom6) / 3.0])
COV = ["slab_present", "slab_depth/100", "slab_dip/45", "log10(dist_trench+10)/3", "log10(1+n45_50km_1973_2009)/3", "log10(1+M6_moment_100km)/3"]
rng = np.random.default_rng(5); P5 = []; BGD = {}
for z in ZN:
    bla, blo = s5.bg_draws(ZM[z], rng); BGD[z] = (bla, blo)
    P5.append(dict(mu=P[z]["mu"], trig=P[z]["tm"], Z=covariates(z, P[z]["qla"], P[z]["qlo"]), Zb=covariates(z, bla, blo)))
F5 = s5.fit_bg(P5, len(COV))
print("step 5 fit:", dict(zip(COV, np.round(F5["theta"], 3))), "dll", round(F5["dll"], 1), flush=True)
pickle.dump(dict(F3=F3, F4=F4, ll4=ll4, F5=F5, COV=COV), open(f"{V3}/steps345_fits.pkl", "wb"))

# ---------- evaluation on 2010-2019: M6+, 1-hour delay, per week ----------
t0 = time.time(); DL = 1.0 / 24.0; wk = s5.weeks(); rows = []
for z in ZN:
    zm = ZM[z]; qt, qla, qlo = s5.eval_targets(zm)
    Pt6 = np.exp(-zm.beta * (6.0 - zm.mc))
    widx = np.floor((qt - s5.EV1) / 7.0).astype(int)
    mu = zm.mu(qla, qlo); tm0 = zm.trig(qt, qla, qlo, DL); tsub = zm.trig(qt, qla, qlo, DL, which="sub"); tm4 = zm.trig(qt, qla, qlo, DL, w1=F4["w1"])
    Zt = covariates(z, qla, qlo); bla, blo = BGD[z]; Zb = covariates(z, bla, blo)
    mu5 = mu * np.exp(Zt @ F5["theta"]) / np.exp(Zb @ F5["theta"]).mean()
    cb = zm.bg_day * 7.0 + zm.comp_weeks(wk, DL); cs_ = zm.comp_weeks(wk, DL, which="sub"); c4 = zm.bg_day * 7.0 + F4["kappa"] * zm.comp_weeks(wk, DL, w1=F4["w1"])
    lb = mu + tm0
    lam = {"step3": mu + F3["kappa"] * (tm0 + F3["s"] * tsub), "step4": mu + F4["kappa"] * tm4, "step5": mu5 + tm0}
    comp = {"step3": zm.bg_day * 7.0 + F3["kappa"] * (cb - zm.bg_day * 7.0 + F3["s"] * cs_), "step4": c4, "step5": cb}
    for v in lam:
        d = np.bincount(widx, weights=np.log(lam[v] / lb), minlength=wk.size) - Pt6 * (comp[v] - cb)
        rows.append(dict(zone=z, variant=v, d=d, n=np.bincount(widx, minlength=wk.size).astype(float)))
print(f"evaluation {time.time()-t0:.0f} s", flush=True)
import evaluate as evl
res = []
for v in ("step3", "step4", "step5"):
    dsum = sum(r["d"] for r in rows if r["variant"] == v); nsum = sum(r["n"] for r in rows if r["variant"] == v)
    gpq, ci = evl.block_ci(dsum, nsum)
    res.append(dict(variant=v, gain=gpq, lo=ci[0], hi=ci[1], n6=int(nsum.sum())))
R = pd.DataFrame(res); print(R.round(4))
R.to_csv(f"{V3}/steps345_dev_results.csv", index=False); pickle.dump(rows, open(f"{V3}/steps345_dev_weekly.pkl", "wb"))

# %% [193] 2026-12-11 14:04 UTC | Feature-group ablations and a smaller model, held-out, for the ceiling report
cap = pd.DataFrame([dict(model="constant only", cv=1.0181030223560739, insample=1.0209605072370538),
                    dict(model="C1 small", cv=1.1933854106154191, insample=1.4288155866493308),
                    dict(model="C2 medium", cv=1.172690443006705, insample=2.131520825045547),
                    dict(model="C3 large", cv=1.05151492853975, insample=6.269605697388616)])
t0 = time.time()
P0 = dict(learning_rate=0.05, max_iter=100, max_leaf_nodes=7, min_samples_leaf=300, l2_regularization=1.0)
cv0 = cf.cross_validate(D, 5.0, P0); m0, K0 = cf.fit(cf.rows_for(D, 5.0), 5.0, P0); f0 = cf.f_of(m0, K0, D); s0 = cf.score6(f0, D, cf.alpha_for(f0, D))
cap = pd.concat([cap.iloc[:1], pd.DataFrame([dict(model="C0 tiny", cv=np.exp(cv0.score.sum() / cv0.n6.sum()), insample=np.exp(s0[0] / s0[1]))]), cap.iloc[1:]], ignore_index=True)
cap.to_csv(f"{OUT}/ceiling_capacity.csv", index=False); print(cap.round(3), f"{time.time()-t0:.0f} s", flush=True)
FC = cf.feature_cols(D)
GROUPS = {"ETAS internals": ["log10_lamE", "bshare", "log10_mu"],
          "recent nearby quakes": [c for c in FC if c.startswith(("log1p_n_", "mmax_", "log10_days_", "log10_dist_", "log10_mom_"))],
          "long-term local": ["mean_exc_r150", "mean_dep_r75", "slab_depth", "slab_dip", "dist_trench"],
          "global activity": [c for c in FC if c.startswith("log1p_global")]}
abl = []
for gname, cols in GROUPS.items():
    Dg = D[cols + ["zone"] + [c for c in cf.META if c in D.columns]]
    cv = cf.cross_validate(Dg, 5.0, CAP["C1 small"])
    abl.append(dict(only=gname, n_features=len(cols), cv=np.exp(cv.score.sum() / cv.n6.sum())))
    print(abl[-1], f"{time.time()-t0:.0f} s", flush=True)
pd.DataFrame(abl).to_csv(f"{OUT}/ceiling_ablation.csv", index=False)

# %% [194] 2026-12-11 14:06 UTC | Check catalog completeness in 1992-1999 against each zone's completeness level
import os, pickle, json
import numpy as np, pandas as pd
W = os.environ["QUAKE_WORKDIR"]; G = f"{W}/.cache/global"; V3 = f"{W}/.cache/forecast_v3"
A = pickle.load(open(f"{V3}/zone_m40.pkl", "rb")); zt = pd.read_csv(f"{G}/zones/zone_table.csv").set_index("zone")
D0 = pd.Timestamp("1990-01-01"); td = lambda s: (pd.Timestamp(s) - D0) / pd.Timedelta(days=1)
rows = []
for z, a in A.items():
    mc = zt.loc[z, "mc"]
    for lab, (t1, t2) in {"1992-1999": (td("1992-01-01"), td("2000-01-01")), "2000-2019": (td("2000-01-01"), td("2020-01-01")), "2020-2026": (td("2020-01-03"), td("2026-12-04"))}.items():
        s = a[(a.t >= t1) & (a.t < t2)]; yrs = (t2 - t1) / 365.25
        m = s.magnitude.round(1)
        rows.append(dict(zone=z, period=lab, mc=mc, rate_mc=(m >= mc - 0.05).sum() / yrs, rate_m6=(m >= 5.95).sum() / yrs,
                         mc_maxc=(m.value_counts().idxmax() + 0.2) if len(m) > 30 else np.nan))
C = pd.DataFrame(rows); C.to_csv(f"{V3}/completeness_test_periods.csv", index=False)
piv = C.pivot(index="zone", columns="period", values="rate_mc")
ratio = (piv["1992-1999"] / piv["2000-2019"]).describe()
print("M>=mc yearly rate, 1992-1999 over 2000-2019, across zones:", ratio.round(2).to_dict())
p6 = C.pivot(index="zone", columns="period", values="rate_m6").sum()
print("M6+ per year summed over zones:", p6.round(1).to_dict())
mm = C.pivot(index="zone", columns="period", values="mc_maxc")
print("zones whose 1992-1999 max-curvature completeness is above their mc:", int((mm["1992-1999"] > zt.loc[mm.index, "mc"] + 0.05).sum()), "of", len(mm))

# %% [195] 2026-12-11 14:07 UTC | Draw the ceiling figure (held-out vs hindsight gains, and which catalog information carries the gain)
# (helper-library setup for figure styling and paper lookups omitted)
import importlib, fig_ceiling as fc; importlib.reload(fc)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
capd = pd.read_csv(f"{OUT}/ceiling_capacity.csv"); best_cv = float(capd.cv.max())
# Methods:
# 1. Strong ETAS per zone (2000-2019 fits), rates from quakes reported at least 1 hour earlier; 57 subduction zones, 2005-2019.
# 2. A multiplicative correction exp(f) from boosted trees on 46 catalog features, fitted by telling 16,520 M5+ quakes from 150,000 control points drawn from ETAS's intensity.
# 3. Score: exact point-process gain per M6+ quake (1,396 quakes) over ETAS, expected count integrated with the controls.
# 4. Held out: five 3-year blocks, each scored by a model fitted on the other four; hindsight: fitted and scored on all years.
# 5. Panel b: held-out gain of the small model using one group of features at a time (plus zone).
fig = fc.draw(f"{OUT}/ceiling_capacity.csv", f"{OUT}/ceiling_ablation.csv", f"{W}/results/etas_ceiling.png", best_cv, apply_figure_style, panel_letter)
scratch = pathlib.Path(os.environ.get("QUAKE_WORKDIR", ".")).absolute() / ".cache"; scratch.mkdir(parents=True, exist_ok=True)
final_w, min_pt = 7.2, 7
found = render_check(fig, final_width_in=final_w, min_pt=min_pt); findings = {k: v for k, v in found.items() if v}
saved_dpi = round(Image.open(f"{W}/results/etas_ceiling.png").info.get("dpi", (0,))[0], 1) or 400
saved_w = round(Image.open(f"{W}/results/etas_ceiling.png").size[0] / saved_dpi, 2)
print(f"layout check: {saved_w} in wide (target {final_w} in);", f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")): stale.unlink(missing_ok=True)
im = Image.open(f"{W}/results/etas_ceiling.png"); w_ = round(final_w * 100); im.resize((w_, round(im.height * w_ / im.width))).save(scratch / "whole.png")
for letter, box in panel_crops(fig, dpi=saved_dpi).items(): Image.open(f"{W}/results/etas_ceiling.png").crop(box).save(scratch / f"crop_{letter}.png")
plt.close(fig); print(capd.round(3)); print(pd.read_csv(f"{OUT}/ceiling_ablation.csv").round(3))

# %% [196] 2026-12-11 14:09 UTC | Feature-group ablations and a smaller model, held-out, on one core
from threadpoolctl import threadpool_limits
cap = pd.DataFrame([dict(model="constant only", cv=1.0181030223560739, insample=1.0209605072370538),
                    dict(model="C1 small", cv=1.1933854106154191, insample=1.4288155866493308),
                    dict(model="C2 medium", cv=1.172690443006705, insample=2.131520825045547),
                    dict(model="C3 large", cv=1.05151492853975, insample=6.269605697388616)])
t0 = time.time()
with threadpool_limits(1):
    P0 = dict(learning_rate=0.05, max_iter=100, max_leaf_nodes=7, min_samples_leaf=300, l2_regularization=1.0)
    cv0 = cf.cross_validate(D, 5.0, P0); m0, K0 = cf.fit(cf.rows_for(D, 5.0), 5.0, P0); f0 = cf.f_of(m0, K0, D); s0 = cf.score6(f0, D, cf.alpha_for(f0, D))
    cap = pd.concat([cap.iloc[:1], pd.DataFrame([dict(model="C0 tiny", cv=np.exp(cv0.score.sum() / cv0.n6.sum()), insample=np.exp(s0[0] / s0[1]))]), cap.iloc[1:]], ignore_index=True)
    cap.to_csv(f"{OUT}/ceiling_capacity.csv", index=False); print(cap.round(3), f"{time.time()-t0:.0f} s", flush=True)
    FC = cf.feature_cols(D)
    GROUPS = {"ETAS internals": ["log10_lamE", "bshare", "log10_mu"],
              "recent nearby quakes": [c for c in FC if c.startswith(("log1p_n_", "mmax_", "log10_days_", "log10_dist_", "log10_mom_"))],
              "long-term local": ["mean_exc_r150", "mean_dep_r75", "slab_depth", "slab_dip", "dist_trench"],
              "global activity": [c for c in FC if c.startswith("log1p_global")]}
    abl = []
    for gname, cols in GROUPS.items():
        Dg = D[cols + ["zone"] + [c for c in cf.META if c in D.columns]]
        cv = cf.cross_validate(Dg, 5.0, CAP["C1 small"])
        abl.append(dict(only=gname, n_features=len(cols), cv=np.exp(cv.score.sum() / cv.n6.sum())))
        print(abl[-1], f"{time.time()-t0:.0f} s", flush=True)
pd.DataFrame(abl).to_csv(f"{OUT}/ceiling_ablation.csv", index=False)

# %% [197] 2026-12-11 14:09 UTC | Step 6: build training (2000-2009) and development (2010-2019) datasets for the learned correction on the stacked model
exec(open("forecast_v3/run_step6_dev.py").read())

# %% [198] 2026-12-11 14:12 UTC | Step 6: fit the learned correction on 2000-2009 and score it on 2010-2019 (three model sizes)
exec(open("forecast_v3/run_step6_fit.py").read())

# %% [199] 2026-12-11 14:12 UTC | Draw the ceiling figure (held-out vs hindsight gains, and which catalog information carries the gain)
# (helper-library setup for figure styling and paper lookups omitted)
import importlib, fig_ceiling as fc; importlib.reload(fc)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
capd = pd.read_csv(f"{OUT}/ceiling_capacity.csv"); best_cv = float(capd.cv.max())
# Methods:
# 1. Strong ETAS per zone (2000-2019 fits), rates from quakes reported at least 1 hour earlier; 57 subduction zones, 2005-2019.
# 2. A multiplicative correction exp(f) from boosted trees on 46 catalog features, fitted by telling 16,520 M5+ quakes from 150,000 control points drawn from ETAS's intensity.
# 3. Score: exact point-process gain per M6+ quake (1,396 quakes) over ETAS, expected count integrated with the controls.
# 4. Held out: five 3-year blocks, each scored by a model fitted on the other four; hindsight: fitted and scored on all years.
# 5. Panel b: held-out gain of the small model using one group of features at a time (plus zone).
fig = fc.draw(f"{OUT}/ceiling_capacity.csv", f"{OUT}/ceiling_ablation.csv", f"{W}/results/etas_ceiling.png", best_cv, apply_figure_style, panel_letter)
scratch = pathlib.Path(os.environ.get("QUAKE_WORKDIR", ".")).absolute() / ".cache"; scratch.mkdir(parents=True, exist_ok=True)
final_w, min_pt = 7.2, 7
found = render_check(fig, final_width_in=final_w, min_pt=min_pt); findings = {k: v for k, v in found.items() if v}
saved_dpi = round(Image.open(f"{W}/results/etas_ceiling.png").info.get("dpi", (0,))[0], 1) or 400
saved_w = round(Image.open(f"{W}/results/etas_ceiling.png").size[0] / saved_dpi, 2)
print(f"layout check: {saved_w} in wide (target {final_w} in);", f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")): stale.unlink(missing_ok=True)
im = Image.open(f"{W}/results/etas_ceiling.png"); w_ = round(final_w * 100); im.resize((w_, round(im.height * w_ / im.width))).save(scratch / "whole.png")
for letter, box in panel_crops(fig, dpi=saved_dpi).items(): Image.open(f"{W}/results/etas_ceiling.png").crop(box).save(scratch / f"crop_{letter}.png")
plt.close(fig)

# %% [200] 2026-12-11 14:13 UTC | Redraw the ceiling figure with the layout fixes
importlib.reload(fc)
# Methods:
# 1. Strong ETAS per zone (2000-2019 fits), rates from quakes reported at least 1 hour earlier; 57 subduction zones, 2005-2019.
# 2. A multiplicative correction exp(f) from boosted trees on 46 catalog features, fitted by telling 16,520 M5+ quakes from 150,000 control points drawn from ETAS's intensity.
# 3. Score: exact point-process gain per M6+ quake (1,396 quakes) over ETAS, expected count integrated with the controls.
# 4. Held out: five 3-year blocks, each scored by a model fitted on the other four; hindsight: fitted and scored on all years.
# 5. Panel b: held-out gain of the small model using one group of features at a time (plus zone).
fig = fc.draw(f"{OUT}/ceiling_capacity.csv", f"{OUT}/ceiling_ablation.csv", f"{W}/results/etas_ceiling.png", best_cv, apply_figure_style, panel_letter)
found = render_check(fig, final_width_in=final_w, min_pt=min_pt); findings = {k: v for k, v in found.items() if v}
saved_dpi = round(Image.open(f"{W}/results/etas_ceiling.png").info.get("dpi", (0,))[0], 1) or 400
saved_w = round(Image.open(f"{W}/results/etas_ceiling.png").size[0] / saved_dpi, 2)
print(f"layout check: {saved_w} in wide (target {final_w} in);", f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")): stale.unlink(missing_ok=True)
im = Image.open(f"{W}/results/etas_ceiling.png"); w_ = round(final_w * 100); im.resize((w_, round(im.height * w_ / im.width))).save(scratch / "whole.png")
for letter, box in panel_crops(fig, dpi=saved_dpi).items(): Image.open(f"{W}/results/etas_ceiling.png").crop(box).save(scratch / f"crop_{letter}.png")
plt.close(fig)

# %% [201] 2026-12-11 14:13 UTC | Redraw the ceiling figure with the label fix
importlib.reload(fc)
# Methods:
# 1. Strong ETAS per zone (2000-2019 fits), rates from quakes reported at least 1 hour earlier; 57 subduction zones, 2005-2019.
# 2. A multiplicative correction exp(f) from boosted trees on 46 catalog features, fitted by telling 16,520 M5+ quakes from 150,000 control points drawn from ETAS's intensity.
# 3. Score: exact point-process gain per M6+ quake (1,396 quakes) over ETAS, expected count integrated with the controls.
# 4. Held out: five 3-year blocks, each scored by a model fitted on the other four; hindsight: fitted and scored on all years.
# 5. Panel b: held-out gain of the small model using one group of features at a time (plus zone).
fig = fc.draw(f"{OUT}/ceiling_capacity.csv", f"{OUT}/ceiling_ablation.csv", f"{W}/results/etas_ceiling.png", best_cv, apply_figure_style, panel_letter)
found = render_check(fig, final_width_in=final_w, min_pt=min_pt); findings = {k: v for k, v in found.items() if v}
saved_dpi = round(Image.open(f"{W}/results/etas_ceiling.png").info.get("dpi", (0,))[0], 1) or 400
saved_w = round(Image.open(f"{W}/results/etas_ceiling.png").size[0] / saved_dpi, 2)
print(f"layout check: {saved_w} in wide (target {final_w} in);", f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")): stale.unlink(missing_ok=True)
im = Image.open(f"{W}/results/etas_ceiling.png"); w_ = round(final_w * 100); im.resize((w_, round(im.height * w_ / im.width))).save(scratch / "whole.png")
for letter, box in panel_crops(fig, dpi=saved_dpi).items(): Image.open(f"{W}/results/etas_ceiling.png").crop(box).save(scratch / f"crop_{letter}.png")
print(sorted(p.name for p in scratch.glob("crop_*.png")))
plt.close(fig)

# %% [202] 2026-12-11 14:13 UTC | Redraw the ceiling figure with value labels right of the 1x line
importlib.reload(fc)
# Methods:
# 1. Strong ETAS per zone (2000-2019 fits), rates from quakes reported at least 1 hour earlier; 57 subduction zones, 2005-2019.
# 2. A multiplicative correction exp(f) from boosted trees on 46 catalog features, fitted by telling 16,520 M5+ quakes from 150,000 control points drawn from ETAS's intensity.
# 3. Score: exact point-process gain per M6+ quake (1,396 quakes) over ETAS, expected count integrated with the controls.
# 4. Held out: five 3-year blocks, each scored by a model fitted on the other four; hindsight: fitted and scored on all years.
# 5. Panel b: held-out gain of the small model using one group of features at a time (plus zone).
fig = fc.draw(f"{OUT}/ceiling_capacity.csv", f"{OUT}/ceiling_ablation.csv", f"{W}/results/etas_ceiling.png", best_cv, apply_figure_style, panel_letter)
found = render_check(fig, final_width_in=final_w, min_pt=min_pt); findings = {k: v for k, v in found.items() if v}
saved_dpi = round(Image.open(f"{W}/results/etas_ceiling.png").info.get("dpi", (0,))[0], 1) or 400
saved_w = round(Image.open(f"{W}/results/etas_ceiling.png").size[0] / saved_dpi, 2)
print(f"layout check: {saved_w} in wide (target {final_w} in);", f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")): stale.unlink(missing_ok=True)
im = Image.open(f"{W}/results/etas_ceiling.png"); w_ = round(final_w * 100); im.resize((w_, round(im.height * w_ / im.width))).save(scratch / "whole.png")
for letter, box in panel_crops(fig, dpi=saved_dpi).items(): Image.open(f"{W}/results/etas_ceiling.png").crop(box).save(scratch / f"crop_{letter}.png")
plt.close(fig)

# %% [203] 2026-12-11 14:14 UTC | Step 7: fit blend weights (stacked model with correction, basic ETAS, map) on 2010-2016 and check on 2017-2019
exec(open("forecast_v3/run_step7_dev.py").read())

# %% [204] 2026-12-11 14:19 UTC | Check the block expected-count code against the weekly version and basic ETAS against the engine, on one zone
import os, sys, pickle, json
import numpy as np, pandas as pd
W = os.environ["QUAKE_WORKDIR"]
for p in ["forecast_v3", "forecast_v2", "etasfast", "slowslip", "aicat"]:
    if p not in sys.path: sys.path.insert(0, p)
g = {}; exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
import variants as vr, final as fn, final_run as fr, engine as eng, steps345 as s5
A = pickle.load(open(f"{W}/.cache/forecast_v3/zone_m40.pkl", "rb"))
z = "MS/SU#0"; zm = fn.full_model(g, z, A)
wk = s5.weeks()[:130]; edges = np.r_[wk[::13], wk[-1] + 7.0]
for which in ("main", "sub"):
    cw = zm.comp_weeks(wk, 1 / 24, which=which)
    cb = np.diff(zm.comp_bounds(edges, 1 / 24, which=which))
    blk = np.add.reduceat(cw, np.arange(0, 130, 13))
    print(which, "max rel diff block vs weekly:", float(np.max(np.abs(cb - blk) / np.maximum(blk, 1e-12))))
# basic ETAS block counts vs the engine on the study's catalogue
ZP = pickle.load(open(f"{W}/.cache/forecast_v2/zones_prepared.pkl", "rb")); zd = ZP["ZD"][z]; b = zd["basic"]
rate_e, Cb = eng.basic_rates(zd, edges, delay=1 / 24)
F = lambda x: (b["c"] ** (1 - b["p"]) - (x + b["c"]) ** (1 - b["p"])) / (b["p"] - 1)
t, w = zd["t"], b["w"]
mine = np.array([b["mu"] * (edges[i+1] - edges[i]) + b["K"] * np.sum(w[t < edges[i+1] - 1/24] * (F(edges[i+1] - t[t < edges[i+1] - 1/24]) - F(np.maximum(edges[i] - t[t < edges[i+1] - 1/24], 1/24)))) for i in range(len(edges) - 1)])
eng_blk = b["mu"] * np.diff(edges) + np.diff(Cb)
print("basic ETAS block counts, max rel diff vs engine:", float(np.max(np.abs(mine - eng_blk) / eng_blk)))

# %% [205] 2026-12-11 14:22 UTC | Pre-flight checks for the final tests and write the frozen settings file
import os, sys, pickle, json
import numpy as np
W = os.environ["QUAKE_WORKDIR"]; V3 = f"{W}/.cache/forecast_v3"
for p in ["forecast_v3", "forecast_v2", "etasfast", "slowslip", "aicat"]:
    if p not in sys.path: sys.path.insert(0, p)
g = {}; exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
ZN = g["ZN"]
ZP = pickle.load(open(f"{W}/.cache/forecast_v2/zones_prepared.pkl", "rb"))
z = ZN[0]
print("MAPS keys:", list(ZP["MAPS"][z].keys()), "| test type:", type(ZP["MAPS"][z]["test"]).__name__,
      "| parts:", [type(x).__name__ for x in ZP["MAPS"][z]["test"]])
sm, cref = ZP["MAPS"][z]["test"]; print("test map kind/bw_sq/n:", sm["kind"], sm["bw_sq"], len(sm["la"]), "cref/day:", round(cref, 4))
print("basic keys:", list(ZP["ZD"][z]["basic"].keys()), "| zd keys:", list(ZP["ZD"][z].keys())[:12])
# confirm the basic ETAS weights are exp(alpha (m - (mc - 0.05))) with alpha from basic['full']
al = float(g["basic"]["full"]["alpha"]); worst = 0.0
for z in ZN[:10]:
    ev = g["zone_events"](z); w = ZP["ZD"][z]["basic"]["w"]
    if len(w) == len(ev):
        worst = max(worst, float(np.max(np.abs(np.exp(al * (ev.magnitude.to_numpy() - (g["ZMC"][z] - 0.05))) / w - 1))))
    else:
        print("length differs", z, len(w), len(ev))
print("basic weight check, max rel diff (10 zones):", worst, "| alpha", al)
blend = json.load(open(f"{V3}/step7_blend.json"))
chosen = dict(frozen="2026-12-11, before any test-period score",
              upgrades=dict(smaller_quakes_as_triggers=True, magnitude_dependent_omori=False, tectonic_background=False,
                            learned_correction=dict(size="tiny", params=dict(learning_rate=0.05, max_iter=100, max_leaf_nodes=7, min_samples_leaf=300, l2_regularization=1.0),
                                                    train="2000-2019 rows, controls r=4.8 per expected quake, seed 7000, one model per delay, S as offset, M5+ targets"),
                            blend=blend),
              S_refit="(s, kappa) refitted on 2000-2019 instant likelihood of M>=mc quakes with the study's full fits; saved to final/S_settings.json before scoring",
              tests={"1992-1999": "1992-01-01 to 2000-01-01, control seed 9000, map = 30 km smoothing of 1973-1991 M>=mc quakes",
                     "2020-2026": "2020-01-03 to 2026-12-04, control seed 11000, map = the study's 2000-2019 map"},
              delays_days={"1h": 1 / 24, "instant": 0.0, "10min": 10 / 1440, "1d": 1.0}, primary=dict(delay="1h", Mt=6.0, period="1992-1999"),
              scoring="13-week blocks, 2,000 bootstrap resamples, seed 1; B = strong ETAS, same parents, same delay")
os.makedirs(f"{V3}/final", exist_ok=True)
json.dump(chosen, open(f"{V3}/chosen_v3.json", "w"), indent=1)
print("wrote chosen_v3.json")

# %% [206] 2026-12-11 14:23 UTC | Step 8 frozen test, 1-hour delay: build final models, train the correction on 2000-2019, score 1992-1999 and 2020-2026 once
DELAYS = [("1h", 1 / 24)]
exec(open("forecast_v3/run_final.py").read())

# %% [207] 2026-12-11 14:24 UTC | Verify the final models: brute-force rate check on two zones, and expected vs observed quake counts in both test periods
import os, sys, pickle, json
import numpy as np, pandas as pd
W = os.environ["QUAKE_WORKDIR"]; V3 = f"{W}/.cache/forecast_v3"
for p in ["forecast_v3", "forecast_v2", "etasfast", "slowslip", "aicat"]:
    if p not in sys.path: sys.path.insert(0, p)
g = {}; exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
import final as fn, final_run as fr, variants as vr
ZN = g["ZN"]; A = pickle.load(open(f"{V3}/zone_m40.pkl", "rb"))
print("R_E (v3) =", vr.R_E, "| REARTH (st_lib) =", g["REARTH"])
ZMF = {z: fn.full_model(g, z, A) for z in ZN}

def brute(zm, qt, qla, qlo, delay, which="main"):
    k0, a, c, om, tau, d, gm, rh = zm.par
    src = zm.sub if which == "sub" else dict(t=zm.t, la=zm.la, lo=zm.lo, mp=zm.mp)
    out = np.zeros(len(qt))
    for i in range(len(qt)):
        s = src["t"] < qt[i] - delay
        la1, lo1, la2, lo2 = map(np.radians, (src["la"][s], src["lo"][s], qla[i], qlo[i]))
        h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
        r = 2 * vr.R_E * np.arcsin(np.sqrt(np.minimum(h, 1.0)))
        dt = qt[i] - src["t"][s]
        out[i] = k0 * np.sum(np.exp(a * src["mp"][s] - dt / tau) * (dt + c) ** (-1 - om) * (r ** 2 + d * np.exp(gm * src["mp"][s])) ** (-1 - rh))
    return out

rng = np.random.default_rng(5)
big = sorted(ZN, key=lambda z: -ZMF[z].t.size)[:2]
worst = 0.0
for z in big:
    zm = ZMF[z]
    for (T1, T2) in fr.PERIODS.values():
        idx = rng.choice(np.flatnonzero((zm.t > T1) & (zm.t < T2)), 15, replace=False)
        qt = zm.t[idx] + rng.uniform(0.01, 3.0, 15); qla = zm.la[idx] + rng.normal(0, 0.3, 15); qlo = zm.lo[idx] + rng.normal(0, 0.3, 15)
        for which in ("main", "sub"):
            fast = zm.trig(qt, qla, qlo, 1 / 24, which=which); slow = brute(zm, qt, qla, qlo, 1 / 24, which)
            worst = max(worst, float(np.max(np.abs(fast - slow) / np.maximum(slow, 1e-300))))
print("brute-force rate check (2 zones x 2 periods x 15 points, main and smaller-quake parents): max rel diff", f"{worst:.1e}")

rows = []
for per, (T1, T2) in fr.PERIODS.items():
    edges = fr.block_bounds(T1, T2)
    Ec = Ec1h = E6 = n_mc = n6 = 0.0
    for z in ZN:
        zm = ZMF[z]
        E0 = zm.bg_day * (T2 - T1) + np.diff(zm.comp_bounds(edges, 0.0)).sum()
        E1 = zm.bg_day * (T2 - T1) + np.diff(zm.comp_bounds(edges, 1 / 24)).sum()
        Ec += E0; Ec1h += E1; E6 += np.exp(-zm.beta * (6.0 - zm.mc)) * E0
        k = (zm.t >= T1) & (zm.t < T2)
        n_mc += k.sum(); n6 += (k & (zm.m >= 5.95)).sum()
    rows.append(dict(period=per, observed_Mmc=int(n_mc), expected_Mmc_instant=round(Ec), expected_Mmc_1h=round(Ec1h),
                     obs_over_exp_Mmc=round(n_mc / Ec, 3), observed_M6=int(n6), expected_M6_instant=round(E6, 1), obs_over_exp_M6=round(n6 / E6, 3)))
V = pd.DataFrame(rows); print(V.to_string(index=False))
V.to_csv(f"{V3}/final/verify_counts.csv", index=False)
cmp = pd.read_csv(f"{V3}/completeness_test_periods.csv"); print("completeness file columns:", list(cmp.columns)[:8])

# %% [208] 2026-12-11 14:25 UTC | Convert published flare-forecast contingency/skill numbers into implied per-event probability and information gain vs climatology

import numpy as np, pandas as pd
from scipy.optimize import brentq

# --- helpers -------------------------------------------------------------
def from_counts(TP, FN, FP, TN):
    N = TP + FN + FP + TN
    p = (TP + FN) / N
    H = TP / (TP + FN)
    F = FP / (FP + TN)
    return dict(p=p, H=H, F=F, prec_reported=TP / (TP + FP))

def from_recall_precision(p, H, P):
    # derive POFD F from base rate p, recall H, precision P (more exact than H - TSS for rare classes)
    F = H * p * (1 - P) / (P * (1 - p))
    return dict(p=p, H=H, F=F, prec_reported=P)

def from_pod_far_pss(H, FARratio, PSS):
    # Kubo et al.: POD, false-alarm RATIO, PSS -> F, precision, implied base rate
    P = 1 - FARratio
    F = H - PSS
    p = P * F / (H * (1 - P) + P * F)
    return dict(p=p, H=H, F=F, prec_reported=P)

def metrics(d):
    p, H, F = d["p"], d["H"], d["F"]
    tau = H * p + F * (1 - p)                      # fraction of forecast days/cells under alarm
    q1 = H * p / tau                               # P(event | alarm), reliable in-sample
    q0 = (1 - H) * p / ((1 - H) * p + (1 - F) * (1 - p))  # P(event | no alarm)
    # per-event log gain of a reliable two-level forecast vs constant base rate
    # (= CSEP-style information gain per target event when expected totals match)
    G = H * np.log(q1 / p) + ((1 - H) * np.log(q0 / p) if H < 1 else 0.0)
    return dict(base_rate=p, recall_H=H, POFD_F=F, TSS=H - F, alarm_frac_tau=tau,
                prec_implied=q1, prec_reported=d["prec_reported"],
                prob_gain_in_alarm=q1 / p, LR_H_over_F=H / F if F > 0 else np.inf,
                G_nats_per_event=G, gain_per_event_expG=np.exp(G))

# --- inputs: numbers quoted from the papers fetched in this chat -----------
rows = {}
pM, pX = 0.206, 0.026   # Camporeale & Berger 2025 (arXiv:2508.01114): M-flare days 20.6%, X-flare days 2.6%, 1998-2024
rows["SWPC M 24h thr0.5"]        = from_recall_precision(pM, 0.53, 0.62)
rows["Persistence M 24h"]        = from_recall_precision(pM, 0.57, 0.57)
rows["Climatology M 24h"]        = from_recall_precision(pM, 0.34, 0.53)
rows["Baseline-avg M 24h"]       = from_recall_precision(pM, 0.59, 0.57)
rows["SWPC M 48h thr0.5"]        = from_recall_precision(pM, 0.46, 0.57)
rows["SWPC M 72h thr0.5"]        = from_recall_precision(pM, 0.43, 0.55)
rows["SWPC M 24h TSS-opt thr0.2"]= from_recall_precision(pM, 0.86, 1 - 0.56)
rows["SWPC X 24h thr0.5"]        = from_recall_precision(pX, 0.08, 0.39)
rows["Persistence X 24h"]        = from_recall_precision(pX, 0.21, 0.21)
rows["SWPC X 24h TSS-opt thr0.05"]= from_recall_precision(pX, 0.93, 0.07)
rows["SWPC X storm-after-calm (>30 quiet days)"] = from_counts(56, 10, 1257, 5735)
rows["SWPC X all-clear (days 1-3 after X)"]      = from_counts(150, 1, 576, 38)
rows["RWC Japan human M (Kubo 2017)"] = from_pod_far_pss(0.607, 0.429, 0.505)
rows["RWC Japan human X (Kubo 2017)"] = from_pod_far_pss(0.223, 0.659, 0.213)
rows["Ahmadzadeh toy model A (TSS 0.8)"] = from_counts(80, 20, 0, 5000)
rows["Ahmadzadeh toy model B (TSS 0.8)"] = from_counts(90, 10, 500, 4500)

res = pd.DataFrame({k: metrics(v) for k, v in rows.items()}).T
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
cols = ["base_rate","recall_H","POFD_F","TSS","alarm_frac_tau","prec_implied","prec_reported",
        "prob_gain_in_alarm","LR_H_over_F","G_nats_per_event","gain_per_event_expG"]
print(res[cols].astype(float).round(3).to_string())

# SWPC minus recalibrated persistence (same 24h M / X tables), per-event nats and ratio
for cls, a, b in [("M", "SWPC M 24h thr0.5", "Persistence M 24h"),
                  ("M (SWPC at TSS-opt)", "SWPC M 24h TSS-opt thr0.2", "Persistence M 24h"),
                  ("X", "SWPC X 24h thr0.5", "Persistence X 24h"),
                  ("X (SWPC at TSS-opt)", "SWPC X 24h TSS-opt thr0.05", "Persistence X 24h")]:
    d = res.loc[a, "G_nats_per_event"] - res.loc[b, "G_nats_per_event"]
    print(f"SWPC vs recalibrated persistence, {cls}: {d:+.3f} nats/event -> x{np.exp(d):.2f}")

# --- Molchan-style requirement for 50x per event (rare-event limit p->0) ---
def G_rare(H, tau):
    return H * np.log(H / tau) + ((1 - H) * np.log((1 - H) / (1 - tau)) if H < 1 else 0.0)

print("\nUser targets: ln(1.2)=%.3f, ln(6)=%.3f, ln(50)=%.3f nats" % (np.log(1.2), np.log(6), np.log(50)))
req = []
for target in [6, 50]:
    for H in [0.3, 0.5, 0.7, 0.9, 0.99]:
        tau = brentq(lambda t: G_rare(H, t) - np.log(target), 1e-12, H - 1e-12)
        req.append(dict(target_gain=target, recall_H=H, alarm_fraction_tau=tau, H_over_tau=H / tau))
req = pd.DataFrame(req)
print(req.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

res[cols].astype(float).round(4).to_csv("flare_skill_to_gain.csv")
req.to_csv("gain_requirement_two_level.csv", index=False)

# %% [209] 2026-12-11 14:26 UTC | Convert published rate ratios, information gains and moments into nats/gains for the research notes
import numpy as np
from scipy.optimize import brentq

out = {}
# 1. Targets and baselines (user-supplied gains)
for name, g in [("target_50x", 50), ("ETAS_vs_smoothed_6x", 6), ("catalog_extra_1.2x", 1.2), ("big_models_unseen_1.05x", 1.05)]:
    print(f"{name}: ln = {np.log(g):.3f} nats")
print(f"extra nats needed from 1.2x to 50x: {np.log(50)-np.log(1.2):.3f}")

# 2. Two-state (equal-duration phases) information gain per event for a rate ratio r
def ig_two_state(r):
    p = r/(1+r)
    return p*np.log(2*r/(1+r)) + (1-p)*np.log(2/(1+r))
print("\nTwo-state equal-duration IG per event (Uchida 2016 ratios):")
for r in [6.2, 3.3, 2.8, 2.4, 2.0, 1.2]:
    ig = ig_two_state(r)
    print(f"  ratio {r}: IG = {ig:.3f} nats, gain = {np.exp(ig):.3f}x")

# 3. Moment conversions (Hanks-Kanamori, M0 in N m: Mw = (log10 M0 - 9.1)/1.5)
mw = lambda m0: (np.log10(m0) - 9.1)/1.5
m0 = lambda m: 10**(1.5*m + 9.1)
print(f"\nMw 6.3 -> M0 = {m0(6.3):.2e} N m; Mw 5.6 -> {m0(5.6):.2e} N m")
print(f"M0 5.0e18 N m (Hirose et al. 2024 tilt bound) -> Mw {mw(5.0e18):.2f}")

# 4. Alarm-type precursor: hit fraction h, alarm occupies fraction tau of space-time
def ig_alarm(h, tau):
    return h*np.log(h/tau) + (1-h)*np.log((1-h)/(1-tau))
target = np.log(50)
print("\nAlarm fraction tau needed for 3.912 nats (50x) per target event:")
for h in [0.5, 0.8, 0.95]:
    tau = brentq(lambda t: ig_alarm(h, t) - target, 1e-9, h - 1e-12)
    print(f"  hit rate {h}: tau = {tau:.2e} (= {tau*8766:.1f} alarm-hours per year per zone)")
print("Example IGs:")
for h, tau in [(0.5, 0.01), (0.5, 0.001), (0.3, 0.01), (0.2, 0.05), (0.8, 0.01)]:
    ig = ig_alarm(h, tau)
    print(f"  h={h}, tau={tau}: IG = {ig:.3f} nats, gain = {np.exp(ig):.2f}x")

# 5. Reported per-earthquake information gains -> multiplicative gains
print("\nexp(IG) for reported IGs:")
for lab, ig in [("Bayona2023 HKJ over GEAR1 California 1.0", 1.0), ("Bayona2023 GEAR1 over NZ models 0.5", 0.5),
                ("Bayona2023 Italy RI 0.7", 0.7), ("Bayona2023 Italy HRSS-CSI 0.6", 0.6),
                ("Mancini2022 max loss 0.9", -0.9), ("Mancini2022 relocation high-rate -0.25", -0.25), ("Mancini2022 relocation low-rate +0.35", 0.35)]:
    print(f"  {lab}: {np.exp(ig):.2f}x")

# 6. Other small conversions
print(f"\n(1/3)^5 = {(1/3)**5:.4f}")
print(f"van den Ende & Ampuero 15/46 = {15/46:.3f}; Moutote 10/53 = {10/53:.3f}, 3/53 = {3/53:.3f}")

# %% [210] 2026-12-11 14:26 UTC | Convert published forecast-skill figures into common units (nats, ratios, % changes) for the research notes
import math
import numpy as np
import pandas as pd

print("=== 1. Our gain targets in nats (gain = exp(mean dLL)) ===")
for g in [50, 6, 1.2, 1.09, 1.05, 1.02]:
    print(f"gain {g:>5}: {math.log(g):.3f} nats")

print("\n=== 2. FluSight (Reich et al. 2019 PNAS) skill = exp(mean log score); ratio = gain over historical baseline ===")
flu = {
    "seasonal overall: LANL-DBM 0.36 vs baseline 0.14": (0.36, 0.14),
    "onset: LANL-DBM 0.33 vs 0.11": (0.33, 0.11),
    "peak week: ReichLab-KCDE 0.35 vs 0.17": (0.35, 0.17),
    "peak intensity: LANL-DBM 0.38 vs 0.13": (0.38, 0.13),
    "seasonal avg across targets: Delphi-Stat 0.37 vs 0.20": (0.37, 0.20),
    "week-ahead regional range: best 0.32 vs baseline 0.12 (low ends)": (0.32, 0.12),
    "week-ahead regional range: best 0.55 vs baseline 0.37 (high ends)": (0.55, 0.37),
}
for k_, (a, b) in flu.items():
    print(f"{k_}: ratio {a/b:.2f}x = {math.log(a/b):.2f} nats")

print("\n=== 3. Corsi 2009 Table 5 RMSE: % reduction of HAR(3) vs alternatives ===")
rmse = {
 "USD/CHF": {"AR1":[2.540,2.699,2.764],"AR3":[2.459,2.194,2.406],"ARFIMA":[2.430,1.864,1.812],"HAR":[2.377,1.878,1.829]},
 "S&P500":  {"AR1":[4.170,4.878,5.273],"AR3":[3.953,3.783,4.381],"ARFIMA":[4.085,3.409,3.502],"HAR":[3.873,3.352,3.539]},
 "T-Bond":  {"AR1":[2.746,1.971,1.797],"AR3":[2.672,1.820,2.406],"ARFIMA":[2.587,1.505,1.371],"HAR":[2.568,1.516,1.401]},
}
hz = ["1d","1w","2w"]
for d, m in rmse.items():
    for alt in ["AR1","AR3","ARFIMA"]:
        red = [100*(1-m["HAR"][i]/m[alt][i]) for i in range(3)]
        print(f"{d} HAR vs {alt}: " + ", ".join(f"{hz[i]} {red[i]:+.1f}%" for i in range(3)) + "  (positive = HAR lower RMSE)")

print("\n=== 4. Gaussian-equivalent information I = -0.5 ln(1-R^2) (nats), for out-of-sample MZ R^2 ===")
def I(r2): return -0.5*math.log(1-r2)
abdl = {  # ABDL 2003 Econometrica, out-of-sample MZ R^2 (VAR-RV vs daily GARCH)
 "DM/$ 1d": (0.249, 0.096), "Yen/$ 1d": (0.329, 0.297), "Yen/DM 1d": (0.355, 0.300),
 "DM/$ 10d": (0.197, 0.082), "Yen/$ 10d": (0.278, 0.263), "Yen/DM 10d": (0.293, 0.328),
}
for k_, (rv, g) in abdl.items():
    dI = I(rv)-I(g)
    print(f"ABDL {k_}: VAR-RV R2 {rv} vs GARCH {g}: R2 ratio {rv/g:.2f}; I {I(rv):.3f} vs {I(g):.3f} nats; diff {dI:+.3f} nats (x{math.exp(dI):.3f})")
ab = {"DM/$": (0.479, 0.047), "Yen/$": (0.392, 0.025)}
for k_, (hf, d) in ab.items():
    print(f"AB1998 {k_}: same GARCH forecast evaluated vs 5-min RV R2 {hf} vs vs squared daily return {d}: ratio {hf/d:.1f}x; I {I(hf):.3f} vs {I(d):.3f} nats")
corsi_sp = {"1d": (0.696, 0.640), "1w": (0.698, 0.323), "2w": (0.627, 0.166)}
for k_, (h, a) in corsi_sp.items():
    dI = I(h)-I(a)
    print(f"Corsi S&P500 {k_}: HAR R2 {h} vs AR(1) {a}: diff {dI:+.3f} nats (x{math.exp(dI):.2f})")
corsi_sp_arfima = {"1d": (0.696, 0.651), "1w": (0.698, 0.678), "2w": (0.627, 0.633)}
for k_, (h, a) in corsi_sp_arfima.items():
    dI = I(h)-I(a)
    print(f"Corsi S&P500 {k_}: HAR R2 {h} vs ARFIMA {a}: diff {dI:+.3f} nats")

print("\n=== 5. Overdispersion: negative-binomial k vs coefficient of variation of individual reproductive number / productivity ===")
for kk in [0.16, 0.1, 0.43]:
    print(f"k = {kk}: CV of individual R (gamma) = 1/sqrt(k) = {1/math.sqrt(kk):.2f}")
for C in [0.99, 1.05, 1.11, 1.5]:
    print(f"aftershock productivity CV C = {C}: gamma-equivalent k = 1/C^2 = {1/C**2:.2f}")
# lognormal sigma for C: C^2 = exp(sigma^2)-1
for C in [1.05, 1.5]:
    s = math.sqrt(math.log(1+C**2))
    print(f"lognormal with CV {C}: sigma(ln K) = {s:.2f}")

print("\n=== 6. Misc percentage checks ===")
print(f"Cramer: ensemble rel WIS 0.61 -> {100*(1-0.61):.0f}% less error than baseline")
print(f"Cramer: baseline avg WIS 4wk/1wk = 70.1/35.8 = {70.1/35.8:.2f}")
print(f"Chiang et al.: Hawkes 1803.63 vs HkPRm 1573.58 MAE -> {100*(1-1573.58/1803.63):.1f}% lower")
print(f"Lazer: lagged-CDC vs GFT MAE: {100*(1-0.311/0.486):.1f}% lower; combined vs GFT: {100*(1-0.232/0.486):.1f}% lower; combined vs lagged CDC: {100*(1-0.232/0.311):.1f}% lower")
print(f"Hill 2023 MASE 15.25 -> 13.54: {100*(1-13.54/15.25):.1f}% lower (paper reports +11.2%)")
print(f"Radermacher 2025 ARIMA MAPE 4.76 -> ARIMAX 5.42: {100*(5.42/4.76-1):+.1f}% (worse with wastewater)")
print(f"Filimonov-Sornette 2012: exogenous share 70% -> <30%  => endogenous share ~0.3 -> >0.7")

# %% [211] 2026-12-11 14:28 UTC | Order-of-magnitude data-volume estimates for assembling each stream over 57 subduction zones (stated assumptions)
import numpy as np
# All inputs below are stated assumptions (my picks), not sourced values; output is order-of-magnitude only.
TB = 1e12; GB = 1e9
days_per_year = 365.25

# GNSS (NGL): assume ~5,000 stations in/near subduction zones, ~12 yr mean record
n_sta, yrs = 5000, 12
daily_bytes_per_line = 200          # tenv3 line, ~20 columns
fivemin_bytes_per_line = 100        # 5-min kinematic line
daily = n_sta*yrs*days_per_year*daily_bytes_per_line
fivemin = n_sta*yrs*days_per_year*288*fivemin_bytes_per_line
print(f"GNSS daily tenv3: {daily/GB:.1f} GB ; 5-min series: {fivemin/GB:.0f} GB")

# Receiver-level GNSS RINEX (for slant TEC): ~1.5 MB/station-day compressed 30-s RINEX
rinex = n_sta*20*days_per_year*1.5e6
print(f"RINEX 30-s obs for slant TEC, 5,000 sta x 20 yr: {rinex/TB:.0f} TB")
# Global ionosphere maps: ~0.5 MB/day for 20 yr
print(f"GIM IONEX 20 yr: {20*days_per_year*0.5e6/GB:.1f} GB")

# Ambient noise: assume 10 broadband stations per zone x 57 zones, 10 yr, 3 comps at 20 sps after decimation (~1.5 bytes/sample compressed)
n_bb = 10*57
for sps in (20, 100):
    vol = n_bb*10*days_per_year*3*sps*86400*1.5
    print(f"Continuous waveforms {n_bb} sta x 10 yr at {sps} sps: {vol/TB:.0f} TB")

# Sentinel-1 SLCs: assume ~300 IW frames to cover 57 zones' onshore forearcs, 30 acquisitions/yr, 10 yr, ~4 GB per SLC
slc = 300*30*10*4*GB
print(f"Sentinel-1 SLC archive for ~300 frames x 10 yr: {slc/TB:.0f} TB")

# %% [212] 2026-12-11 14:28 UTC | Illustrative power calculation for detecting per-quake log-likelihood gains, plus share checks for notes
import math
from scipy.stats import norm

# Illustrative power calculation: number of target quakes n needed for a paired one-sided test
# of mean per-quake log-likelihood gain delta (nats) when per-quake gain has SD sigma (nats).
# n = ((z_{1-alpha} + z_{1-beta}) * sigma / delta)^2 ; alpha = 0.05 one-sided, power 0.8
za, zb = norm.ppf(0.95), norm.ppf(0.80)
print(f"z_alpha(one-sided 0.05) = {za:.3f}, z_beta(power 0.8) = {zb:.3f}")
for gain in [1.02, 1.05, 1.09, 1.2, 1.5, 2.0, 50.0]:
    d = math.log(gain)
    row = []
    for s in [0.5, 1.0, 2.0]:
        n = ((za + zb) * s / d) ** 2
        row.append(f"sigma={s}: n={math.ceil(n)}")
    print(f"gain {gain:>5} ({d:.3f} nats): " + "; ".join(row))

# Same, with Bonferroni correction for m candidate models tried on the same test years
for m in [10, 100]:
    za_m = norm.ppf(1 - 0.05 / m)
    d = math.log(1.2)
    n = ((za_m + zb) * 1.0 / d) ** 2
    print(f"Bonferroni m={m}: z={za_m:.3f}; gain 1.2, sigma=1: n={math.ceil(n)}")

# Shares used in notes
print(f"FluSight 1-wk: 15/22 = {15/22:.0%} of models beat baseline in >=6/7 seasons; 4-wk: 7/22 = {7/22:.0%}")
print(f"Sherratt median ensemble cases rel WIS 0.62 (1wk) -> 0.90 (4wk): {100*(0.90/0.62-1):.0f}% higher")
print(f"Sherratt deaths 0.69 -> 0.76: {100*(0.76/0.69-1):.0f}% higher")

# %% [213] 2026-12-11 14:29 UTC | Step 8 frozen tests at the secondary delays (instant, 10 minutes, 1 day), same frozen model, scored once
DELAYS = [("instant", 0.0), ("10min", 10 / 1440), ("1d", 1.0)]
exec(open("forecast_v3/run_final.py").read())

# %% [214] 2026-12-11 14:30 UTC | Magnitude-mix dilution: how much a precursor that only works for large events adds per M6+ target
import numpy as np
b = 1.0  # Gutenberg-Richter b-value assumption (my pick, typical global value)
frac = lambda m: 10**(-b*(m-6.0))   # fraction of M>=6 targets that are >= m
target = np.log(50); catalog = np.log(1.2)
for m in (7.0, 8.0, 8.5):
    f = frac(m)
    need = (target - (1-f)*catalog)/f   # nats needed on the >=m subset if the rest only gets the catalog 0.182 nats
    print(f"M>={m}: share of M6+ targets = {f:.4f}; nats needed on that subset for a 3.912-nat average = {need:.1f}")
# Upper bound from a perfect 2-hour (or 40-min) warning for M>=7 (or M>=8.5) relative to a constant rate over 1 year
minutes_per_year = 365.25*24*60
for m, lead_min in ((7.0, 120), (8.5, 40)):
    ig_perfect = np.log(minutes_per_year/lead_min)
    print(f"perfect {lead_min}-min warning for M>={m}: {ig_perfect:.2f} nats on those events -> {frac(m)*ig_perfect:.3f} nats averaged over all M6+ targets (gain {np.exp(frac(m)*ig_perfect):.2f}x)")

# %% [215] 2026-12-11 14:40 UTC | Reproduce the 1-day delay failure with a full traceback
import os, sys, pickle, json, traceback, time
import numpy as np, pandas as pd
W = os.environ["QUAKE_WORKDIR"]; V3 = f"{W}/.cache/forecast_v3"
for p in ["forecast_v3", "forecast_v2", "etasfast", "slowslip", "aicat"]:
    if p not in sys.path: sys.path.insert(0, p)
g = {}; exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
import final as fn, final_run as fr, learned as lr, ceiling as cg
ZN = g["ZN"]; A = pickle.load(open(f"{V3}/zone_m40.pkl", "rb"))
S = json.load(open(f"{V3}/final/S_settings.json"))
SLAB = cg.Slab(f"{W}/.cache/global/slab2/x/Slab2Distribute_Mar2018/Slab2_TXT")
GA = cg.GlobalActivity([fr.zone_cats(A, z)[0] for z in ZN])
T1, T2 = fr.FIT_ALL; t0 = time.time()
for zi, z in enumerate(ZN):
    zm = fn.full_model(g, z, A); c45, c40 = fr.zone_cats(A, z)
    try:
        lr.rows_for_zone(g, zi, zm, fr.stacked(zm, S["s"], S["kappa"], 1.0), c45, c40, T1, T2, 1.0, 4.8, np.random.default_rng(7000 + zi), SLAB, GA)
    except Exception:
        print("zone", zi, z, "n parents", zm.t.size); traceback.print_exc(); break
print(f"{time.time()-t0:.0f} s")

# %% [216] 2026-12-11 14:41 UTC | Find which 13-week block drives the weak 10-minute result on 2020-2026
import os, pickle
import numpy as np, pandas as pd
V3 = os.environ["QUAKE_WORKDIR"] + "/.cache/forecast_v3"
import sys; sys.path.insert(0, "forecast_v3"); sys.path.insert(0, "forecast_v2")
import final_run as fr
T1, T2 = fr.PERIODS["2020-2026"]; edges = fr.block_bounds(T1, T2)
D0 = pd.Timestamp("1990-01-01")
for dname in ("instant", "10min", "1h"):
    d = pickle.load(open(f"{V3}/final/terms_2020-2026_{dname}_M6.pkl", "rb")); t, n = d["terms"], d["n"]
    i = np.argsort(t["SG"])[:3]
    print(dname, "SG total", round(float(t["SG"].sum()), 1), "| worst blocks:",
          [(str((D0 + pd.Timedelta(days=float(edges[j]))).date()), int(n[j]), round(float(t["SG"][j]), 1), round(float(t["S"][j]), 1)) for j in i])

# %% [217] 2026-12-11 14:42 UTC | Find the failing step of the 1-day run (training rows exist? fit with a traceback)
import os, sys, traceback, pickle
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
V3 = os.environ["QUAKE_WORKDIR"] + "/.cache/forecast_v3"
for p in ["forecast_v3", "forecast_v2"]:
    if p not in sys.path: sys.path.insert(0, p)
import learned as lr
print(sorted(f for f in os.listdir(f"{V3}/final")))
if os.path.exists(f"{V3}/final/train_1d.pkl"):
    DTR = pd.read_pickle(f"{V3}/final/train_1d.pkl"); print(len(DTR), int(DTR.is_target.sum()))
    TINY = dict(learning_rate=0.05, max_iter=100, max_leaf_nodes=7, min_samples_leaf=300, l2_regularization=1.0)
    try:
        with threadpool_limits(2):
            m, K = lr.fit(DTR, TINY); a = lr.alpha_for(lr.f_of(m, K, DTR), DTR); print("fit ok, alpha", round(a, 3))
    except Exception:
        traceback.print_exc()

# %% [218] 2026-12-11 14:42 UTC | Convert stated gains to nats, infer per-quake SD from the hindcast range, and compute detection sample sizes and alarm equivalents
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

# 1. Our stated gains in nats
gains = {"1.05x (big models, unseen years)":1.05, "1.09x (M4+ triggers)":1.09, "1.15x (v3 lower 95%)":1.15,
         "1.19x (catalog extras, unseen)":1.19, "1.20x (v3 hindcast)":1.20, "1.26x (v3 upper 95%)":1.26,
         "6x (ETAS vs map)":6.0, "6.3x (big models, training)":6.3, "50x (goal)":50.0, "300x (goal vs map)":300.0}
for k,v in gains.items():
    print(f"{k:38s} {np.log(v):6.3f} nats")

# 2. Per-quake SD implied by the v3 hindcast 95% range (log scale), N = 703
N = 703
lo, mid, hi = np.log(1.15), np.log(1.20), np.log(1.26)
print("\nhalf-widths (nats): lower", round(mid-lo,4), " upper", round(hi-mid,4))
se = (hi-lo)/(2*1.959964)
sigma = se*np.sqrt(N)
print(f"SE of mean gain = {se:.4f} nats; implied per-quake SD sigma = {sigma:.3f} nats")

# 3. Quakes needed to detect an increment delta (paired, power 0.8)
za1, za2, zb = norm.ppf(0.95), norm.ppf(0.975), norm.ppf(0.8)
rate_per_year = N/8.0
print(f"\nM6+ per year in the 57 zones (1992-1999): {rate_per_year:.1f}; per zone-year: {N/8/57:.2f}")
print("delta_nats  gain   n(one-sided .05, sigma_hat)  n(two-sided .05, sigma_hat)  years_at_88/yr   n(one-sided, sigma=1)")
for d in [0.03, 0.05, 0.10, 0.18, 0.30, 0.50, 1.0, np.log(50)]:
    n1 = ((za1+zb)*sigma/d)**2
    n2 = ((za2+zb)*sigma/d)**2
    n_s1 = ((za1+zb)*1.0/d)**2
    print(f"{d:9.3f} {np.exp(d):6.2f}x {n1:14.0f} {n2:28.0f} {n2/rate_per_year:16.1f} {n_s1:18.0f}")

# 4. Fraction-of-quakes arithmetic: mean gain f*ln(G) = ln 50
print("\nRequired per-event gain G on the fraction f carrying the signal (others unchanged):")
for f in [1.0, 0.5, 0.3, 0.1]:
    print(f"  f={f:.1f}: G = {np.exp(np.log(50)/f):.3g}x")

# 5. Two-level alarm equivalence: h = share of M6+ inside alarms, tau = share of ETAS-expected count in alarm
def ig(h, tau):
    return h*np.log(h/tau) + (1-h)*np.log((1-h)/(1-tau))
print("\nAlarm share tau giving 50x (3.912 nats) at hit share h:")
for h in [0.99, 0.95, 0.9, 0.8, 0.5]:
    tau = brentq(lambda t: ig(h,t)-np.log(50), 1e-12, h-1e-9)
    print(f"  h={h:.2f}: tau = {tau*100:.3f}%  (= {tau*8766:.1f} alarm-hours per zone-year if uniform in time)")
print("Check 6x-equivalents for scale:")
for h in [0.9, 0.5]:
    tau = brentq(lambda t: ig(h,t)-np.log(6), 1e-12, h-1e-9)
    print(f"  h={h:.2f}: tau = {tau*100:.2f}% for 6x")

# %% [219] 2026-12-11 14:43 UTC | Step 8 frozen test at the 1-day delay (constant features dropped before fitting), scored once
DELAYS = [("1d", 1.0)]
exec(open("forecast_v3/run_final.py").read())

# %% [220] 2026-12-11 14:47 UTC | Collect all frozen-test results and run the post-hoc Monte Carlo and level checks
exec(open("forecast_v3/posthoc_run.py").read())

# %% [221] 2026-12-11 14:51 UTC | Draw the v3 test figure (gain over ETAS by model piece and by reporting delay) and check its layout
# (helper-library setup for figure styling and paper lookups omitted)
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
from PIL import Image
V3 = os.environ["QUAKE_WORKDIR"] + "/.cache/forecast_v3/final"
R = pd.read_csv(f"{V3}/results_all.csv"); P = pd.read_csv(f"{V3}/posthoc.csv")
R6, P6 = R[R.Mt == 6.0], P[P.Mt == 6.0]
apply_figure_style(sizes=(9, 8, 7))
C = {"1992-1999": "#1f5fa8", "2020-2026": "#9a9a9a"}
MK = {"1992-1999": "o", "2020-2026": "s"}
LAB = {"1992-1999": "1992-1999, deciding test (703 quakes)", "2020-2026": "2020-2026, already seen (511 quakes)"}
OFF = {"1992-1999": -0.13, "2020-2026": 0.13}
YLO, YHI = 0.85, 1.48
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True, gridspec_kw=dict(wspace=0.08))
models = [("S", "Smaller quakes\nas triggers"), ("SG", "+ learned\ncorrection"), ("final", "+ blend\n(final v3)")]
for per in C:
    r = R6[(R6.delay == "1h") & (R6.period == per)].iloc[0]
    x = np.arange(3) + OFF[per]; y = np.array([r[k] for k, _ in models])
    lo = np.array([r[k + "_lo"] for k, _ in models]); hi = np.array([r[k + "_hi"] for k, _ in models])
    ax1.errorbar(x, y, yerr=[y - lo, hi - y], fmt=MK[per], color=C[per], ms=5, lw=1.2, capsize=0, label=LAB[per], zorder=3)
ax1.axhline(1.0, color="#bdbdbd", lw=0.8, zorder=1)
ax1.axhline(1.19, color="#4d4d4d", lw=0.9, ls=":", zorder=2)
ax1.text(-0.42, 1.205, "catalog cap from step 1 (1.19x)", fontsize=8, color="#4d4d4d", va="bottom", ha="left")
ax1.text(2.42, 1.455, "5x target: far above this scale", fontsize=8, color="#4d4d4d", va="top", ha="right")
ax1.set_xticks(range(3)); ax1.set_xticklabels([l for _, l in models])
ax1.set_xlim(-0.5, 2.5)
ax1.set_ylabel("Gain per M6+ quake over strong ETAS")
ax1.set_title("At a 1-hour delay, the gain comes from the learned correction", loc="left")
ax1.legend(loc="lower right", handletextpad=0.3, borderaxespad=0.2)
delays = [("instant", "instant"), ("10min", "10 min"), ("1h", "1 hour"), ("1d", "1 day")]
for per in C:
    rr = R6[R6.period == per].set_index("delay").loc[[d for d, _ in delays]]
    x = np.arange(4) + OFF[per]; y = rr.final.to_numpy(); lo = rr.final_lo.to_numpy(); hi = rr.final_hi.to_numpy()
    lo_draw = np.maximum(lo, YLO * 1.005)
    ax2.errorbar(x, y, yerr=[y - lo_draw, hi - y], fmt=MK[per], color=C[per], ms=5, lw=1.2, capsize=0, zorder=3)
    for i in np.flatnonzero(lo < YLO):
        ax2.annotate("", xy=(x[i], YLO * 1.002), xytext=(x[i], YLO * 1.04), arrowprops=dict(arrowstyle="-|>", color=C[per], lw=1.0), zorder=3)
        ax2.text(x[i] + 0.1, YLO * 1.012, f"interval to {lo[i]:.2f}", fontsize=8, color="#4d4d4d", va="bottom", ha="left")
p = P6[(P6.delay == "10min") & (P6.period == "2020-2026")].iloc[0]
ax2.plot([1 + OFF["2020-2026"]], [p.final_sn], marker="D", ms=5, mfc="white", mec="#6b6b6b", mew=1.1, ls="none", zorder=4)
ax2.annotate(f"Monte Carlo outlier;\npost-hoc check {p.final_sn:.2f}x", xy=(1 + OFF["2020-2026"] + 0.06, p.final_sn), xytext=(1.45, 1.38),
             fontsize=8, color="#4d4d4d", va="center", ha="left", arrowprops=dict(arrowstyle="-", color="#9a9a9a", lw=0.7))
ax2.axhline(1.0, color="#bdbdbd", lw=0.8, zorder=1)
ax2.set_xticks(range(4)); ax2.set_xticklabels([l for _, l in delays]); ax2.set_xlim(-0.5, 3.5)
ax2.set_xlabel("Reporting delay")
ax2.set_title("Final v3 beats ETAS by 1.2x to 1.3x at every delay\non the deciding test", loc="left")
for ax in (ax1, ax2):
    ax.set_yscale("log"); ax.set_ylim(YLO, YHI)
    ax.yaxis.set_major_locator(FixedLocator([0.9, 1.0, 1.1, 1.2, 1.3, 1.4])); ax.yaxis.set_minor_locator(NullLocator())
ax1.yaxis.set_major_formatter(FixedFormatter(["0.9x", "1x", "1.1x", "1.2x", "1.3x", "1.4x"]))
panel_letter(ax1, "a"); panel_letter(ax2, "b", dx=-0.05)
# Methods:
# 1. Frozen v3 tests from the pre-registration: ETAS fits and the learned correction use only 2000-2019 data; scored on 1992-1999 (deciding) and 2020-2026 (already seen), 57 subduction zones.
# 2. Gain per M6+ quake = exp(mean point-process log-likelihood difference against strong ETAS fed the same quakes with the same reporting delay).
# 3. Error bars are 95% intervals from 2,000 bootstrap resamples of 13-week blocks.
# 4. Panel a is the primary 1-hour delay: smaller quakes as triggers, then the learned correction, then the blend with basic ETAS and the map.
# 5. Panel b shows the final model at each delay; the open diamond is a post-hoc re-estimate (not pre-registered) of the one result whose expected count blew up in its Monte Carlo estimate.
fig.savefig("forecast_v3_test.png")
plt.close(fig)
import pathlib as _pl
scratch = _pl.Path(os.environ.get("QUAKE_WORKDIR", ".")).absolute() / ".cache"
scratch.mkdir(parents=True, exist_ok=True)
final_w, min_pt = 7.2, 7
found = render_check(fig, final_width_in=final_w, min_pt=min_pt)
findings = {k: v for k, v in found.items() if v}
saved_dpi = round(Image.open("forecast_v3_test.png").info.get("dpi", (0,))[0], 1) or 400
saved_w = round(Image.open("forecast_v3_test.png").size[0] / saved_dpi, 2)
print(f"layout check: {saved_w} in wide (target {final_w} in);", f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")):
    stale.unlink(missing_ok=True)
im = Image.open("forecast_v3_test.png"); w = round(final_w * 100)
im.resize((w, round(im.height * w / im.width))).save(scratch / "whole.png")
for letter, box in panel_crops(fig, dpi=saved_dpi).items():
    Image.open("forecast_v3_test.png").crop(box).save(scratch / f"crop_{letter}.png")
print(f"saved in {scratch}: whole.png", *sorted(p.name for p in scratch.glob("crop_*.png")))

# %% [222] 2026-12-11 14:51 UTC | Redraw the v3 test figure with shorter titles and the cap label off the data, then check its layout
# (helper-library setup for figure styling and paper lookups omitted)
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
from PIL import Image
V3 = os.environ["QUAKE_WORKDIR"] + "/.cache/forecast_v3/final"
R = pd.read_csv(f"{V3}/results_all.csv"); P = pd.read_csv(f"{V3}/posthoc.csv")
R6, P6 = R[R.Mt == 6.0], P[P.Mt == 6.0]
apply_figure_style(sizes=(9, 8, 7))
C = {"1992-1999": "#1f5fa8", "2020-2026": "#9a9a9a"}
MK = {"1992-1999": "o", "2020-2026": "s"}
LAB = {"1992-1999": "1992-1999, deciding test (703 quakes)", "2020-2026": "2020-2026, already seen (511 quakes)"}
OFF = {"1992-1999": -0.13, "2020-2026": 0.13}
YLO, YHI = 0.85, 1.48
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True, gridspec_kw=dict(wspace=0.1))
models = [("S", "Smaller quakes\nas triggers"), ("SG", "+ learned\ncorrection"), ("final", "+ blend\n(final v3)")]
for per in C:
    r = R6[(R6.delay == "1h") & (R6.period == per)].iloc[0]
    x = np.arange(3) + OFF[per]; y = np.array([r[k] for k, _ in models])
    lo = np.array([r[k + "_lo"] for k, _ in models]); hi = np.array([r[k + "_hi"] for k, _ in models])
    ax1.errorbar(x, y, yerr=[y - lo, hi - y], fmt=MK[per], color=C[per], ms=5, lw=1.2, capsize=0, label=LAB[per], zorder=3)
ax1.axhline(1.0, color="#bdbdbd", lw=0.8, zorder=1)
ax1.axhline(1.19, color="#4d4d4d", lw=0.9, ls=":", zorder=2)
ax1.text(-0.42, 1.203, "catalog cap (1.19x)", fontsize=8, color="#4d4d4d", va="bottom", ha="left")
ax1.text(2.42, 1.455, "5x target: far above this scale", fontsize=8, color="#4d4d4d", va="top", ha="right")
ax1.set_xticks(range(3)); ax1.set_xticklabels([l for _, l in models])
ax1.set_xlim(-0.5, 2.5)
ax1.set_ylabel("Gain per M6+ quake over strong ETAS")
ax1.set_title("The learned correction carries the gain\n(1-hour delay)", loc="left")
ax1.legend(loc="lower right", handletextpad=0.3, borderaxespad=0.2)
delays = [("instant", "instant"), ("10min", "10 min"), ("1h", "1 hour"), ("1d", "1 day")]
for per in C:
    rr = R6[R6.period == per].set_index("delay").loc[[d for d, _ in delays]]
    x = np.arange(4) + OFF[per]; y = rr.final.to_numpy(); lo = rr.final_lo.to_numpy(); hi = rr.final_hi.to_numpy()
    lo_draw = np.maximum(lo, YLO * 1.005)
    ax2.errorbar(x, y, yerr=[y - lo_draw, hi - y], fmt=MK[per], color=C[per], ms=5, lw=1.2, capsize=0, zorder=3)
    for i in np.flatnonzero(lo < YLO):
        ax2.annotate("", xy=(x[i], YLO * 1.002), xytext=(x[i], YLO * 1.04), arrowprops=dict(arrowstyle="-|>", color=C[per], lw=1.0), zorder=3)
        ax2.text(x[i] + 0.1, YLO * 1.012, f"interval to {lo[i]:.2f}", fontsize=8, color="#4d4d4d", va="bottom", ha="left")
p = P6[(P6.delay == "10min") & (P6.period == "2020-2026")].iloc[0]
ax2.plot([1 + OFF["2020-2026"]], [p.final_sn], marker="D", ms=5, mfc="white", mec="#6b6b6b", mew=1.1, ls="none", zorder=4)
ax2.annotate(f"Monte Carlo outlier;\npost-hoc check {p.final_sn:.2f}x", xy=(1 + OFF["2020-2026"] + 0.06, p.final_sn), xytext=(1.45, 1.38),
             fontsize=8, color="#4d4d4d", va="center", ha="left", arrowprops=dict(arrowstyle="-", color="#9a9a9a", lw=0.7))
ax2.axhline(1.0, color="#bdbdbd", lw=0.8, zorder=1)
ax2.set_xticks(range(4)); ax2.set_xticklabels([l for _, l in delays]); ax2.set_xlim(-0.5, 3.5)
ax2.set_xlabel("Reporting delay")
ax2.set_title("1.2x to 1.3x at every delay\non the deciding test (final v3)", loc="left")
for ax in (ax1, ax2):
    ax.set_yscale("log"); ax.set_ylim(YLO, YHI)
    ax.yaxis.set_major_locator(FixedLocator([0.9, 1.0, 1.1, 1.2, 1.3, 1.4])); ax.yaxis.set_minor_locator(NullLocator())
ax1.yaxis.set_major_formatter(FixedFormatter(["0.9x", "1x", "1.1x", "1.2x", "1.3x", "1.4x"]))
panel_letter(ax1, "a"); panel_letter(ax2, "b", dx=-0.05)
# Methods:
# 1. Frozen v3 tests from the pre-registration: ETAS fits and the learned correction use only 2000-2019 data; scored on 1992-1999 (deciding) and 2020-2026 (already seen), 57 subduction zones.
# 2. Gain per M6+ quake = exp(mean point-process log-likelihood difference against strong ETAS fed the same quakes with the same reporting delay).
# 3. Error bars are 95% intervals from 2,000 bootstrap resamples of 13-week blocks.
# 4. Panel a is the primary 1-hour delay: smaller quakes as triggers, then the learned correction, then the blend with basic ETAS and the map.
# 5. Panel b shows the final model at each delay; the open diamond is a post-hoc re-estimate (not pre-registered) of the one result whose expected count blew up in its Monte Carlo estimate.
fig.savefig("forecast_v3_test.png")
plt.close(fig)
scratch = pathlib.Path(os.environ.get("QUAKE_WORKDIR", ".")).absolute() / ".cache"
scratch.mkdir(parents=True, exist_ok=True)
final_w, min_pt = 7.2, 7
found = render_check(fig, final_width_in=final_w, min_pt=min_pt)
findings = {k: v for k, v in found.items() if v}
saved_dpi = round(Image.open("forecast_v3_test.png").info.get("dpi", (0,))[0], 1) or 400
saved_w = round(Image.open("forecast_v3_test.png").size[0] / saved_dpi, 2)
print(f"layout check: {saved_w} in wide (target {final_w} in);", f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")):
    stale.unlink(missing_ok=True)
im = Image.open("forecast_v3_test.png"); w = round(final_w * 100)
im.resize((w, round(im.height * w / im.width))).save(scratch / "whole.png")
for letter, box in panel_crops(fig, dpi=saved_dpi).items():
    Image.open("forecast_v3_test.png").crop(box).save(scratch / f"crop_{letter}.png")
print(f"saved in {scratch}: whole.png", *sorted(p.name for p in scratch.glob("crop_*.png")))

# %% [223] 2026-12-11 14:52 UTC | Confirm what caused the 121-nat block at 10 minutes on 2020-2026 (largest control weight and its makeup)
import os, sys, pickle
import numpy as np, pandas as pd
V3 = os.environ["QUAKE_WORKDIR"] + "/.cache/forecast_v3/final"
for p in ["forecast_v3", "forecast_v2"]:
    if p not in sys.path: sys.path.insert(0, p)
import learned as lr, final_run as fr
Gd = pickle.load(open(f"{V3}/G_10min.pkl", "rb")); D = pd.read_pickle(f"{V3}/test_2020-2026_10min.pkl")
f = lr.f_of(Gd["model"], Gd["K"], D)
T1, T2 = fr.PERIODS["2020-2026"]; edges = fr.block_bounds(T1, T2)
c = D[~D.is_target].copy(); c["w"] = c.Lam_over_n * c.ratio * np.exp(f[c.index.to_numpy()] + Gd["alpha"])
c["blk"] = np.searchsorted(edges, c.t.to_numpy(), side="right") - 1
top = c.sort_values("w", ascending=False).head(3)
D0 = pd.Timestamp("1990-01-01")
print(top[["zone", "t", "la", "lo", "Lam_over_n", "ratio", "w", "blk"]].assign(date=[(D0 + pd.Timedelta(days=float(x))).strftime("%Y-%m-%d %H:%M") for x in top.t]).to_string())
b = int(top.blk.iloc[0]); cb = c[c.blk == b]
print("block", b, "controls", len(cb), "| sum of weights", round(cb.w.sum(), 1), "| top control's share", round(top.w.iloc[0] / cb.w.sum(), 3),
      "| median ratio in block", round(float(cb.ratio.median()), 3))

# %% [224] 2026-12-11 15:27 UTC | Inspect zone catalogs, fits and completeness tables
import os
os.environ["OMP_NUM_THREADS"] = "1"
import sys, pickle, json
import numpy as np, pandas as pd
W = os.environ["QUAKE_WORKDIR"]
g = {}; exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
V3 = f"{W}/.cache/forecast_v3"
A = pickle.load(open(f"{V3}/zone_m40.pkl", "rb"))
ZN = g["ZN"]
z0 = ZN[0]
print(len(ZN), z0, A[z0].columns.tolist(), A[z0].dtypes.to_dict())
print(A[z0].head(3))
print("A t range", min(A[z].t.min() for z in ZN), max(A[z].t.max() for z in ZN), "n total", sum(len(A[z]) for z in ZN))
ev = g["zone_events"](z0)
print("zone_events cols", ev.columns.tolist(), "t range", ev.t.min(), ev.t.max(), "minmag", ev.magnitude.min())
FITS0 = pickle.load(open(f"{V3}/fits_2000_2009.pkl", "rb"))
print("FITS0 keys", list(FITS0[z0].keys()))
print("mc mismatches FITS0 vs ZMC:", sum(abs(FITS0[z]["mc"] - g["ZMC"][z]) > 1e-9 for z in ZN))
print("ZMC values", pd.Series(g["ZMC"]).value_counts().to_dict())
a = pd.concat([A[z].assign(zone=z) for z in ZN])
for lo_, hi_ in [(-2557, 730), (3652, 10957)]:
    s = a[(a.t >= lo_) & (a.t < hi_)]
    print(lo_, hi_, "n", len(s), "share with sub-0.1 magnitude precision", round(float(np.mean(np.abs(s.magnitude * 10 - np.round(s.magnitude * 10)) > 1e-6)), 4))
print("dup ids across zones (all):", a.id.duplicated().sum())

# %% [225] 2026-12-11 15:27 UTC | Validate h2h harness on 2010-2019 development data against v3 recorded numbers
exec(open("forecast_v4/h2h/validate_dev.py").read())

# %% [226] 2026-12-11 15:27 UTC | Smoke test of the base adapter and the new control sampler on two zones
import os
os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, pickle, time
t0 = time.time()
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0, "forecast_v4/corr")
W = os.environ["QUAKE_WORKDIR"]; V3 = f"{W}/.cache/forecast_v3"
g = {}
exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
import corr as cr
import ceiling as cg
print(f"imports {time.time()-t0:.0f} s", flush=True)
ZN = g["ZN"]
FITS0 = pickle.load(open(f"{V3}/fits_2000_2009.pkl", "rb"))
A = pickle.load(open(f"{V3}/zone_m40.pkl", "rb"))
SS = json.load(open(f"{V3}/step6_S_settings.json"))
FT = pickle.load(open(f"{V3}/steps345_fits.pkl", "rb"))
print("F3:", FT["F3"], "| step6:", SS, flush=True)
sz = sorted([(len(A[z]), z) for z in ZN])
zs = [sz[5][1], sz[-1][1]]
print("test zones:", zs, [len(A[z]) for z in zs], "sorted:", all(np.all(np.diff(A[z].t.to_numpy()) >= 0) for z in ZN), flush=True)
t1 = time.time()
with threadpool_limits(1):
    BASES = cr.dev_bases(g, A, FITS0, SS["s"], SS["kappa"], zones=zs)
print(f"bases {time.time()-t1:.1f} s", flush=True)
for z in zs:
    S, B = BASES[z]
    t1 = time.time()
    rng = np.random.default_rng(1)
    C = cr.sample_controls(S, cr.FIT1, cr.FIT2, 1/24, 20.0, rng)
    t2 = time.time()
    print(z, "n parents main/sub:", S.zm.t.size, S.zm.sub["t"].size, f"Lam={C['Lam']:.1f} Lbg={C['Lbg']:.1f} Ltr={C['Ltr']:.1f} n_req={C['n_req']} n={C['t'].size}",
          f"sample {t2-t1:.1f} s", flush=True)
    # yearly check
    edges = np.array([cr.FIT1] + [cr.td(f"{y}-01-01") for y in range(2001, 2010)] + [cr.FIT2])
    E = np.diff(S.comp_bounds(edges, 1/24))
    N = np.bincount(np.clip(np.searchsorted(edges, C["t"], side="right") - 1, 0, edges.size - 2), minlength=edges.size - 1)
    print("  yearly ratio counts/r / E:", np.round(N / 20.0 / E, 3), flush=True)
    for si in (-1, 0, 1):
        print("  src", si, (C["src"] == si).sum() / 20.0, flush=True)
    zm = S.zm
    print("  analytic bg, main, sub:", zm.bg_day * (cr.FIT2 - cr.FIT1), S.kappa * zm.comp_window(cr.FIT1, cr.FIT2, 1/24), S.kappa * S.s * zm.comp_window(cr.FIT1, cr.FIT2, 1/24, which="sub"), flush=True)
    t1 = time.time()
    mu, lam = S.parts(C["t"][:2000], C["la"][:2000], C["lo"][:2000], 1/24)
    print(f"  rate at 2000 controls {time.time()-t1:.1f} s; median log10 lam {np.median(np.log10(lam)):.2f}", flush=True)
print(f"total {time.time()-t0:.0f} s")

# %% [227] 2026-12-11 15:27 UTC | Build development bases, rows from the new sampler, sampler check and exact S over B
exec(open("forecast_v4/corr/dev_build.py").read())

# %% [228] 2026-12-11 15:28 UTC | Check that the compute service runs
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
import etas
print(etas.__file__)
print(sys.executable)
print(os.environ.get("QUAKE_WORKDIR"))

# %% [229] 2026-12-11 15:28 UTC | Validate h2h harness on 2010-2019 development data against v3 recorded numbers
exec(open("forecast_v4/h2h/validate_dev.py").read())

# %% [230] 2026-12-11 15:28 UTC | 1983-1991 readiness: counts, coverage flags, magnitude types, feature build for three zones (no scoring)
exec(open("forecast_v4/h2h/readiness_1983.py").read())

# %% [231] 2026-12-11 15:29 UTC | 1983-1991 readiness: counts, coverage flags, magnitude types, feature build for three zones (no scoring)
exec(open("forecast_v4/h2h/readiness_1983.py").read())

# %% [232] 2026-12-11 15:30 UTC | Show per-zone readiness table, validation diffs, feature shifts, magnitude types
import os
import pandas as pd, numpy as np
OUT = f"{os.environ['QUAKE_WORKDIR']}/.cache/forecast_v4/h2h"
ZT = pd.read_csv(f"{OUT}/readiness_zones.csv")
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 80); pd.set_option("display.max_columns", 30)
cols = ["zone", "mc", "n_m6_1983-1991", "n_mc_1983-1991", "n_mc_1973-1982", "rate_ratio_mc", "rate_ratio_m6", "rate_ratio_sub",
        "maxc_1983-1991", "maxc_2000-2019", "b_1983-1991", "b_se_1983-1991", "b_2000-2019", "years_without_mc_quake_1983_1991"]
print(ZT[cols].sort_values("rate_ratio_mc").round(2).to_string(index=False))
V = pd.read_csv(f"{OUT}/validation_dev.csv"); print(V[["quantity", "max_abs_diff"]].to_string(index=False))
print(pd.read_csv(f"{OUT}/readiness_feature_shift.csv", index_col=0).head(12).round(2))
print(pd.read_csv(f"{OUT}/readiness_magtypes.csv", index_col=0).round(3))

# %% [233] 2026-12-11 15:30 UTC | Fit the correction on 2000-2009 rows and score on 2010-2019 for four feature sets
import sys
sys.path.insert(0, "forecast_v4/corr")
import corr as cr
NOTE = "first round: new sampler, tiny trees; feature groups"
VARIANTS = [("tiny_baseline", (), cr.TINY, 5.0),
            ("tiny_fine", ("fine",), cr.TINY, 5.0),
            ("tiny_seq", ("seq",), cr.TINY, 5.0),
            ("tiny_fine_seq", ("fine", "seq"), cr.TINY, 5.0)]
exec(open("forecast_v4/corr/dev_fit.py").read())

# %% [234] 2026-12-11 15:31 UTC | Build development B terms and reproduce S over B
import os, sys, time, pickle
os.environ["OMP_NUM_THREADS"] = "1"
from threadpoolctl import threadpool_limits
sys.path.insert(0, "forecast_v4/be")
import numpy as np, pandas as pd
import belib as bl

with threadpool_limits(1):
    g, A, FITS0 = bl.load_data()
    ZN = g["ZN"]
    wk = bl.weeks(); edges = np.r_[wk, wk[-1] + 7.0]
    t0 = time.time(); DEV = {}
    for z in ZN:
        zm = bl.model_B_dev(g, A, FITS0, z)
        qt, qla, qlo, qm = bl.targets(g, z)
        r = dict(qt=qt, qla=qla, qlo=qlo, qm=qm, mu=zm.mu(qla, qlo),
                 tm=zm.trig(qt, qla, qlo, bl.DL, which="main"), ts=zm.trig(qt, qla, qlo, bl.DL, which="sub"),
                 bgw=zm.bg_day * 7.0 * np.ones(wk.size),
                 cm=np.diff(zm.comp_bounds(edges, bl.DL, which="main")), cs=np.diff(zm.comp_bounds(edges, bl.DL, which="sub")),
                 mc=zm.mc, beta=zm.beta)
        DEV[z] = r
    print(f"B dev terms for {len(ZN)} zones in {time.time()-t0:.0f} s; M6+ targets {sum(len(DEV[z]['qt']) for z in ZN)}", flush=True)
    pickle.dump(DEV, open(f"{bl.CACHE}/dev_B_terms.pkl", "wb"))
    # reproduce S over B (forecast_v3 steps345: s = 0.27668, kappa = 0.83365)
    s, kap = 0.27668434200383557, 0.8336500751449236
    D = np.zeros(wk.size); N = np.zeros(wk.size)
    for z in ZN:
        r = DEV[z]
        lb = r["mu"] + r["tm"]; ls = r["mu"] + kap * (r["tm"] + s * r["ts"])
        EB = r["bgw"] + r["cm"]; ES = r["bgw"] + kap * (r["cm"] + s * r["cs"])
        d, n = bl.zone_terms(g, z, ls, lb, ES, EB, r["qt"])
        D += d; N += n
    print("S over B:", bl.block_ci(D, N))

# %% [235] 2026-12-11 15:32 UTC | Re-run 1983-1991 readiness with tiered coverage flags and print the markdown
exec(open("forecast_v4/h2h/readiness_1983.py").read())
print("=" * 40)
print(open(md_path).read())

# %% [236] 2026-12-11 15:32 UTC | Dry run of the one-call head-to-head driver with v3 models on 2010-2019 (in-sample pipeline check)
PERIOD = "dev_2010_2019"; DELAY = 1 / 24; ALLOW_TEST = False; TAG = "dryrun"
exec(open("forecast_v4/h2h/run_test.py").read())

# %% [237] 2026-12-11 15:32 UTC | Estimate short-term aftershock incompleteness curve on 2000-2009
import os, sys, time, pickle
os.environ["OMP_NUM_THREADS"] = "1"
from threadpoolctl import threadpool_limits
sys.path.insert(0, "forecast_v4/be")
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtr
import belib as bl

g, A, FITS0 = bl.load_data()
ZN = g["ZN"]

def collect(T1, T2, Mmain=6.0, win=30.0):
    rows = []
    for z in ZN:
        a = A[z].sort_values("t")
        t = a.t.to_numpy(); m = np.round(a.magnitude.to_numpy(), 1)
        mc = FITS0[z]["mc"]; beta = g["BETA"][z]
        big = np.nonzero((m >= Mmain - 0.05) & (t >= T1 - win) & (t < T2))[0]
        if big.size == 0: continue
        # events in [T1, T2) with m >= mc that follow at least one big quake within win days
        sel = np.nonzero((t >= T1) & (t < T2) & (m >= mc - 0.05))[0]
        for i in sel:
            prev = big[(t[big] < t[i]) & (t[big] >= t[i] - win)]
            if prev.size == 0: continue
            rows.append(dict(zone=z, i=i, t=t[i], m=m[i], mc=mc, beta=beta,
                             Mk=m[prev].tolist(), dtk=(t[i] - t[prev]).tolist()))
    return rows

with threadpool_limits(1):
    R = collect(bl.FIT1, bl.FIT2)
print("events after M6+ quakes (30 d window), 2000-2009:", len(R))
m = np.array([r["m"] for r in R]); m0 = np.array([r["mc"] for r in R]) - 0.05; be = np.array([r["beta"] for r in R])
# pad mainshock lists
K = max(len(r["Mk"]) for r in R)
Mk = np.full((len(R), K), -np.inf); lg = np.zeros((len(R), K))
for i, r in enumerate(R):
    Mk[i, :len(r["Mk"])] = r["Mk"]; lg[i, :len(r["dtk"])] = np.log10(np.maximum(r["dtk"], 1e-6))

def nll(x):
    G, H, ls = x; s = np.exp(ls)
    mu = np.max(Mk - G - H * lg, axis=1)
    lp = log_ndtr((m - mu) / s)
    Z = ndtr((m0 - mu) / s) + np.exp(-be * (mu - m0) + 0.5 * be**2 * s**2) * (1 - ndtr((m0 - mu) / s + be * s))
    return -np.sum(lp - np.log(Z))

best = None
for G0 in (2.0, 3.0, 4.0):
    for H0 in (0.5, 1.0):
        r = minimize(nll, [G0, H0, np.log(0.2)], method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-6, maxiter=4000))
        if best is None or r.fun < best.fun: best = r
G, H, s = best.x[0], best.x[1], np.exp(best.x[2])
print(f"soft detection fit: G={G:.3f} H={H:.3f} sigma={s:.3f} nll={best.fun:.2f}; no-incompleteness nll={nll([20.0, 0.0, np.log(0.2)]):.2f}")
# empirical look: fraction of events of m in [mc, mc+0.3) among m>=mc by time-since-M7+ bins
dt_min = np.array([min([d for d, M in zip(r['dtk'], r['Mk']) if M >= 6.95] or [np.inf]) for r in R])
Mmax = np.array([max([M for d, M in zip(r['dtk'], r['Mk']) if M >= 6.95] or [0]) for r in R])
for lo_, hi_ in [(0, 1/24), (1/24, 0.25), (0.25, 1), (1, 3), (3, 10), (10, 30)]:
    k = (dt_min >= lo_) & (dt_min < hi_)
    frac = np.mean(m[k] - m0[k] < 0.3) if k.sum() else np.nan
    print(f"after M7+: dt in [{lo_:.3f},{hi_:.0f}) d: n={k.sum():5d}  share within 0.3 of mc={frac:.3f}  mean excess={np.mean(m[k]-m0[k]) if k.sum() else np.nan:.3f}")
pickle.dump(dict(G=G, H=H, sigma=s, nll=best.fun, n=len(R), period="2000-2009"), open(f"{bl.CACHE}/stai_fit_2000_2009.pkl", "wb"))

# %% [238] 2026-12-11 15:32 UTC | Development round 2: lean feature sets, model sizes and training magnitude
import sys
sys.path.insert(0, "forecast_v4/corr")
import corr as cr
NOTE = "round 2: lean sets, model sizes, training magnitude; paired ratios against tiny_baseline"
T = cr.TINY
VARIANTS = [dict(name="tiny_baseline"),
            dict(name="tiny_fine", groups=("fine",)),
            dict(name="tiny_seq", groups=("seq",)),
            dict(name="tiny_fine_seq", groups=("fine", "seq")),
            dict(name="tiny_lean", drop="lean"),
            dict(name="tiny_lean_strict", drop="lean_strict"),
            dict(name="tiny_iter200", params=dict(T, max_iter=200)),
            dict(name="tiny_slow", params=dict(T, learning_rate=0.025, max_iter=200)),
            dict(name="micro", params=dict(T, max_leaf_nodes=4, max_iter=150, min_samples_leaf=500)),
            dict(name="small", params=dict(learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1.0)),
            dict(name="tiny_mt55", mt=5.5)]
exec(open("forecast_v4/corr/dev_fit.py").read())

# %% [239] 2026-12-11 15:33 UTC | Fit soft-detection incompleteness with free b-value
import os, sys, time, pickle
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, "forecast_v4/be")
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtr
import belib as bl

g, A, FITS0 = bl.load_data()
ZN = g["ZN"]

def collect(T1, T2, Mmain=6.0, win=30.0):
    rows = []
    for z in ZN:
        a = A[z].sort_values("t")
        t = a.t.to_numpy(); m = np.round(a.magnitude.to_numpy(), 1)
        mc = FITS0[z]["mc"]
        big = np.nonzero((m >= Mmain - 0.05) & (t >= T1 - win) & (t < T2))[0]
        sel = np.nonzero((t >= T1) & (t < T2) & (m >= mc - 0.05))[0]
        for i in sel:
            prev = big[(t[big] < t[i]) & (t[big] >= t[i] - win)]
            if prev.size == 0: continue
            rows.append((m[i], mc, m[prev], t[i] - t[prev]))
    return rows

R = collect(bl.FIT1, bl.FIT2)
m = np.array([r[0] for r in R]); m0 = np.array([r[1] for r in R]) - 0.05
K = max(len(r[2]) for r in R)
Mk = np.full((len(R), K), -np.inf); lg = np.zeros((len(R), K))
for i, r in enumerate(R):
    Mk[i, :len(r[2])] = r[2]; lg[i, :len(r[3])] = np.log10(np.maximum(r[3], 1e-6))

def nll(x, s=None):
    G, H, lb = x[:3]; be = np.exp(lb); s = np.exp(x[3]) if s is None else s
    mu = np.max(Mk - G - H * lg, axis=1)
    lp = log_ndtr((m - mu) / s)
    a1 = (m0 - mu) / s
    Z = ndtr(a1) + np.exp(np.clip(-be * (mu - m0) + 0.5 * be**2 * s**2, -700, 700)) * (1 - ndtr(a1 + be * s))
    return -np.sum(np.log(be) - be * (m - m0) + lp - np.log(Z))

# GR only
r0 = minimize(lambda x: nll([30.0, 0.0, x[0]], s=0.2), [np.log(2.3)], method="Nelder-Mead")
print(f"GR only: beta={np.exp(r0.x[0]):.3f} (b={np.exp(r0.x[0])/np.log(10):.3f}) nll={r0.fun:.2f}")
for s_fix in (0.1, 0.2, 0.3):
    best = None
    for G0 in (2.0, 3.0, 4.0):
        for H0 in (0.5, 1.0, 1.5):
            r = minimize(lambda x: nll(x, s=s_fix), [G0, H0, r0.x[0]], method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-6, maxiter=4000))
            if best is None or r.fun < best.fun: best = r
    G, H, be = best.x[0], best.x[1], np.exp(best.x[2])
    print(f"sigma={s_fix}: G={G:.3f} H={H:.3f} beta={be:.3f} nll={best.fun:.2f} (dLL vs GR {r0.fun-best.fun:.1f}); "
          f"mc50 after M8 at 1h={8-G+H*np.log10(24):.2f}, at 6h={8-G+H*np.log10(4):.2f}, 1d={8-G:.2f}; after M7 at 1h={7-G+H*np.log10(24):.2f}")
best = None
for G0 in (2.0, 3.0, 4.0):
    for H0 in (0.5, 1.0, 1.5):
        r = minimize(nll, [G0, H0, r0.x[0], np.log(0.2)], method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-6, maxiter=8000))
        if best is None or r.fun < best.fun: best = r
G, H, be, s = best.x[0], best.x[1], np.exp(best.x[2]), np.exp(best.x[3])
print(f"free sigma: G={G:.3f} H={H:.3f} beta={be:.3f} sigma={s:.3f} nll={best.fun:.2f}")
# empirical by mainshock size: share of small (m - m0 < 0.3) by time after the largest preceding M>=6.95 quake
for Mlo, Mhi in [(6.95, 7.45), (7.45, 7.95), (7.95, 9.5)]:
    out = []
    for lo_, hi_ in [(0, 1/24), (1/24, 0.25), (0.25, 1), (1, 3), (3, 30)]:
        sel = []
        for i, r in enumerate(R):
            kk = (r[2] >= Mlo) & (r[2] < Mhi)
            if kk.any():
                d = r[3][kk].min()
                if lo_ <= d < hi_: sel.append(i)
        sel = np.array(sel, int)
        out.append(f"[{lo_:.2f},{hi_:.2f}) n={sel.size} sh={np.mean(m[sel]-m0[sel] < 0.3) if sel.size else np.nan:.2f}")
    print(f"M{Mlo:.1f}-{Mhi:.1f}: " + "; ".join(out))

# %% [240] 2026-12-11 15:35 UTC | Check that the var-mode fit reproduces the 2000-2009 refits
import os, sys, time, pickle, json
os.environ["OMP_NUM_THREADS"] = "1"
from threadpoolctl import threadpool_limits
sys.path.insert(0, "forecast_v4/be")
import numpy as np, pandas as pd
import belib as bl, betvc as tv

g, A, FITS0 = bl.load_data()
ZN = g["ZN"]
def pj_of(z):
    return json.load(open(f"{g['FITS']}/parameters_{g['safe'](z)}_freebg_full.json"))

# 1) sanity: no time-varying completeness must reproduce the 2000-2009 refits
t0 = time.time(); worst = 0.0
with threadpool_limits(1):
    for z in ZN[:6]:
        pj = pj_of(z); cat = pd.read_csv(pj["fn_catalog"], parse_dates=["time"])
        zz = tv.zone_var(cat, g["zones"][z]["coords"], pj["mc"], None, None, "2010-01-01 00:00:00", bw_sq=pj["bw_sq"], delta_m=pj["delta_m"])
        th0 = {k: v for k, v in pj["final_parameters"].items() if v is not None}
        r = tv.fit_var(zz, th0)
        f0 = FITS0[z]
        dth = max(abs(r["theta"][k] - f0["theta"][k]) for k in ("log10_k0", "a", "log10_c", "omega", "log10_tau", "log10_d", "gamma", "rho"))
        dp = np.nanmax(np.abs(r["P_background"] - f0["pbg"]))
        worst = max(worst, dth)
        print(f"{z}: max |dtheta| {dth:.2e}, max |dPbg| {dp:.2e}, beta {zz.beta:.4f} vs {f0['beta']:.4f}, iters {r['iterations']} vs {f0['n_iter']}", flush=True)
print(f"sanity done in {time.time()-t0:.0f} s; worst {worst:.2e}")
print("fn_catalog example:", pj_of(ZN[0])["fn_catalog"])

# %% [241] 2026-12-11 15:35 UTC | Check that the var-mode fit reproduces the 2000-2009 refits
import os, sys, time, pickle, json
os.environ["OMP_NUM_THREADS"] = "1"
from threadpoolctl import threadpool_limits
sys.path.insert(0, "forecast_v4/be")
import numpy as np, pandas as pd
import belib as bl, betvc as tv

g, A, FITS0 = bl.load_data()
ZN = g["ZN"]
def pj_of(z):
    return json.load(open(f"{g['FITS']}/parameters_{g['safe'](z)}_freebg_full.json"))

t0 = time.time(); worst = 0.0
with threadpool_limits(1):
    for z in ZN[:6]:
        pj = pj_of(z); cat = pd.read_csv(pj["fn_catalog"], parse_dates=["time"])
        zz = tv.zone_var(cat, g["zones"][z]["coords"], pj["mc"], None, None, "2010-01-01 00:00:00", bw_sq=pj["bw_sq"], delta_m=pj["delta_m"])
        th0 = {k: v for k, v in pj["final_parameters"].items() if v is not None}
        r = tv.fit_var(zz, th0)
        f0 = FITS0[z]
        dth = max(abs(r["theta"][k] - f0["theta"][k]) for k in ("log10_k0", "a", "log10_c", "omega", "log10_tau", "log10_d", "gamma", "rho"))
        dp = np.nanmax(np.abs(r["P_background"] - f0["pbg"]))
        worst = max(worst, dth)
        print(f"{z}: max |dtheta| {dth:.2e}, max |dPbg| {dp:.2e}, beta {zz.beta:.4f} vs {f0['beta']:.4f}, iters {r['iterations']} vs {f0['n_iter']}", flush=True)
print(f"sanity done in {time.time()-t0:.0f} s; worst {worst:.2e}")
print("fn_catalog example:", pj_of(ZN[0])["fn_catalog"])

# %% [242] 2026-12-11 15:35 UTC | Regenerate 1983-1991 readiness markdown with run instructions
exec(open("forecast_v4/h2h/readiness_1983.py").read())
txt = open(md_path).read()
print(txt[txt.index("## Running the final test"):])

# %% [243] 2026-12-11 15:36 UTC | Fit strong ETAS with time-varying completeness and score on 2010-2019
import os, sys, time, pickle, json
os.environ["OMP_NUM_THREADS"] = "1"
from threadpoolctl import threadpool_limits
sys.path.insert(0, "forecast_v4/be")
import numpy as np, pandas as pd
import belib as bl, betvc as tv

g, A, FITS0 = bl.load_data()
ZN = g["ZN"]
print("NaN in FITS0 pbg:", sum(int(np.isnan(FITS0[z]["pbg"]).sum()) for z in ZN))
DEV = pickle.load(open(f"{bl.CACHE}/dev_B_terms.pkl", "rb"))
wk = bl.weeks(); edges = np.r_[wk, wk[-1] + 7.0]

VARIANTS = {"s02q2": (5.623 - 0.4, 1.395), "s01q2": (5.505 - 0.2, 1.249), "s03q2": (5.720 - 0.6, 1.541), "helm": (4.5, 0.75)}
res = {}
with threadpool_limits(1):
    for name, (G, H) in VARIANTS.items():
        t0 = time.time(); FT = {}; D = np.zeros(wk.size); N = np.zeros(wk.size); drop_fit = 0; drop_par = 0
        for z in ZN:
            f = tv.fit_zone(g, z, G, H)
            FT[z] = f; drop_fit += f["n_dropped"]
            main, sub = bl.dev_parents(g, A, z, f["mc"])
            zm = tv.model_from_fit(g, z, f, main)
            drop_par += zm.n_dropped_parents
            r = DEV[z]
            lam = zm.rate(r["qt"], r["qla"], r["qlo"], bl.DL)
            E = zm.expected(edges, bl.DL)
            d, n = bl.zone_terms(g, z, lam, r["mu"] + r["tm"], E, r["bgw"] + r["cm"], r["qt"])
            D += d; N += n
        gain, ci = bl.block_ci(D, N)
        res[name] = dict(G=G, H=H, gain=gain, lo=ci[0], hi=ci[1], drop_fit=drop_fit, drop_par=drop_par)
        pickle.dump(FT, open(f"{bl.CACHE}/fits_tvc_{name}_2000_2009.pkl", "wb"))
        print(f"{name}: G={G:.3f} H={H:.3f}: TVC over B {gain:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]; dropped {drop_fit} fit events, {drop_par} parents; {time.time()-t0:.0f} s", flush=True)
pd.DataFrame(res).T.to_csv(f"{bl.CACHE}/dev_tvc_variants.csv")

# %% [244] 2026-12-11 15:36 UTC | Re-run harness validation on 2010-2019 with the final code, plus merge round trip
exec(open("forecast_v4/h2h/validate_dev.py").read())

# %% [245] 2026-12-11 15:36 UTC | Re-run harness validation after per-model noise seeding
exec(open("forecast_v4/h2h/validate_dev.py").read())

# %% [246] 2026-12-11 15:37 UTC | Re-score saved dry-run inputs with the final harness code
import os, sys, importlib
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, "forecast_v4/h2h")
import h2h; importlib.reload(h2h)
OUT = f"{os.environ['QUAKE_WORKDIR']}/.cache/forecast_v4/h2h"
stem = f"{OUT}/h2h_dryrun_dev_2010_2019_1h"
inp = h2h.load_inputs(f"{stem}_inputs.pkl")
res = h2h.score_h2h(inp)
res.to_csv(f"{stem}.csv", index=False)
r = res[(res.model == "final") & (res.ref == "B") & (res.Mt == 6.0)]
print(list(inp.models), len(inp.targets), inp.nb)
print(r[["score", "gain", "lo", "hi", "zones_won", "zones_with_targets", "mc_se_nats_per_quake"]].round(4).to_string(index=False))
print(res.columns.tolist())

# %% [247] 2026-12-11 15:37 UTC | Import check of the final harness module
import sys, importlib
sys.path.insert(0, "forecast_v4/h2h")
import h2h; importlib.reload(h2h)
e = h2h.block_bounds(*h2h.TEST_WINDOWS["1983-1991"])
print(len(e) - 1, e[-1] - e[-2], [k for k in dir(h2h) if not k.startswith("_")])

# %% [248] 2026-12-11 15:37 UTC | Add relative long-term counts to the rows and test split lean drops
import os
os.environ["OMP_NUM_THREADS"] = "1"
import sys, pickle, time
import numpy as np, pandas as pd
sys.path.insert(0, "forecast_v4/corr")
W = os.environ["QUAKE_WORKDIR"]; V3 = f"{W}/.cache/forecast_v3"; OUT = f"{W}/.cache/forecast_v4/corr"
g = {}
exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
import corr as cr
ZN = g["ZN"]
A = pickle.load(open(f"{V3}/zone_m40.pkl", "rb"))
CATS = {z: cr.zone_cats(A, z) for z in ZN}
t0 = time.time()
for nm in ("dev_train", "dev_eval"):
    D = pd.read_pickle(f"{OUT}/{nm}.pkl")
    D = cr.add_rel(D, CATS, ZN, 1.0 / 24.0)
    D.to_pickle(f"{OUT}/{nm}.pkl")
    rc = [c for c in D.columns if c.startswith("rel_")]
    print(nm, len(D), len(rc), D[rc].describe().loc[["mean", "min", "max"]].round(2).iloc[:, :4].to_string(), flush=True)
print(f"{time.time()-t0:.0f} s", flush=True)
T = cr.TINY
NOTE = "round 3: which part of the lean drop costs; catalogue-relative long-term counts"
VARIANTS = [dict(name="tiny_lean_counts", drop="lean_counts"),
            dict(name="tiny_lean_rest", drop="lean_rest"),
            dict(name="tiny_rel", groups=("rel",)),
            dict(name="tiny_lean_rel", groups=("rel",), drop="lean")]
exec(open("forecast_v4/corr/dev_fit.py").read())

# %% [249] 2026-12-11 15:37 UTC | Rebuild development rows with a second set of control seeds for the noise check
TAG = "_s2"; SEED_TR = 2100; SEED_EV = 3100
exec(open("forecast_v4/corr/dev_build.py").read())

# %% [250] 2026-12-11 15:39 UTC | Fit smaller-quake settings on top of TVC and score on 2010-2019
import os, sys, time, pickle, json
os.environ["OMP_NUM_THREADS"] = "1"
from threadpoolctl import threadpool_limits
sys.path.insert(0, "forecast_v4/be")
import numpy as np, pandas as pd
import belib as bl, betvc as tv
import steps345 as s5

g, A, FITS0 = bl.load_data()
ZN = g["ZN"]
DEV = pickle.load(open(f"{bl.CACHE}/dev_B_terms.pkl", "rb"))
FT = pickle.load(open(f"{bl.CACHE}/fits_tvc_s02q2_2000_2009.pkl", "rb"))
wk = bl.weeks(); edges = np.r_[wk, wk[-1] + 7.0]

t0 = time.time()
P = {0.0: [], bl.DL: []}; Ustat = []; ZMs = {}
with threadpool_limits(1):
    for z in ZN:
        f = FT[z]
        main, sub = bl.dev_parents(g, A, z, f["mc"])
        zm = tv.model_from_fit(g, z, f, main, sub)
        ZMs[z] = zm
        pm = zm.ps["main"]
        k = (pm.t >= bl.FIT1) & (pm.t < bl.FIT2)
        qt, qla, qlo = pm.t[k], pm.la[k], pm.lo[k]
        mu = zm.mu(qla, qlo)
        for dl in (0.0, bl.DL):
            U = tv.unobserved(zm, f, main["t"], main["m"], bl.FIT1, bl.FIT2, delay=dl)
            cb = zm.comp_bounds([bl.FIT1, bl.FIT2], dl, which="main"); cs = zm.comp_bounds([bl.FIT1, bl.FIT2], dl, which="sub")
            P[dl].append(dict(mu=mu, tm=zm.trig(qt, qla, qlo, dl, which="main"), ts=zm.trig(qt, qla, qlo, dl, which="sub"),
                              bgL=zm.bg_day * (bl.FIT2 - bl.FIT1) - U["bg"], cm=cb[1] - cb[0] - U["main"], cs=cs[1] - cs[0] - U["sub"]))
            if dl == 0.0:
                Ustat.append((U["bg"], U["main"], U["sub"], zm.bg_day * (bl.FIT2 - bl.FIT1), cb[1] - cb[0], cs[1] - cs[0]))
print(f"fit terms {time.time()-t0:.0f} s; unobserved/expected totals (bg, main, sub):",
      np.round(np.sum(Ustat, axis=0), 1), flush=True)
SK = {}
for dl in (0.0, bl.DL):
    SK[dl] = s5.fit_sub(P[dl])
    print(f"delay {dl*24:.0f} h: s={SK[dl]['s']:.4f} kappa={SK[dl]['kappa']:.4f} dll={SK[dl]['dll']:.1f}", flush=True)
    # kappa alone (no sub) under the same likelihood
    from scipy.optimize import minimize_scalar
    nll = lambda lk: -sum(np.sum(np.log(p["mu"] + np.exp(lk) * p["tm"])) - (p["bgL"] + np.exp(lk) * p["cm"]) for p in P[dl])
    rk = minimize_scalar(nll, bounds=(-1.5, 1.5), method="bounded")
    SK[dl]["kappa_only"] = float(np.exp(rk.x))
    print(f"   kappa only (no smaller quakes): {np.exp(rk.x):.4f}", flush=True)

# development scores on 2010-2019 at 1 hour
def score(sv, kap, use_sub=True):
    D = np.zeros(wk.size); N = np.zeros(wk.size)
    for z in ZN:
        zm = ZMs[z]; r = DEV[z]
        tm = zm.trig(r["qt"], r["qla"], r["qlo"], bl.DL, which="main"); ts = zm.trig(r["qt"], r["qla"], r["qlo"], bl.DL, which="sub")
        lam = zm.mu(r["qla"], r["qlo"]) + kap * (tm + (sv * ts if use_sub else 0.0))
        cm = np.diff(zm.comp_bounds(edges, bl.DL, which="main")); cs = np.diff(zm.comp_bounds(edges, bl.DL, which="sub"))
        E = zm.bg_day * 7.0 + kap * (cm + (sv * cs if use_sub else 0.0))
        d, n = bl.zone_terms(g, z, lam, r["mu"] + r["tm"], E, r["bgw"] + r["cm"], r["qt"])
        D += d; N += n
    return bl.block_ci(D, N), D, N

rows = []
with threadpool_limits(1):
    for name, sv, kap, us in [("TVC", 0.0, 1.0, False), ("TVC+S(instant fit)", SK[0.0]["s"], SK[0.0]["kappa"], True),
                              ("TVC+S(1h fit)", SK[bl.DL]["s"], SK[bl.DL]["kappa"], True),
                              ("TVC+kappa(1h fit)", 0.0, SK[bl.DL]["kappa_only"], False),
                              ("TVC+S(v3 global s,kappa)", 0.27668434200383557, 0.8336500751449236, True)]:
        (gain, ci), D, N = score(sv, kap, us)
        rows.append(dict(variant=name, s=sv, kappa=kap, gain=gain, lo=ci[0], hi=ci[1]))
        print(f"{name}: s={sv:.4f} kappa={kap:.4f}: over B {gain:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]", flush=True)
pd.DataFrame(rows).to_csv(f"{bl.CACHE}/dev_tvc_S.csv", index=False)
pickle.dump(SK, open(f"{bl.CACHE}/tvc_S_settings_2000_2009.pkl", "wb"))

# %% [251] 2026-12-11 15:39 UTC | Refit the main variants on the second control-seed set
import sys
sys.path.insert(0, "forecast_v4/corr")
import corr as cr
TAG = "_s2"
NOTE = "noise check: control seeds 2100 (train) and 3100 (eval)"
VARIANTS = [dict(name="tiny_baseline"),
            dict(name="tiny_lean", drop="lean"),
            dict(name="tiny_lean_rest", drop="lean_rest"),
            dict(name="tiny_lean_counts", drop="lean_counts"),
            dict(name="tiny_fine", groups=("fine",)),
            dict(name="tiny_seq", groups=("seq",)),
            dict(name="tiny_rel", groups=("rel",)),
            dict(name="tiny_slow", params=dict(cr.TINY, learning_rate=0.025, max_iter=200)),
            dict(name="tiny_mt55", mt=5.5)]
exec(open("forecast_v4/corr/dev_fit.py").read())

# %% [252] 2026-12-11 15:40 UTC | Rebuild development rows with a third set of control seeds
TAG = "_s3"; SEED_TR = 2200; SEED_EV = 3200
exec(open("forecast_v4/corr/dev_build.py").read())

# %% [253] 2026-12-11 15:43 UTC | Refit the main variants on the third control-seed set
import sys
sys.path.insert(0, "forecast_v4/corr")
import corr as cr
TAG = "_s3"
NOTE = "noise check: control seeds 2200 (train) and 3200 (eval)"
VARIANTS = [dict(name="tiny_baseline"),
            dict(name="tiny_lean", drop="lean"),
            dict(name="tiny_lean_rest", drop="lean_rest"),
            dict(name="tiny_lean_counts", drop="lean_counts"),
            dict(name="tiny_fine", groups=("fine",)),
            dict(name="tiny_seq", groups=("seq",)),
            dict(name="tiny_rel", groups=("rel",)),
            dict(name="tiny_slow", params=dict(cr.TINY, learning_rate=0.025, max_iter=200)),
            dict(name="tiny_mt55", mt=5.5)]
exec(open("forecast_v4/corr/dev_fit.py").read())

# %% [254] 2026-12-11 15:43 UTC | Build development rows with twice as many controls per expected quake
TAG = "_r96"; SEED_TR = 2000; SEED_EV = 3000; R_CTL = 9.6
exec(open("forecast_v4/corr/dev_build.py").read())

# %% [255] 2026-12-11 15:46 UTC | Score the USGS WORLD completeness form on 2010-2019
import os, sys, time, pickle, json
os.environ["OMP_NUM_THREADS"] = "1"
from threadpoolctl import threadpool_limits
sys.path.insert(0, "forecast_v4/be")
import numpy as np, pandas as pd
import belib as bl, betvc as tv

g, A, FITS0 = bl.load_data()
ZN = g["ZN"]
DEV = pickle.load(open(f"{bl.CACHE}/dev_B_terms.pkl", "rb"))
wk = bl.weeks(); edges = np.r_[wk, wk[-1] + 7.0]
# USGS WORLD form (Page et al. 2016 as in opensha-oaf): Mc(t) = max(m_cat, 0.5 M - 0.25 - log10 t)
name, (F, G, H) = "world", (0.5, 0.25, 1.0)
t0 = time.time(); FT = {}; D = np.zeros(wk.size); N = np.zeros(wk.size); drop_fit = 0; drop_par = 0
with threadpool_limits(1):
    for z in ZN:
        f = tv.fit_zone(g, z, G, H, F=F)
        FT[z] = f; drop_fit += f["n_dropped"]
        main, sub = bl.dev_parents(g, A, z, f["mc"])
        zm = tv.model_from_fit(g, z, f, main)
        drop_par += zm.n_dropped_parents
        r = DEV[z]
        lam = zm.rate(r["qt"], r["qla"], r["qlo"], bl.DL)
        E = zm.expected(edges, bl.DL)
        d, n = bl.zone_terms(g, z, lam, r["mu"] + r["tm"], E, r["bgw"] + r["cm"], r["qt"])
        D += d; N += n
gain, ci = bl.block_ci(D, N)
pickle.dump(FT, open(f"{bl.CACHE}/fits_tvc_{name}_2000_2009.pkl", "wb"))
print(f"{name}: F={F} G={G} H={H}: TVC over B {gain:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]; dropped {drop_fit} fit events, {drop_par} parents; {time.time()-t0:.0f} s", flush=True)
FT2 = pickle.load(open(f"{bl.CACHE}/fits_tvc_s02q2_2000_2009.pkl", "rb"))
nd = sorted(((FT2[z]["n_dropped"], FT[z]["n_dropped"], z, FT2[z]["n_t"]) for z in ZN), reverse=True)[:6]
print("most dropped (s02q2, world, zone, n targets):", nd)
for z in [x[2] for x in nd[:3]]:
    a0, a1 = FITS0[z]["theta"], FT2[z]["theta"]
    print(z, " ".join(f"{k}: {a0[k]:.3f}->{a1[k]:.3f}" for k in ("log10_k0", "a", "log10_c", "omega", "log10_tau", "log10_d", "gamma", "rho")))

# %% [256] 2026-12-11 15:47 UTC | Check the var-mode fit against the ETH etas package on one zone
import os, sys, time, pickle, json, logging
os.environ["OMP_NUM_THREADS"] = "1"
from threadpoolctl import threadpool_limits
sys.path.insert(0, "forecast_v4/be")
import numpy as np, pandas as pd
import belib as bl, betvc as tv
from etas.inversion import ETASParameterCalculation, round_half_up
logging.getLogger("etas").setLevel(logging.WARNING)

g = bl.load_g()
z = "BH/CL#0"; G, H = 5.623 - 0.4, 1.395
pj = json.load(open(f"{g['FITS']}/parameters_{g['safe'](z)}_freebg_full.json"))
cat = pd.read_csv(pj["fn_catalog"], parse_dates=["time"])
# mine
with threadpool_limits(1):
    zz = tv.zone_var(cat, g["zones"][z]["coords"], pj["mc"], G, H, "2010-01-01 00:00:00", bw_sq=pj["bw_sq"], delta_m=pj["delta_m"])
    th0 = {k: v for k, v in pj["final_parameters"].items() if v is not None}
    t0 = time.time(); mine = tv.fit_var(zz, th0); t_mine = time.time() - t0
print(f"mine: {mine['iterations']} iterations, {t_mine:.1f} s, beta {mine['beta']:.4f}, dropped {zz.n_dropped}, targets {zz.n_t}, sources {zz.n_s}", flush=True)
# the package, mc = "var" with the same mc_current column
c2 = cat.copy(); c2["time"] = pd.to_datetime(c2["time"])
c2 = c2[(c2.time >= pd.Timestamp("1990-01-01")) & (c2.time < pd.Timestamp("2010-01-01"))].sort_values("time")
c2["magnitude"] = round_half_up(c2["magnitude"] / 0.1) * 0.1
tday = ((c2.time - pd.Timestamp("1990-01-01")) / pd.Timedelta(days=1)).to_numpy()
c2["mc_current"] = tv.mc_current(tday, c2.magnitude.to_numpy(), pj["mc"], G, H)
c2 = c2.set_index("id")
meta = dict(catalog=c2[["latitude", "longitude", "time", "magnitude", "mc_current"]], auxiliary_start="1990-01-01 00:00:00",
            timewindow_start="2000-01-01 00:00:00", timewindow_end="2010-01-01 00:00:00", mc="var", m_ref=pj["mc"],
            delta_m=0.1, coppersmith_multiplier=100, shape_coords=g["zones"][z]["coords"], theta_0=th0,
            free_background=True, bw_sq=pj["bw_sq"], name="check", id="check_var")
t0 = time.time()
calc = ETASParameterCalculation(meta)
calc.prepare()
theta_pkg = calc.invert()
t_pkg = time.time() - t0
P = ["log10_mu", "log10_iota", "log10_k0", "a", "log10_c", "omega", "log10_tau", "log10_d", "gamma", "rho"]
tp = dict(zip(P, theta_pkg)) if not isinstance(theta_pkg, dict) else theta_pkg
print(f"package: {t_pkg:.0f} s, beta {calc.beta:.4f}, iterations {getattr(calc, 'i', None)}")
rows = []
for k in ("log10_k0", "a", "log10_c", "omega", "log10_tau", "log10_d", "gamma", "rho"):
    rows.append((k, mine["theta"][k], float(tp[k]), mine["theta"][k] - float(tp[k])))
print(pd.DataFrame(rows, columns=["param", "mine", "package", "diff"]).round(5).to_string(index=False))
te = calc.target_events
pb_pkg = te["P_background"].to_numpy()
print("targets:", len(te), "vs mine", zz.n_t, "; max |P_background diff|:", float(np.nanmax(np.abs(np.sort(pb_pkg) - np.sort(mine["P_background"])))))
print("zeta>1 targets: package", int((te["zeta_plus_1"] > 1.0001).sum()) if "zeta_plus_1" in te else "n/a", "mine", int((mine["zeta"] > 1.0001).sum()))
pickle.dump(dict(zone=z, G=G, H=H, mine=mine["theta"], package={k: float(tp[k]) for k in tp}), open(f"{bl.CACHE}/check_var_vs_package.pkl", "wb"))

# %% [257] 2026-12-11 15:48 UTC | Fit the main variants on rows with twice the controls
import sys
sys.path.insert(0, "forecast_v4/corr")
import corr as cr
TAG = "_r96"
NOTE = "twice the controls (r = 9.6 per expected quake) in training and evaluation, seeds 2000/3000"
VARIANTS = [dict(name="tiny_baseline"),
            dict(name="tiny_lean", drop="lean"),
            dict(name="tiny_mt55", mt=5.5),
            dict(name="tiny_slow", params=dict(cr.TINY, learning_rate=0.025, max_iter=200))]
exec(open("forecast_v4/corr/dev_fit.py").read())

# %% [258] 2026-12-11 15:48 UTC | Check the best-ETAS adapter, the corrected-model class and old versus new estimators
exec(open("forecast_v4/corr/dev_checks.py").read())

# %% [259] 2026-12-11 15:51 UTC | Summarize development tries across control-seed sets into a CSV
import os
os.environ["OMP_NUM_THREADS"] = "1"
import json, pickle
import numpy as np, pandas as pd
W = os.environ["QUAKE_WORKDIR"]; OUT = f"{W}/.cache/forecast_v4/corr"; V3 = f"{W}/.cache/forecast_v3"
R = pd.read_csv(f"{OUT}/dev_results.csv")
R["seedset"] = np.select([R.variant.str.endswith("_s2"), R.variant.str.endswith("_s3"), R.variant.str.endswith("_r96")], ["s2", "s3", "r96"], "s1")
R["base_variant"] = R.variant.str.replace(r"_(s2|s3|r96)$", "", regex=True)
agg = R.groupby("base_variant").agg(runs=("variant", "size"), seedsets=("seedset", lambda s: "+".join(sorted(s))),
                                    groups=("groups", "first"), drop=("drop", "first"), mt_train=("mt_train", "first"),
                                    n_features=("n_features", "first"),
                                    G_over_S_mean=("G_over_S", "mean"), G_over_S_min=("G_over_S", "min"), G_over_S_max=("G_over_S", "max"),
                                    SG_over_B_mean=("SG_over_B", "mean"), SG_over_B_min=("SG_over_B", "min"), SG_over_B_max=("SG_over_B", "max"),
                                    ratio_vs_baseline_mean=("ratio_vs_ref", "mean"), ratio_vs_baseline_min=("ratio_vs_ref", "min"),
                                    ratio_vs_baseline_max=("ratio_vs_ref", "max"), ratio_ci_lo_min=("ratio_lo", "min"), ratio_ci_hi_max=("ratio_hi", "max"),
                                    mc_se_nats_per_quake_max=("mc_se_nats_per_quake", "max"),
                                    max_ctl_share_of_block_max=("max_ctl_share_of_block", "max")).reset_index()
agg = agg.sort_values("ratio_vs_baseline_mean", ascending=False)
agg["kept"] = agg.base_variant.eq("tiny_baseline")
agg.to_csv(f"{OUT}/dev_summary.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(agg[["base_variant", "runs", "seedsets", "n_features", "G_over_S_mean", "SG_over_B_mean", "SG_over_B_min", "SG_over_B_max",
           "ratio_vs_baseline_mean", "ratio_vs_baseline_min", "ratio_vs_baseline_max", "ratio_ci_lo_min", "ratio_ci_hi_max"]].round(4).to_string(index=False))
print()
print(R[R.base_variant == "tiny_baseline"][["variant", "G_over_S", "G_lo", "G_hi", "SG_over_B", "SG_lo", "SG_hi", "mc_se_nats_per_quake", "max_ctl_share_of_block"]].round(4).to_string(index=False))
print(R[R.base_variant == "tiny_mt55"][["variant", "G_over_S", "G_lo", "G_hi", "SG_over_B", "SG_lo", "SG_hi", "mc_se_nats_per_quake"]].round(4).to_string(index=False))
old = pd.read_pickle(f"{V3}/step6_train_2000_2009.pkl")
new = pd.read_pickle(f"{OUT}/dev_train.pkl")
print("old step 6 train: rows", len(old), "M5+ targets", int(old.is_target.sum()), "| new: rows", len(new), "M5+ targets", int(new.is_target.sum()))
sb = pickle.load(open(f"{OUT}/dev_SB_terms.pkl", "rb"))
gq = np.exp(sb["dS"].sum() / sb["nS"].sum()); print("S over B exact:", round(gq, 4), "N", int(sb["nS"].sum()), "blocks", sb["dS"].size)

# %% [260] 2026-12-11 15:52 UTC | End-to-end check of the pipeline API with G trained on top of B, and the detection hook
import os
os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, pickle, time
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0, "forecast_v4/corr")
W = os.environ["QUAKE_WORKDIR"]; V3 = f"{W}/.cache/forecast_v3"; OUT = f"{W}/.cache/forecast_v4/corr"
g = {}
exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
import corr as cr
import ceiling as cg
ZN = g["ZN"]; DL = 1.0 / 24.0
FITS0 = pickle.load(open(f"{V3}/fits_2000_2009.pkl", "rb"))
A = pickle.load(open(f"{V3}/zone_m40.pkl", "rb"))
SS = json.load(open(f"{V3}/step6_S_settings.json"))
t0 = time.time()
with threadpool_limits(1):
    BASES = cr.dev_bases(g, A, FITS0, SS["s"], SS["kappa"])
Bb = {z: BASES[z][1] for z in ZN}
TG = {z: dict(t=Bb[z].zm.t, la=Bb[z].zm.la, lo=Bb[z].zm.lo, m=Bb[z].zm.m) for z in ZN}
CATS = {z: cr.zone_cats(A, z) for z in ZN}
SLAB = cg.Slab(f"{W}/.cache/global/slab2/x/Slab2Distribute_Mar2018/Slab2_TXT")
GA = cg.GlobalActivity([CATS[z][0] for z in ZN])

# detect hook: a base whose recorded intensity is half the full one -> controls thinned, sum of L halves
class Half:
    def __init__(self, b): self.b = b
    def __getattr__(self, k): return getattr(self.b, k)
    def detect(self, t): return np.full(len(t), 0.5)
z = "OK/PA#0"
C1 = cr.sample_controls(Bb[z], cr.EV1, cr.EV2, DL, 10.0, np.random.default_rng(1))
C2 = cr.sample_controls(Half(Bb[z]), cr.EV1, cr.EV2, DL, 10.0, np.random.default_rng(1))
print("detect hook: full", round(C1["L"] * C1["t"].size, 1), "| thinned", round(C2["L"] * C2["t"].size, 1), "of Lam", round(C1["Lam"], 1), flush=True)

# the pipeline on base B (G trained on top of B instead of S), development protocol
with threadpool_limits(1):
    G, DTRB = cr.train_correction(Bb, TG, CATS, SLAB, GA, cr.FIT1, cr.FIT2, DL, r=4.8, seed=2000, zones=ZN)
    DEVB, fB, _ = cr.correction_rows(G, Bb, TG, CATS, SLAB, GA, cr.EV1, cr.EV2, r=4.8, seed=3000)
EDG = cr.block_bounds(cr.EV1, cr.EV2)
d, n, v = cr.score_correction(G, DEVB, fB, EDG)
row = cr.summarize("BxG/B", d, n, v)
row.update(alpha=G["alpha"], train_rows=len(DTRB), eval_rows=len(DEVB), seconds=round(time.time() - t0))
print("B x G over B (2010-2019, 1 h):", {k: (round(x, 4) if isinstance(x, float) else x) for k, x in row.items()}, flush=True)
# paired with S x G over B (seed set 1)
ref = pickle.load(open(f"{OUT}/dev_terms_tiny_baseline.pkl", "rb"))
sb = pickle.load(open(f"{OUT}/dev_SB_terms.pkl", "rb"))
gr, ci = cr.block_ci(sb["dS"] + ref["dG"] - d, n)
print("S x G over B x G (paired):", round(gr, 4), [round(x, 4) for x in ci], flush=True)
R = pd.read_csv(f"{OUT}/dev_results.csv")
R = pd.concat([R, pd.DataFrame([dict(variant="BxG_tiny_baseline", note="G trained on top of B (base-agnostic pipeline check), seeds 2000/3000",
                                     groups="baseline", drop="", n_features=len(G["model"].cols_), mt_train=5.0, params=json.dumps(cr.TINY),
                                     alpha=G["alpha"], n6=int(n.sum()), SG_over_B=row["gain"], SG_lo=row["lo"], SG_hi=row["hi"],
                                     mc_se_nats_per_quake=row["mc_se_per_quake"], train_rows=len(DTRB), eval_rows=len(DEVB),
                                     vs_ref="SxG_tiny_baseline", ratio_vs_ref=1.0 / gr, ratio_lo=1.0 / ci[1], ratio_hi=1.0 / ci[0])])],
              ignore_index=True).drop_duplicates("variant", keep="last")
R.to_csv(f"{OUT}/dev_results.csv", index=False)
print(f"done {time.time()-t0:.0f} s")

# %% [261] 2026-12-11 15:52 UTC | Test the flexible ETAS zone builder, E-step and gradient
import os, sys, time, pickle, json
os.environ["OMP_NUM_THREADS"] = "1"
from threadpoolctl import threadpool_limits
sys.path.insert(0, "forecast_v4/be")
import numpy as np, pandas as pd
import belib as bl, betvc as tv, fetas as fe

g, A, FITS0 = bl.load_data()
ZN = g["ZN"]
FT = pickle.load(open(f"{bl.CACHE}/fits_tvc_s02q2_2000_2009.pkl", "rb"))
G_, H_ = 5.623 - 0.4, 1.395

def zone_inputs(z, with_aux=True):
    f = FT[z]; mc = f["mc"]
    main, sub = bl.dev_parents(g, A, z, mc)
    m = np.round(main["m"], 1)
    mcc = tv.mc_current(main["t"], m, mc, G_, H_)
    M = dict(t=main["t"], la=main["la"], lo=main["lo"], m=m, mcc=mcc)
    X = dict(t=sub["t"], la=sub["la"], lo=sub["lo"], m=np.round(sub["m"], 1)) if with_aux else None
    return M, X, mc, f["beta"]

with threadpool_limits(1):
    for z in ["BH/CL#0", "OK/PA#0", "TO/PA#0"]:
        for aux in (False, True):
            t0 = time.time()
            M, X, mc, beta = zone_inputs(z, aux)
            fz = fe.FZone(z, M, X, mc, beta, bl.FIT1, bl.FIT2, aux0=0.0)
            tb = time.time() - t0
            th = FT[z]["theta"]
            th0 = dict(log10_k0=th["log10_k0"], a=th["a"], c0=th["log10_c"], c1=0.0, om0=th["omega"], om1=0.0,
                       log10_tau=th["log10_tau"], log10_d=th["log10_d"], gamma=th["gamma"], rho=th["rho"])
            t0 = time.time(); fz.estep(th0); te = time.time() - t0
            S = fe._stack([fz]); x0 = np.array([th0[k] for k in fe.NAMES])
            t0 = time.time(); v, gr = fe.objective(x0, S); to = time.time() - t0
            # gradient check by central differences
            num = np.zeros(10)
            for k in range(10):
                h = 1e-6 * max(1.0, abs(x0[k])); xp = x0.copy(); xm = x0.copy(); xp[k] += h; xm[k] -= h
                num[k] = (fe.objective(xp, S, want_grad=False) - fe.objective(xm, S, want_grad=False)) / (2 * h)
            rel = np.max(np.abs(num - gr) / np.maximum(1.0, np.abs(num)))
            print(f"{z} aux={aux}: sources {fz.ns} (aux {int(fz.is_aux.sum())}), targets {fz.nt} (var fit had {FT[z]['n_t']}), pairs {fz.npair}; "
                  f"build {tb:.1f}s estep {te:.2f}s obj {to:.3f}s; grad check max rel err {rel:.1e}", flush=True)

# %% [262] 2026-12-11 15:52 UTC | Validate the flexible ETAS fit against the etasfast var fits
import os, sys, time, pickle, json
os.environ["OMP_NUM_THREADS"] = "1"
from threadpoolctl import threadpool_limits
sys.path.insert(0, "forecast_v4/be")
import numpy as np, pandas as pd
import belib as bl, betvc as tv, fetas as fe

g, A, FITS0 = bl.load_data()
ZN = g["ZN"]
FT = pickle.load(open(f"{bl.CACHE}/fits_tvc_s02q2_2000_2009.pkl", "rb"))
DEV = pickle.load(open(f"{bl.CACHE}/dev_B_terms.pkl", "rb"))
G_, H_ = 5.623 - 0.4, 1.395

def inputs(z):
    f = FT[z]; mc = f["mc"]
    main, sub = bl.dev_parents(g, A, z, mc)
    m = np.round(main["m"], 1)
    M = dict(t=main["t"], la=main["la"], lo=main["lo"], m=m, mcc=tv.mc_current(main["t"], m, mc, G_, H_))
    X = dict(t=sub["t"], la=sub["la"], lo=sub["lo"], m=np.round(sub["m"], 1))
    return M, X, mc, f["beta"]

free_std = np.array([n not in ("c1", "om1") for n in fe.NAMES])
t0 = time.time(); rows = []; MODELS = {}; FITS = {}
with threadpool_limits(1):
    for z in ZN:
        M, X, mc, beta = inputs(z)
        fz = fe.FZone(z, M, None, mc, beta, bl.FIT1, bl.FIT2, aux0=0.0)
        th = FT[z]["theta"]
        pj = json.load(open(f"{g['FITS']}/parameters_{g['safe'](z)}_freebg_full.json"))["final_parameters"]
        th0 = dict(log10_k0=pj["log10_k0"], a=pj["a"], c0=pj["log10_c"], c1=0.0, om0=pj["omega"], om1=0.0,
                   log10_tau=pj["log10_tau"], log10_d=pj["log10_d"], gamma=pj["gamma"], rho=pj["rho"])
        t1 = time.time()
        r = fe.fit([fz], th0, free=free_std)
        thf = r["theta"][0]
        d = {k: thf[kk] - th[k] for k, kk in [("log10_k0", "log10_k0"), ("a", "a"), ("log10_c", "c0"), ("omega", "om0"), ("log10_tau", "log10_tau"),
                                              ("log10_d", "log10_d"), ("gamma", "gamma"), ("rho", "rho")]}
        rows.append(dict(zone=z, iters=r["iterations"], secs=time.time() - t1, maxdiff=max(abs(v) for v in d.values()), **d))
        FITS[z] = dict(theta=thf, pbg=fz.pbg, iters=r["iterations"])
        MODELS[z] = fe.model_from_fit(g, fz, thf, M, None, name="STAI-fetas")
R = pd.DataFrame(rows)
print(f"fits in {time.time()-t0:.0f} s; iterations median {R.iters.median():.0f} max {R.iters.max()}; "
      f"max |param diff| vs etasfast var fit: median {R.maxdiff.median():.4f}, 90% {R.maxdiff.quantile(0.9):.4f}, max {R.maxdiff.max():.4f}", flush=True)
print(R.sort_values("maxdiff").tail(5)[["zone", "iters", "maxdiff", "a", "log10_k0", "rho", "gamma"]].round(4).to_string(index=False))
with threadpool_limits(1):
    gain, ci = bl.dev_score(g, MODELS, DEV)
print(f"STAI via fetas over B on 2010-2019: {gain:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] (etasfast var version: 1.0211 [1.0039, 1.0424])")
pickle.dump(FITS, open(f"{bl.CACHE}/fetas_stai_std_2000_2009.pkl", "wb"))
R.to_csv(f"{bl.CACHE}/fetas_vs_etasfast_check.csv", index=False)

# %% [263] 2026-12-11 15:53 UTC | Debug the flexible ETAS maximization step on one zone
import os, sys, time, pickle, json
os.environ["OMP_NUM_THREADS"] = "1"
from threadpoolctl import threadpool_limits
sys.path.insert(0, "forecast_v4/be")
import numpy as np, pandas as pd
import belib as bl, betvc as tv, fetas as fe

g, A, FITS0 = bl.load_data()
FT = pickle.load(open(f"{bl.CACHE}/fits_tvc_s02q2_2000_2009.pkl", "rb"))
G_, H_ = 5.623 - 0.4, 1.395
z = "ON/PS#0"
f = FT[z]; mc = f["mc"]
main, sub = bl.dev_parents(g, A, z, mc)
m = np.round(main["m"], 1)
M = dict(t=main["t"], la=main["la"], lo=main["lo"], m=m, mcc=tv.mc_current(main["t"], m, mc, G_, H_))
fz = fe.FZone(z, M, None, mc, f["beta"], bl.FIT1, bl.FIT2, aux0=0.0)
pj = json.load(open(f"{g['FITS']}/parameters_{g['safe'](z)}_freebg_full.json"))["final_parameters"]
th0 = dict(log10_k0=pj["log10_k0"], a=pj["a"], c0=pj["log10_c"], c1=0.0, om0=pj["omega"], om1=0.0,
           log10_tau=pj["log10_tau"], log10_d=pj["log10_d"], gamma=pj["gamma"], rho=pj["rho"])
print("ns", fz.ns, "nt", fz.nt, "pairs", fz.npair, "start>0:", int((fz.start > 0).sum()))
fz.estep(th0)
S = fe._stack([fz])
x0 = np.array([th0[k] for k in fe.NAMES])
v0, g0 = fe.objective(x0, S)
print("value at start", v0, "grad", np.round(g0, 2))
print("Wb sum", S["Wb"].sum(), "lhat sum", S["lhat"].sum(), "used bins", S["used"])
free = np.array([n not in ("c1", "om1") for n in fe.NAMES])
x1, _, r = fe.mstep(x0, S, free)
print("L-BFGS-B:", r.status, r.message, "nit", r.nit, "nfev", r.nfev)
print("x0", np.round(x0, 4)); print("x1", np.round(x1, 4))
print("value at x1", fe.objective(x1, S, want_grad=False))
# compare: the etasfast var fit's parameters
th = f["theta"]
xv = np.array([th["log10_k0"], th["a"], th["log10_c"], 0.0, th["omega"], 0.0, th["log10_tau"], th["log10_d"], th["gamma"], th["rho"]])
print("value at etasfast var solution", fe.objective(xv, S, want_grad=False))
# scan along k0
for dk in (-1.0, -0.1, 0.0, 0.1):
    xx = x0.copy(); xx[0] += dk
    print("dk", dk, fe.objective(xx, S, want_grad=False))

# %% [264] 2026-12-11 15:54 UTC | Rewrite the development summary CSV including the base-B check
import os
import numpy as np, pandas as pd
W = os.environ["QUAKE_WORKDIR"]; OUT = f"{W}/.cache/forecast_v4/corr"
R = pd.read_csv(f"{OUT}/dev_results.csv")
R["seedset"] = np.select([R.variant.str.endswith("_s2"), R.variant.str.endswith("_s3"), R.variant.str.endswith("_r96")], ["s2", "s3", "r96"], "s1")
R["base_variant"] = R.variant.str.replace(r"_(s2|s3|r96)$", "", regex=True)
agg = R.groupby("base_variant").agg(runs=("variant", "size"), seedsets=("seedset", lambda s: "+".join(sorted(s))),
                                    groups=("groups", "first"), drop=("drop", "first"), mt_train=("mt_train", "first"),
                                    n_features=("n_features", "first"),
                                    G_over_S_mean=("G_over_S", "mean"), G_over_S_min=("G_over_S", "min"), G_over_S_max=("G_over_S", "max"),
                                    SG_over_B_mean=("SG_over_B", "mean"), SG_over_B_min=("SG_over_B", "min"), SG_over_B_max=("SG_over_B", "max"),
                                    ratio_vs_baseline_mean=("ratio_vs_ref", "mean"), ratio_vs_baseline_min=("ratio_vs_ref", "min"),
                                    ratio_vs_baseline_max=("ratio_vs_ref", "max"), ratio_ci_lo_min=("ratio_lo", "min"), ratio_ci_hi_max=("ratio_hi", "max"),
                                    mc_se_nats_per_quake_max=("mc_se_nats_per_quake", "max"),
                                    max_ctl_share_of_block_max=("max_ctl_share_of_block", "max")).reset_index()
agg["kept"] = agg.base_variant.eq("tiny_baseline")
agg["note"] = np.where(agg.base_variant.eq("BxG_tiny_baseline"), "G on top of B; SG_over_B column holds B x G over B; ratio is B x G over S x G (paired)", "")
agg = agg.sort_values("ratio_vs_baseline_mean", ascending=False)
agg.to_csv(f"{OUT}/dev_summary.csv", index=False)
print(len(R), "runs;", len(agg), "variants; files:", sorted(f for f in os.listdir(OUT)))

# %% [265] 2026-12-11 15:54 UTC | Inspect tail integrals and the objective along the gradient
import os, sys, time, pickle, json
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, "forecast_v4/be")
import numpy as np, pandas as pd
import belib as bl, betvc as tv, fetas as fe

g, A, FITS0 = bl.load_data()
FT = pickle.load(open(f"{bl.CACHE}/fits_tvc_s02q2_2000_2009.pkl", "rb"))
G_, H_ = 5.623 - 0.4, 1.395
z = "ON/PS#0"
f = FT[z]; mc = f["mc"]
main, sub = bl.dev_parents(g, A, z, mc)
m = np.round(main["m"], 1)
M = dict(t=main["t"], la=main["la"], lo=main["lo"], m=m, mcc=tv.mc_current(main["t"], m, mc, G_, H_))
fz = fe.FZone(z, M, None, mc, f["beta"], bl.FIT1, bl.FIT2, aux0=0.0)
pj = json.load(open(f"{g['FITS']}/parameters_{g['safe'](z)}_freebg_full.json"))["final_parameters"]
th0 = dict(log10_k0=pj["log10_k0"], a=pj["a"], c0=pj["log10_c"], c1=0.0, om0=pj["omega"], om1=0.0,
           log10_tau=pj["log10_tau"], log10_d=pj["log10_d"], gamma=pj["gamma"], rho=pj["rho"])
fz.estep(th0)
S = fe._stack([fz])
x0 = np.array([th0[k] for k in fe.NAMES])
# the tail integrals at the sources
tau = 10 ** x0[6]
b = S["bin"]; c = 10 ** x0[2] * np.ones(b.size); om = x0[4] * np.ones(b.size)
Fe = fe.tail(c, om, tau, S["end"])[0]
Fs = fe.tail(c, om, tau, S["start"])[0]
T = Fs - Fe
print("T: min", T.min(), "n<=0", int((T <= 0).sum()), "n<1e-300", int((T < 1e-300).sum()))
print("start range", S["start"].min(), S["start"].max(), "end range", S["end"].min(), S["end"].max())
k = np.argsort(T)[:5]
print("smallest T:", T[k], "start", S["start"][k], "end", S["end"][k], "Fs", Fs[k], "Fe", Fe[k])
print("N at 0:", fe.tail(np.array([10 ** x0[2]]), np.array([x0[4]]), tau, np.array([0.0]))[0])
v0, g0 = fe.objective(x0, S)
gn = g0 / np.linalg.norm(g0)
for s in (1e-6, 1e-4, 1e-3, 1e-2):
    print("step", s, fe.objective(x0 + s * gn, S, want_grad=False) - v0)

# %% [266] 2026-12-11 15:54 UTC | Trace the L-BFGS-B calls of the maximization step
import os, sys, time, pickle, json, warnings
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, "forecast_v4/be")
import numpy as np, pandas as pd
import belib as bl, betvc as tv, fetas as fe
from scipy.optimize import minimize

g, A, FITS0 = bl.load_data()
FT = pickle.load(open(f"{bl.CACHE}/fits_tvc_s02q2_2000_2009.pkl", "rb"))
G_, H_ = 5.623 - 0.4, 1.395
z = "ON/PS#0"
f = FT[z]; mc = f["mc"]
main, sub = bl.dev_parents(g, A, z, mc)
m = np.round(main["m"], 1)
M = dict(t=main["t"], la=main["la"], lo=main["lo"], m=m, mcc=tv.mc_current(main["t"], m, mc, G_, H_))
fz = fe.FZone(z, M, None, mc, f["beta"], bl.FIT1, bl.FIT2, aux0=0.0)
pj = json.load(open(f"{g['FITS']}/parameters_{g['safe'](z)}_freebg_full.json"))["final_parameters"]
th0 = dict(log10_k0=pj["log10_k0"], a=pj["a"], c0=pj["log10_c"], c1=0.0, om0=pj["omega"], om1=0.0,
           log10_tau=pj["log10_tau"], log10_d=pj["log10_d"], gamma=pj["gamma"], rho=pj["rho"])
fz.estep(th0)
S = fe._stack([fz])
x0 = np.array([th0[k] for k in fe.NAMES])
v0, g0 = fe.objective(x0, S)
gn = g0 / np.linalg.norm(g0)
for s in (0.1, 0.3, 1.0):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        v, gr = fe.objective(x0 + s * gn, S)
    print("step", s, "dv", v - v0, "grad finite", np.all(np.isfinite(gr)), [str(x.message)[:60] for x in w][:2])
free = np.array([n not in ("c1", "om1") for n in fe.NAMES])
idx = np.nonzero(free)[0]
calls = []
def fun(y):
    x = x0.copy(); x[idx] = y
    v, gr = fe.objective(x, S)
    calls.append((v, np.all(np.isfinite(gr))))
    return -v, -gr[idx]
lo = [fe.BOUNDS[fe.NAMES[i]][0] for i in idx]; hi = [fe.BOUNDS[fe.NAMES[i]][1] for i in idx]
r = minimize(fun, x0[idx], jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)), options=dict(maxiter=500, ftol=1e-13, gtol=1e-8))
print(r.status, r.message, r.nit, r.nfev)
print("calls:", [(round(c[0] - v0, 3), c[1]) for c in calls][:10])
print("bounds check: x0 within?", np.all((x0[idx] >= lo) & (x0[idx] <= hi)), list(zip(fe.NAMES, x0)))

# %% [267] 2026-12-11 15:55 UTC | Re-validate flexible ETAS fits against the etasfast var fits
import os, sys, time, pickle, json
os.environ["OMP_NUM_THREADS"] = "1"
from threadpoolctl import threadpool_limits
sys.path.insert(0, "forecast_v4/be")
import numpy as np, pandas as pd
import belib as bl, betvc as tv, fetas as fe

g, A, FITS0 = bl.load_data()
ZN = g["ZN"]
FT = pickle.load(open(f"{bl.CACHE}/fits_tvc_s02q2_2000_2009.pkl", "rb"))
DEV = pickle.load(open(f"{bl.CACHE}/dev_B_terms.pkl", "rb"))
G_, H_ = 5.623 - 0.4, 1.395

def inputs(z):
    f = FT[z]; mc = f["mc"]
    main, sub = bl.dev_parents(g, A, z, mc)
    m = np.round(main["m"], 1)
    M = dict(t=main["t"], la=main["la"], lo=main["lo"], m=m, mcc=tv.mc_current(main["t"], m, mc, G_, H_))
    return M, mc, f["beta"]

free_std = np.array([n not in ("c1", "om1") for n in fe.NAMES])
t0 = time.time(); rows = []; MODELS = {}; FITS = {}
with threadpool_limits(1):
    for z in ZN:
        M, mc, beta = inputs(z)
        fz = fe.FZone(z, M, None, mc, beta, bl.FIT1, bl.FIT2, aux0=0.0)
        th = FT[z]["theta"]
        pj = json.load(open(f"{g['FITS']}/parameters_{g['safe'](z)}_freebg_full.json"))["final_parameters"]
        th0 = dict(log10_k0=pj["log10_k0"], a=pj["a"], c0=pj["log10_c"], c1=0.0, om0=pj["omega"], om1=0.0,
                   log10_tau=pj["log10_tau"], log10_d=pj["log10_d"], gamma=pj["gamma"], rho=pj["rho"])
        t1 = time.time()
        r = fe.fit([fz], th0, free=free_std)
        thf = r["theta"][0]
        d = {k: thf[kk] - th[k] for k, kk in [("log10_k0", "log10_k0"), ("a", "a"), ("log10_c", "c0"), ("omega", "om0"), ("log10_tau", "log10_tau"),
                                              ("log10_d", "log10_d"), ("gamma", "gamma"), ("rho", "rho")]}
        rows.append(dict(zone=z, iters=r["iterations"], etasfast_iters=FT[z]["iterations"], secs=time.time() - t1, maxdiff=max(abs(v) for v in d.values()), **d))
        FITS[z] = dict(theta=thf, pbg=fz.pbg, iters=r["iterations"])
        MODELS[z] = fe.model_from_fit(g, fz, thf, M, None, name="STAI-fetas")
R = pd.DataFrame(rows)
print(f"fits in {time.time()-t0:.0f} s; iterations median {R.iters.median():.0f} (etasfast {R.etasfast_iters.median():.0f}) max {R.iters.max()}; "
      f"max |param diff| vs etasfast var fit: median {R.maxdiff.median():.4f}, 90% {R.maxdiff.quantile(0.9):.4f}, max {R.maxdiff.max():.4f}", flush=True)
print(R.sort_values("maxdiff").tail(5)[["zone", "iters", "etasfast_iters", "maxdiff", "a", "log10_k0", "rho", "gamma", "log10_tau"]].round(4).to_string(index=False))
with threadpool_limits(1):
    gain, ci = bl.dev_score(g, MODELS, DEV)
print(f"STAI via fetas over B on 2010-2019: {gain:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] (etasfast var version: 1.0211 [1.0039, 1.0424])")
pickle.dump(FITS, open(f"{bl.CACHE}/fetas_stai_std_2000_2009.pkl", "wb"))
R.to_csv(f"{bl.CACHE}/fetas_vs_etasfast_check.csv", index=False)

# %% [268] 2026-12-11 15:56 UTC | Inspect zone catalogs, completeness and event counts
import os, pickle, numpy as np, pandas as pd
os.environ["OMP_NUM_THREADS"] = "1"
W = os.environ["QUAKE_WORKDIR"]
g = {}
exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
ZN = g["ZN"]
print("zones", len(ZN))
A = pickle.load(open(f"{W}/.cache/forecast_v3/zone_m40.pkl", "rb"))
F0 = pickle.load(open(f"{W}/.cache/forecast_v3/fits_2000_2009.pkl", "rb"))
z0 = ZN[0]
print("A cols", list(A[z0].columns), A[z0].shape)
print(A[z0].head(3).to_string())
print("F0 keys", list(F0[z0].keys()))
rows = []
for z in ZN:
    a = A[z]; mc = g["ZMC"][z]
    ev = g["zone_events"](z)
    k = a.magnitude >= mc - 0.05
    rows.append(dict(zone=z, mc=mc, beta=g["BETA"][z], nA_all=len(a), tminA=a.t.min(),
                     n_mc_1973_1990=int((k & (a.t < 0)).sum()), n_mc_1990_2000=int((k & (a.t >= 0) & (a.t < 3652)).sum()),
                     n_mc_2000_2010=int((k & (a.t >= 3652) & (a.t < 7305)).sum()), n_mc_2010_2020=int((k & (a.t >= 7305) & (a.t < 10959)).sum()),
                     n_study=len(ev), study_tmin=ev.t.min(), study_tmax=ev.t.max(),
                     n_study_2000_2010=int(((ev.t >= 3652) & (ev.t < 7305)).sum()),
                     n_m6_2010_2020=int(((a.t >= 7305) & (a.t < 10959) & (a.magnitude >= 5.95)).sum())))
D = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(D.describe().T.to_string())
print(D.sort_values("n_mc_2000_2010", ascending=False).head(8).to_string())
print("totals:", D[["n_mc_1973_1990", "n_mc_1990_2000", "n_mc_2000_2010", "n_mc_2010_2020", "n_study", "n_study_2000_2010", "n_m6_2010_2020"]].sum().to_dict())
print("mc values", sorted(set(D.mc)))

# %% [269] 2026-12-11 15:57 UTC | Debug the diverging zone fit
import os, sys, time, pickle, json
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, "forecast_v4/be")
import numpy as np, pandas as pd
import belib as bl, betvc as tv, fetas as fe

g, A, FITS0 = bl.load_data()
FT = pickle.load(open(f"{bl.CACHE}/fits_tvc_s02q2_2000_2009.pkl", "rb"))
G_, H_ = 5.623 - 0.4, 1.395
z = "CA\\ND#0"
f = FT[z]; mc = f["mc"]
main, sub = bl.dev_parents(g, A, z, mc)
m = np.round(main["m"], 1)
M = dict(t=main["t"], la=main["la"], lo=main["lo"], m=m, mcc=tv.mc_current(main["t"], m, mc, G_, H_))
fz = fe.FZone(z, M, None, mc, f["beta"], bl.FIT1, bl.FIT2, aux0=0.0)
print("sources", fz.ns, "targets", fz.nt, "pairs", fz.npair, "mags", np.unique(fz.m, return_counts=True))
th = f["theta"]
print("etasfast var:", {k: round(v, 4) for k, v in th.items() if v is not None})
xv = dict(log10_k0=th["log10_k0"], a=th["a"], c0=th["log10_c"], c1=0.0, om0=th["omega"], om1=0.0, log10_tau=th["log10_tau"],
          log10_d=th["log10_d"], gamma=th["gamma"], rho=th["rho"])
fz.estep(xv)
S = fe._stack([fz])
x0 = np.array([xv[k] for k in fe.NAMES])
v0, g0 = fe.objective(x0, S)
print("objective at etasfast solution:", v0, "grad", np.round(g0, 4))
print("lhat by magnitude:", [(mm, round(float(fz.lhat[fz.m == mm].sum()), 3)) for mm in np.unique(fz.m)])
free = np.array([n not in ("c1", "om1") for n in fe.NAMES])
x1, _, v1 = fe.mstep(x0, S, free)
print("mstep from there:", np.round(x1, 4), "value", v1)
for aa in (th["a"], th["a"] + 1, th["a"] + 3, th["a"] + 9):
    xx = x0.copy(); xx[1] = aa
    # profile over k0 only
    best = max((fe.objective(np.r_[xx[:0], [k], xx[1:]] if False else np.r_[[k], xx[1:]], S, want_grad=False), k) for k in np.linspace(x0[0] - 8, x0[0] + 2, 201))
    print(f"a={aa:.3f}: best value over k0 {best[0]:.3f} at log10_k0 {best[1]:.3f}")

# %% [270] 2026-12-11 15:58 UTC | Fit Nandan-style global ETAS on 2000-2009 and score on 2010-2019
import os, sys, time, pickle, json
os.environ["OMP_NUM_THREADS"] = "1"
from threadpoolctl import threadpool_limits
sys.path.insert(0, "forecast_v4/be")
import numpy as np, pandas as pd
import belib as bl, betvc as tv, fetas as fe, nandan as nd

g, A, FITS0 = bl.load_data()
ZN = g["ZN"]
DEV = pickle.load(open(f"{bl.CACHE}/dev_B_terms.pkl", "rb"))
t0 = time.time()
with threadpool_limits(1):
    zones, inputs = nd.build_zones(g, A, ZN, "dev", bl.FIT1, bl.FIT2, aux0=0.0)
print(f"zones built in {time.time()-t0:.0f} s: sources {sum(z.ns for z in zones)}, aux {sum(int(z.is_aux.sum()) for z in zones)}, "
      f"targets {sum(z.nt for z in zones)}, pairs {sum(z.npair for z in zones)}", flush=True)
th0 = nd.start_theta(g, ZN)
print("start:", {k: round(v, 3) for k, v in th0.items()}, flush=True)
res = {}
for name, free in [("global_std_aux", np.array([n not in ("c1", "om1") for n in fe.NAMES])), ("global_mdok_aux", np.ones(10, bool))]:
    t0 = time.time()
    with threadpool_limits(1):
        r = fe.fit(zones, th0 if name == "global_std_aux" else res["global_std_aux"]["theta"][0], free=free, groups=[list(range(len(zones)))], verbose=False)
    th = r["theta"][0]
    res[name] = dict(theta=r["theta"], iterations=r["iterations"], history=r["history"], pbg={fz.z: fz.pbg.copy() for fz in zones})
    print(f"{name}: {r['iterations']} EM iterations, {time.time()-t0:.0f} s; theta {({k: round(v, 4) for k, v in th.items()})}", flush=True)
    pickle.dump(res, open(f"{bl.CACHE}/nandan_global_dev.pkl", "wb"))
    with threadpool_limits(1):
        MOD = nd.models(g, zones, inputs, th, name=name)
        gain, ci = bl.dev_score(g, MOD, DEV)
    res[name]["dev"] = (gain, ci)
    print(f"   {name} over B on 2010-2019 (1 h): {gain:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]", flush=True)
    pickle.dump(res, open(f"{bl.CACHE}/nandan_global_dev.pkl", "wb"))

# %% [271] 2026-12-11 15:58 UTC | Inspect zones, catalogs and sizes for FERN setup
import os, json, pickle, sys
import numpy as np, pandas as pd
W = os.environ["QUAKE_WORKDIR"]
print(pd.__version__, np.__version__, sys.version)
Z = f"{W}/.cache/global/zones"
zones = json.load(open(f"{Z}/zones.json"))
zt = pd.read_csv(f"{Z}/zone_table.csv")
print(zt.columns.tolist()); print(zt.head(3).to_string())
k0 = list(zones)[0]
print(k0, {k: (type(v).__name__, (v if not isinstance(v, list) else (len(v), v[:2]))) for k, v in zones[k0].items()})
A = pickle.load(open(f"{W}/.cache/forecast_v3/zone_m40.pkl", "rb"))
a = A[k0]
print(a.dtypes); print(a.head(3).to_string()); print(len(A))
bj = json.load(open(f"{Z}/basic_etas_and_beta.json"))
print(list(bj.keys()), list(bj['beta'].items())[:3])
from shapely.geometry import Polygon
rows = []
for z in zones:
    poly = Polygon(zones[z]["coords"])
    a = A[z]; mc = zt.set_index("zone").mc[z]
    minx, miny, maxx, maxy = poly.bounds
    sel = lambda t1, t2, m: ((a.t >= t1) & (a.t < t2) & (a.magnitude >= m - 0.05)).sum()
    rows.append(dict(zone=z, mc=mc, L0=zones[z].get("L0"), lo_min=minx, lo_max=maxx, la_min=miny, la_max=maxy,
                     area_deg2=poly.area, n_mc_0009=sel(3652, 7305, mc), n_mc_1019=sel(7305, 10959, mc),
                     n40_0009=sel(3652, 7305, 4.0), n6_1019=sel(7305, 10959, 6.0), tmin=a.t.min(), depth_max=a.depth.max()))
R = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(R.round(2).to_string())
print(R[["area_deg2", "n_mc_0009", "n_mc_1019", "n40_0009", "n6_1019"]].sum())

# %% [272] 2026-12-11 15:59 UTC | Check the RECAST environment imports and model construction
import os, sys, time
os.environ["OMP_NUM_THREADS"] = "1"
import torch, numpy as np, pandas as pd
torch.set_num_threads(1)
import pytorch_lightning as pl
import shapely, threadpoolctl, scipy
print("python", sys.version.split()[0], "torch", torch.__version__, "pl", pl.__version__, "numpy", np.__version__, "pandas", pd.__version__,
      "scipy", scipy.__version__, "shapely", shapely.__version__)
W = os.environ["QUAKE_WORKDIR"]
REPO = f"{W}/.cache/forecast_v4/ml/recast_repo"
sys.path.append(REPO)
t0 = time.time()
import eq
print("eq imported from", eq.__file__, f"{time.time()-t0:.1f}s")
import etas
from etas.inversion import _time_integral
print("etas ok", getattr(etas, "__version__", "?"))
m = eq.models.RecurrentTPP(context_size=32, num_components=32, dropout_proba=0.1, learning_rate=5e-2)
print("params", sum(p.numel() for p in m.parameters()), "hparams", dict(m.hparams))

# %% [273] 2026-12-11 15:59 UTC | Check that shared libraries and pickles load in the RECAST env
import os, sys, time, pickle
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
lim = threadpool_limits(1)
W = os.environ["QUAKE_WORKDIR"]
for p in ["forecast_v4/h2h", "forecast_v3", "forecast_v2", "etasfast"]:
    if p not in sys.path:
        sys.path.insert(0, p)
t0 = time.time()
g = {}
exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
print("st_lib", f"{time.time()-t0:.1f}s")
A = pickle.load(open(f"{W}/.cache/forecast_v3/zone_m40.pkl", "rb"))
F0 = pickle.load(open(f"{W}/.cache/forecast_v3/fits_2000_2009.pkl", "rb"))
FT = pickle.load(open(f"{W}/.cache/forecast_v3/steps345_fits.pkl", "rb"))
print("pickles ok", type(A[g['ZN'][0]]), FT["F3"])
import h2h, variants as vr
print("h2h, variants ok", f"{time.time()-t0:.1f}s")
print(os.listdir(f"{W}/.cache/forecast_v4/h2h"))

# %% [274] 2026-12-11 16:02 UTC | Check the forecast model class and rescore the flexible fits
import os, sys, time, pickle, json
os.environ["OMP_NUM_THREADS"] = "1"
from threadpoolctl import threadpool_limits
sys.path.insert(0, "forecast_v4/be")
import numpy as np, pandas as pd
import belib as bl, betvc as tv, fetas as fe, nandan as nd

g, A, FITS0 = bl.load_data()
ZN = g["ZN"]
DEV = pickle.load(open(f"{bl.CACHE}/dev_B_terms.pkl", "rb"))
FT = pickle.load(open(f"{bl.CACHE}/fits_tvc_s02q2_2000_2009.pkl", "rb"))
G_, H_ = 5.623 - 0.4, 1.395
wk = bl.weeks(); edges = np.r_[wk, wk[-1] + 7.0]
# 1) FModel vs belib ZoneM on the same (etasfast var) fit, one zone
z = "OK/PA#0"; f = FT[z]
main, sub = bl.dev_parents(g, A, z, f["mc"])
zm_b = tv.model_from_fit(g, z, f, main)
m = np.round(main["m"], 1)
M = dict(t=main["t"], la=main["la"], lo=main["lo"], m=m, mcc=tv.mc_current(main["t"], m, f["mc"], G_, H_))
fz = fe.FZone(z, M, None, f["mc"], f["beta"], bl.FIT1, bl.FIT2, aux0=0.0)
fz.pbg = np.asarray(f["P_background"]); assert np.allclose(fz.zeta, f["zeta"])
th = f["theta"]
thf = dict(log10_k0=th["log10_k0"], a=th["a"], c0=th["log10_c"], c1=0.0, om0=th["omega"], om1=0.0, log10_tau=th["log10_tau"],
           log10_d=th["log10_d"], gamma=th["gamma"], rho=th["rho"])
zm_f = fe.model_from_fit(g, fz, thf, M, None)
r = DEV[z]
a1 = zm_b.rate(r["qt"], r["qla"], r["qlo"], bl.DL); a2 = zm_f.rate(r["qt"], r["qla"], r["qlo"], bl.DL)
e1 = zm_b.expected(edges, bl.DL); e2 = zm_f.expected(edges, bl.DL)
print(f"{z}: max rel rate diff {np.max(np.abs(a2/a1-1)):.2e}, max rel weekly count diff {np.max(np.abs(e2/e1-1)):.2e}", flush=True)
# 2) rescore the fetas fits
res = pickle.load(open(f"{bl.CACHE}/nandan_global_dev.pkl", "rb"))
with threadpool_limits(1):
    zones, inputs = nd.build_zones(g, A, ZN, "dev", bl.FIT1, bl.FIT2, aux0=0.0)
    for name in ("global_std_aux", "global_mdok_aux"):
        for fz_ in zones:
            fz_.pbg = res[name]["pbg"][fz_.z]
        MOD = nd.models(g, zones, inputs, res[name]["theta"][0], name=name)
        gain, ci, D, N, per = bl.dev_score(g, MOD, DEV, return_terms=True)
        res[name]["dev"] = (gain, ci)
        worst = sorted(per.items(), key=lambda kv: kv[1][0])[:3]
        print(f"{name} over B (2010-2019, 1 h): {gain:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]; worst zones {[(k, round(v[0],1), v[1]) for k, v in worst]}", flush=True)
pickle.dump(res, open(f"{bl.CACHE}/nandan_global_dev.pkl", "wb"))
# 3) the per-zone fetas STAI fits
FS = pickle.load(open(f"{bl.CACHE}/fetas_stai_std_2000_2009.pkl", "rb"))
MOD = {}
with threadpool_limits(1):
    for z in ZN:
        f = FT[z]; main, sub = bl.dev_parents(g, A, z, f["mc"]); m = np.round(main["m"], 1)
        M = dict(t=main["t"], la=main["la"], lo=main["lo"], m=m, mcc=tv.mc_current(main["t"], m, f["mc"], G_, H_))
        fz = fe.FZone(z, M, None, f["mc"], f["beta"], bl.FIT1, bl.FIT2, aux0=0.0); fz.pbg = FS[z]["pbg"]
        MOD[z] = fe.model_from_fit(g, fz, FS[z]["theta"], M, None)
    gain, ci, D, N, per = bl.dev_score(g, MOD, DEV, return_terms=True)
print(f"per-zone fetas STAI over B: {gain:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]; CA\\ND#0 term {per['CA\\ND#0']}")

# %% [275] 2026-12-11 16:02 UTC | Build dev sequences, time 3 RECAST epochs, verify the evaluator
import os, sys, time, pickle, importlib
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd, torch
torch.set_num_threads(1)
from threadpoolctl import threadpool_limits
lim = threadpool_limits(1)
W = os.environ["QUAKE_WORKDIR"]
sys.path.insert(0, "forecast_v4/ml/recast")
import recast_lib as rl
importlib.reload(rl)
g = {}
exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
ZN = g["ZN"]
cats = [rl.events_study(g, z) for z in ZN]
mcs = [g["ZMC"][z] for z in ZN]
# data checks
nz = sum(int((np.diff(t) <= 0).sum()) for t, m in cats)
print("non-increasing inter-event gaps in study catalogs:", nz, "| min gap (s):", min(np.diff(t).min() for t, m in cats) * 86400)
print("min mark:", min((m - mc).min() for (t, m), mc in zip(cats, mcs)), "max mark:", max((m - mc).max() for (t, m), mc in zip(cats, mcs)))
T_TR0, T_VA0, T_VA1 = rl.td("2000-01-01"), rl.td("2007-01-01"), rl.td("2010-01-01")
tr, va = rl.split_sequences(cats, mcs, 0.0, T_TR0, T_VA0, T_VA1)
ntr = sum(s.num_nll_events for s in tr); nva = sum(s.num_nll_events for s in va)
print(f"train NLL events {ntr}, val NLL events {nva}; max train seq len {max(len(s) for s in tr)}, max val len {max(len(s) for s in va)}")
# timing: 3 epochs with the authors' settings
t0 = time.time()
model, info, hist = rl.train_recast(tr, va, f"{rl.CACHE}/ckpt_timing", seed=0, max_epochs=3, log_every=1)
print(f"3 epochs: {time.time()-t0:.1f} s", info["best_val_loss"], info["tau_mean"], info["mag_mean"])
print(hist.to_string())
# check numpy mixture vs torch on the (barely trained) model, and delay-0 temporal LL vs eq NLL on the val window
fc = rl.Forecaster(model, cats[22][0], cats[22][1], mcs[22], 0.0, T_VA1)
import copy
md = copy.deepcopy(model).double().eval()
seq = rl.make_sequence(fc.t, fc.m, mcs[22], 0.0, T_VA1, 0.0, dtype=torch.float64)
with torch.no_grad():
    ctx = md.get_context(rl.eq.data.Batch.from_list([seq]))[0]
    d = md.get_inter_time_dist(ctx)
    x = torch.as_tensor(np.random.default_rng(0).uniform(0.01, 30, ctx.shape[0]))
    lh_t = d.log_hazard(x).numpy(); ls_t = d.log_survival(x).numpy()
kk = np.arange(ctx.shape[0])
print("max |log hazard numpy - torch|", np.abs(fc.log_haz(kk, x.numpy()) - lh_t).max(), " max |log surv diff|", np.abs(fc.log_surv(kk, x.numpy()) - ls_t).max())
# delay-0 log-likelihood on the val window from the Forecaster vs the eq nll_loss of the val sequence (float64 model)
tz = fc.t[(fc.t >= T_VA0) & (fc.t < T_VA1)]
ll_fc = fc.log_intensity(tz, 0.0).sum() - (fc.cumulative(np.array([T_VA1]), 0.0)[0] - fc.cumulative(np.array([T_VA0]), 0.0)[0])
vs = rl.make_sequence(fc.t, fc.m, mcs[22], 0.0, T_VA1, T_VA0, dtype=torch.float64)
with torch.no_grad():
    nll = md.nll_loss(rl.eq.data.Batch.from_list([vs])).item()
print(f"zone {ZN[22]}: val-window LL Forecaster {ll_fc:.6f}  eq nll_loss x duration {-nll * (T_VA1 - T_VA0):.6f}")

# %% [276] 2026-12-11 16:02 UTC | Export zone metadata and catalogs to neutral files; check dev inputs
import os, json, pickle, time
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
from shapely.geometry import Polygon
W = os.environ["QUAKE_WORKDIR"]
OUT = f"{W}/.cache/forecast_v4/ml/fern/prep"; os.makedirs(OUT, exist_ok=True)
g = {}; exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
ZN = g["ZN"]; ZMC = g["ZMC"]; BETA = g["BETA"]
A = pickle.load(open(f"{W}/.cache/forecast_v3/zone_m40.pkl", "rb"))
meta = dict(ZN=ZN, ZMC={z: float(ZMC[z]) for z in ZN}, BETA={z: float(BETA[z]) for z in ZN},
            coords={z: g["zones"][z]["coords"] for z in ZN}, L0={z: float(g["zones"][z]["L0"]) for z in ZN})
json.dump(meta, open(f"{OUT}/zones_meta.json", "w"))
arr = {}
rows = []
for zi, z in enumerate(ZN):
    a = A[z].sort_values("t", kind="stable").reset_index(drop=True)
    for c in ("t", "latitude", "longitude", "magnitude", "depth"):
        arr[f"{zi}_{c}"] = a[c].to_numpy(float)
    arr[f"{zi}_id"] = a["id"].astype(str).to_numpy()
    mc = ZMC[z]; poly = Polygon(g["zones"][z]["coords"])
    tg = a[a.magnitude >= mc - 0.05]
    dup = int((np.diff(tg.t.to_numpy()) <= 0).sum())
    dup40 = int((np.diff(a.t.to_numpy()) <= 0).sum())
    k09 = (tg.t >= 3652) & (tg.t < 7305); k19 = (tg.t >= 7305) & (tg.t < 10959)
    rows.append(dict(zone=z, mc=mc, area=poly.area, n09=int(k09.sum()), n19=int(k19.sum()), dup_t_mc=dup, dup_t_40=dup40,
                     frac_mag_round=float(np.mean(np.isclose(a.magnitude * 10, np.round(a.magnitude * 10)))),
                     nan_depth=int(a.depth.isna().sum()), min_dt_s=float(np.diff(tg.t.to_numpy()).min() * 86400) if len(tg) > 1 else np.nan))
np.savez(f"{OUT}/zone_catalogs.npz", **arr)
R = pd.DataFrame(rows)
print("sum n*area 2000-2009:", float((R.n09 * R.area).sum()), " 2010-2019:", float((R.n19 * R.area).sum()))
print("cells at 0.5 deg (in-poly approx):", float(R.area.sum() / 0.25), "; examples full grid 2000-09:", float((R.n09 * R.area).sum() / 0.25))
print(R[["dup_t_mc", "dup_t_40", "nan_depth"]].sum().to_dict(), "min frac rounded mags", R.frac_mag_round.min())
print(R.sort_values("min_dt_s").head(5)[["zone", "min_dt_s", "dup_t_mc"]].to_string())
# dev inputs saved by validate_dev: targets vs zone_m40 targets
import sys; sys.path.insert(0, "forecast_v4/h2h"); import h2h
inp = h2h.load_inputs(f"{W}/.cache/forecast_v4/h2h/dev_inputs_2010_2019_1h.pkl")
tA = h2h.targets_from(A, ZN, *h2h.DEV)
same = len(tA) == len(inp.targets) and np.array_equal(tA.zone.to_numpy(), inp.targets.zone.to_numpy()) and np.allclose(tA.t.to_numpy(), inp.targets.t.to_numpy(), atol=1e-6)
print("dev inputs models:", list(inp.models), "targets", len(inp.targets), "zone_m40 targets", len(tA), "identical:", same,
      "| beta/mc match:", np.allclose(inp.beta, [BETA[z] for z in ZN]), np.allclose(inp.mc, [ZMC[z] for z in ZN]), "| delay", inp.delay, "edges", inp.edges[:3], inp.nb)
print("max |la diff|", np.abs(tA.la.to_numpy() - inp.targets.la.to_numpy()).max(), "max |lo diff|", np.abs(tA.lo.to_numpy() - inp.targets.lo.to_numpy()).max())

# %% [277] 2026-12-11 16:03 UTC | Train RECAST on 2000-2009 with the authors' two learning-rate settings
exec(open("forecast_v4/ml/recast/train_dev.py").read())

# %% [278] 2026-12-11 16:04 UTC | Calibrate the Nandan-style model for the delay and score
import os, sys, time, pickle, json
os.environ["OMP_NUM_THREADS"] = "1"
from threadpoolctl import threadpool_limits
sys.path.insert(0, "forecast_v4/be")
import numpy as np, pandas as pd
import belib as bl, betvc as tv, fetas as fe, nandan as nd, becal as bc

g, A, FITS0 = bl.load_data()
ZN = g["ZN"]
DEV = pickle.load(open(f"{bl.CACHE}/dev_B_terms.pkl", "rb"))
res = pickle.load(open(f"{bl.CACHE}/nandan_global_dev.pkl", "rb"))
name = "global_mdok_aux"
t0 = time.time()
with threadpool_limits(1):
    zones, inputs = nd.build_zones(g, A, ZN, "dev", bl.FIT1, bl.FIT2, aux0=0.0)
    for fz in zones:
        fz.pbg = res[name]["pbg"][fz.z]
    MOD = nd.models(g, zones, inputs, res[name]["theta"][0], name=name)
    T = {}
    for dl in (0.0, bl.DL):
        T[dl] = [bc.terms(MOD[fz.z], inputs[fz.z][0], nd.WORLD, fz.beta, bl.FIT1, bl.FIT2, dl) for fz in zones]
print(f"terms {time.time()-t0:.0f} s; unobserved share of main expected (instant):", flush=True)
out = {}
for dl in (0.0, bl.DL):
    for parts in (["main", "aux"], ["bg", "main", "aux"], ["aux"]):
        k, dll = bc.fit_scales(T[dl], parts)
        out[(dl, tuple(parts))] = (k, dll)
        print(f"delay {dl*24:.0f} h, parts {parts}: scales {({p: round(v, 4) for p, v in k.items()})}, dLL {dll:.1f}", flush=True)
rows = []
with threadpool_limits(1):
    for (dl, parts), (k, dll) in out.items():
        for z in ZN:
            MOD[z].scale = dict(k)
        gain, ci = bl.dev_score(g, MOD, DEV)
        rows.append(dict(fit_delay_h=dl * 24, parts="+".join(parts), **{f"k_{p}": v for p, v in k.items()}, gain=gain, lo=ci[0], hi=ci[1]))
        print(f"scored: fit delay {dl*24:.0f} h, {parts}: over B {gain:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]", flush=True)
pd.DataFrame(rows).to_csv(f"{bl.CACHE}/dev_nandan_calibration.csv", index=False)
pickle.dump(out, open(f"{bl.CACHE}/nandan_calibration_2000_2009.pkl", "wb"))

# %% [279] 2026-12-11 16:09 UTC | Fit per-zone models partially pooled toward the global fit
import os, sys, time, pickle, json
os.environ["OMP_NUM_THREADS"] = "1"
from threadpoolctl import threadpool_limits
sys.path.insert(0, "forecast_v4/be")
import numpy as np, pandas as pd
import belib as bl, betvc as tv, fetas as fe, nandan as nd, becal as bc

g, A, FITS0 = bl.load_data()
ZN = g["ZN"]
DEV = pickle.load(open(f"{bl.CACHE}/dev_B_terms.pkl", "rb"))
res = pickle.load(open(f"{bl.CACHE}/nandan_global_dev.pkl", "rb"))
thG = res["global_mdok_aux"]["theta"][0]
xG = np.array([thG[k] for k in fe.NAMES])
with threadpool_limits(1):
    zones, inputs = nd.build_zones(g, A, ZN, "dev", bl.FIT1, bl.FIT2, aux0=0.0)
SIG = {"P1_all": np.array([0.5, 0.5, 0.5, 0.2, 0.1, 0.05, 0.5, 0.3, 0.3, 0.3]),
       "P2_k0": None}
out = {}
for name in ("P2_k0", "P1_all"):
    t0 = time.time()
    for fz in zones:
        fz.pbg = res["global_mdok_aux"]["pbg"][fz.z].copy(); fz.log_s = 0.0
    if name == "P2_k0":
        free = np.array([n == "log10_k0" for n in fe.NAMES]); iv = np.zeros(10); iv[0] = 1 / 0.5 ** 2
    else:
        free = np.ones(10, bool); iv = 1 / SIG[name] ** 2
    with threadpool_limits(1):
        r = fe.fit(zones, [thG] * len(zones), free=free, groups=[[i] for i in range(len(zones))], priors=[(xG, iv)] * len(zones))
    TH = r["theta"]
    dk = np.array([t["log10_k0"] - thG["log10_k0"] for t in TH])
    print(f"{name}: fitted in {time.time()-t0:.0f} s, EM iterations {r['iterations']}; log10_k0 shift: sd {dk.std():.3f}, range {dk.min():.2f}..{dk.max():.2f}", flush=True)
    with threadpool_limits(1):
        MOD = nd.models(g, zones, inputs, TH, name=name)
        gain0, ci0 = bl.dev_score(g, MOD, DEV)
        T1 = [bc.terms(MOD[fz.z], inputs[fz.z][0], nd.WORLD, fz.beta, bl.FIT1, bl.FIT2, bl.DL) for fz in zones]
        k, dll = bc.fit_scales(T1, ["bg", "main", "aux"])
        for z in ZN:
            MOD[z].scale = dict(k)
        gain1, ci1 = bl.dev_score(g, MOD, DEV)
    out[name] = dict(theta=TH, pbg={fz.z: fz.pbg.copy() for fz in zones}, dev=(gain0, ci0), scales=k, dev_cal=(gain1, ci1))
    print(f"   over B: {gain0:.4f} [{ci0[0]:.4f}, {ci0[1]:.4f}]; calibrated at 1 h {({p: round(v, 3) for p, v in k.items()})}: {gain1:.4f} [{ci1[0]:.4f}, {ci1[1]:.4f}]", flush=True)
    pickle.dump(out, open(f"{bl.CACHE}/partial_pooling_dev.pkl", "wb"))

# %% [280] 2026-12-11 16:11 UTC | Verify FERN feature reimplementation against notebook code
import os, sys, time, json
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.append("forecast_v4/ml/fern")
import numpy as np, pandas as pd
import fern_core as fc
tf = fc.tf_setup()
print("TF", tf.__version__, "| threads", tf.config.threading.get_intra_op_parallelism_threads(), tf.config.threading.get_inter_op_parallelism_threads())
t0 = time.time()
ns = fc.fern_namespace()
print("notebook namespace:", [k for k in ("order_invariant_cnn_model", "cnn_1d_model", "cumulative_hazard_model", "hazard_from_cumulative_hazard",
      "_catalog_features_limited_earthquakes", "SeismicityRateDataSet", "DEFAULT_CATALOG_FUNCTIONS") if k in ns], f"{time.time()-t0:.1f}s")
cfg = dict(fc.BASE_CFG)
zones_p, nb_p = fc.load_zones(True, cfg)
zones_f, nb_f = fc.load_zones(False, cfg)
print("bins", nb_p, nb_f, "| feature quakes FERN+", sum(z.fe['ts'].size for z in zones_p), "FERN", sum(z.fe['ts'].size for z in zones_f))

# ---- check 1: recent-earthquake features vs the notebook's _catalog_features_limited_earthquakes
zn = next(z for z in zones_p if z.name == "PA\\OK#0")
cat = pd.DataFrame(dict(time=zn.fe["ts"], x_utm=zn.fe["x"], y_utm=zn.fe["y"], depth=zn.fe["depth"], magnitude=zn.fe["mag"]))
rng = np.random.RandomState(3)
H = np.sort(np.r_[zn.ts[(zn.t > 7000) & (zn.t < 7400)][:6], fc.EPOCH_1990_S + rng.uniform(7000, 7400, 4) * fc.DAY_S,
                  fc.EPOCH_1990_S + 4000 * fc.DAY_S - 1e5])   # incl. a time with few quakes in the window
la, lo = zn.lattice(0.13, 0.31, 0.5)
x, y = zn.proj(lo, la)
locs = list(zip(x[:7], y[:7]))
space_times = {h: locs for h in H}
N, win = cfg["max_earthquakes"], cfg["recent_window_days"] * fc.DAY_S
ref = ns["_catalog_features_limited_earthquakes"](cat, "time", space_times, win, N, ns["DEFAULT_CATALOG_FUNCTIONS"])
tab = zn.eq_tables(H, N, win)
mine = np.stack([fc.eq_feature_np(np.array(locs), np.repeat(tab[k:k+1], len(locs), 0)) for k in range(H.size)])
print("recent-quake features: shape", ref.shape, mine.shape, "max rel diff", float(np.max(np.abs(mine - ref) / (np.abs(ref) + 1e-12))))
# ---- check 2: seismicity counts vs SeismicityRateDataSet.prepare_features
ds = ns["SeismicityRateDataSet"](earthquake_criterion=lambda df: np.ones(len(df), bool), catalog=cat)
refS = ds.prepare_features(space_times, magnitudes=list(zn.M - 0.05), square_sizes=list(zn.half * 2), lookback_seconds=list(zn.T))
cnt = zn.counts(np.repeat(H, len(locs)), np.tile(x[:7], H.size), np.tile(y[:7], H.size)).reshape(H.size, len(locs), len(zn.M), len(zn.half), len(zn.T))
print("seismicity counts: identical", bool(np.array_equal(refS[..., 0], cnt)), "max count", int(cnt.max()))
consts = zn.setup_consts()
my7 = fc.seis_feature_np(cnt.reshape(-1, cnt[0, 0].size).astype(float), consts)
# notebook uses the nominal threshold value in exp(M); we pass M - 0.05 to it above only for counting
refS2 = ds.prepare_features(space_times, magnitudes=list(zn.M), square_sizes=list(zn.half * 2), lookback_seconds=list(zn.T))
print("other 6 functions match (nominal M):", float(np.max(np.abs(my7[..., 1:] - refS2.reshape(-1, consts.shape[0], 7)[..., 1:]) / (np.abs(refS2.reshape(-1, consts.shape[0], 7)[..., 1:]) + 1e-30))))

# %% [281] 2026-12-11 16:11 UTC | Check features exactly, build model, time training and inference
import os, sys, time, json
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.append("forecast_v4/ml/fern")
import numpy as np, pandas as pd
import fern_core as fc
tf = fc.tf_setup(); ns = fc.fern_namespace()
cfg = dict(fc.BASE_CFG)
zones, n_bins = fc.load_zones(True, cfg)
# ---- recheck recent-quake features (bit-level) on two zones
for zname in ("PA\\OK#0", "SC/AN#0"):
    zn = next(z for z in zones if z.name == zname)
    cat = pd.DataFrame(dict(time=zn.fe["ts"], x_utm=zn.fe["x"], y_utm=zn.fe["y"], depth=zn.fe["depth"], magnitude=zn.fe["mag"]))
    rng = np.random.RandomState(3)
    H = np.sort(np.r_[zn.ts[(zn.t > 7000) & (zn.t < 7400)][:6], fc.EPOCH_1990_S + rng.uniform(7000, 7400, 4) * fc.DAY_S])
    la, lo = zn.lattice(0.13, 0.31, 0.5); x, y = zn.proj(lo, la)
    locs = list(zip(x[:7], y[:7]))
    ref = ns["_catalog_features_limited_earthquakes"](cat, "time", {h: locs for h in H}, cfg["recent_window_days"] * fc.DAY_S, 80, ns["DEFAULT_CATALOG_FUNCTIONS"])
    tab = zn.eq_tables(H, 80, cfg["recent_window_days"] * fc.DAY_S)
    mine = np.stack([fc.eq_feature_np(np.array(locs), np.repeat(tab[k:k+1], len(locs), 0)) for k in range(H.size)])
    print(zname, "recent-quake features max |rel diff| per function:", np.round(np.max(np.abs(mine - ref) / (np.abs(ref) + 1e-300), axis=(0, 1, 2)), 15))
# ---- small training set (2004) and timing
t0 = time.time()
ex = fc.Examples(zones, fc.td("2004-01-01"), fc.td("2005-01-01"), cfg, seed=0)
print(f"Examples 2004: {ex.iv_zone.size} intervals, {ex.n_events} events, {ex.pt_iv.size} points, {time.time()-t0:.1f} s")
rng = np.random.RandomState(0)
t0 = time.time(); idx, w = ex.sample(cfg["p_comp"], rng); arr = ex.arrays(idx, w); print(f"sample {idx.size} + counts {time.time()-t0:.1f} s")
consts = np.stack([z.setup_consts() for z in zones])
t0 = time.time(); sc = fc.fit_scalers(ex, arr, cfg, {z.zi: z.setup_consts() for z in zones}); print(f"scalers {time.time()-t0:.1f} s")
print({k: np.round(v, 4) for k, v in sc.items()})
model, order = fc.build_model(cfg, n_bins, consts.shape[1], consts, sc)
print("inputs", order, "params", model.count_params())
opt, train_step, eval_step = fc.make_fns(model, order, cfg["side_deg"] ** 2)
zone_col = ex.iv_zone[arr["ti"]].astype(np.float64)
perm = rng.permutation(idx.size)
for bs in (32, 128):
    t0 = time.time(); n = 0
    for a in range(0, min(perm.size, 300 * bs), bs):
        sel = perm[a:a + bs]; train_step(*fc.batch_inputs(arr, sel, ex.tables, zone_col)); n += 1
        if n == 5: t1 = time.time()
    print(f"batch {bs}: {(time.time() - t1) / (n - 5) * 1000:.2f} ms/step -> {(time.time() - t1) / (n - 5) / bs * 1e6:.1f} us/example")
t0 = time.time(); L = fc.total_loss(eval_step, arr, ex.tables, zone_col); te_ = time.time() - t0
print(f"eval loss {L:.1f} over {idx.size} ex in {te_:.1f} s ({te_ / idx.size * 1e6:.1f} us/example)")
# ---- head check: numpy head vs full model
emb_model, Hh = fc.head_parts(model)
sel = perm[:2000]
eq, se, lb, dt, mk, ww = fc.batch_inputs(arr, sel, ex.tables, zone_col)
_, cum, haz = eval_step(eq, se, lb, dt, mk, ww)
d = {"current_location": lb, "delta_time": dt, "earthquakes": eq, "earthquakes_mask": mk, "seismicity": se}
emb = emb_model([d[n] for n in order], training=False).numpy()
ldt = (np.log(dt) - sc["dt_mean"]) / sc["dt_std"]
lam, dlam = fc.head_np(Hh, emb, ldt)
haz_np = dlam[:, 0] / (sc["dt_std"] * dt[:, 0]) * 86400 / cfg["side_deg"] ** 2
print("head check: max |Lambda diff|", float(np.max(np.abs(lam[:, 0] - cum.numpy()[:, 0]))), " max rel hazard diff", float(np.max(np.abs(haz_np - haz.numpy()[:, 0]) / haz.numpy()[:, 0])))
t0 = time.time()
for _ in range(3): emb_model([d[n] for n in order], training=False)
print(f"embedding throughput: {(time.time()-t0)/3/2000*1e6:.1f} us/example (batch 2000)")

# %% [282] 2026-12-11 16:14 UTC | Verify twin encoders and location lookup equal notebook models
import os, sys, time, json
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.append("forecast_v4/ml/fern")
import numpy as np
import fern_core as fc
tf = fc.tf_setup(); ns = fc.fern_namespace()
cfg = dict(fc.BASE_CFG)
cat = np.load(f"{fc.PREP}/zone_catalogs.npz")
dep = np.concatenate([cat[f"{i}_depth"] for i in range(57)])
print("negative depths:", int((dep < 0).sum()), "of", dep.size, "min", dep.min())
# ---- twin equivalence with copied weights
l2 = tf.keras.regularizers.l2(1e-4)
oi, c1 = fc.twin_builders()
rng = np.random.RandomState(0)
for (fa, fb, args, shp) in [(ns["order_invariant_cnn_model"], oi, ("a", (80, 10), [16, 8], "tanh", l2), (80, 10)),
                            (ns["cnn_1d_model"], c1, ("b", (125, 7), [16, 8], [16], "tanh", l2), (125, 7))]:
    m0 = fa(*args) if fa is ns["order_invariant_cnn_model"] else fa(args[0], args[1], args[2], args[3], args[4], args[5])
    m1 = fb(*args) if fb is oi else fb(args[0], args[1], args[2], args[3], args[4], args[5])
    w0 = m0.get_weights(); print("weight shapes notebook", [w.shape for w in w0], "twin", [w.shape for w in m1.get_weights()])
    m1.set_weights(w0)
    x = rng.normal(size=(64,) + shp)
    print("max |out diff|", float(np.max(np.abs(m0(x).numpy() - m1(x).numpy()))), "| reg losses", float(tf.add_n(m0.losses)), float(tf.add_n(m1.losses)))
    # init scale check: std of freshly initialised first kernels (notebook vs twin)
    k0 = [w for w in fa(*args).get_weights() if w.ndim == 4][0] if fa is ns["order_invariant_cnn_model"] else [w for w in fa(*args).get_weights() if w.ndim == 4][0]
    k1 = [w for w in m1.__class__.from_config(m1.get_config()).get_weights() if w.ndim == 4][0] if False else [w for w in (fb(*args)).get_weights() if w.ndim == 4][0]
    print("fresh init max|k| notebook vs twin:", float(np.abs(k0).max()), float(np.abs(k1).max()), "limit", np.sqrt(6 / (shp[1] + shp[1] * args[2][0])))
# ---- location: one-hot Dense (notebook fully_connected_model) vs lookup
fcm = ns["fully_connected_model"]("loc", 50, [16], "tanh", l2)
idx = rng.randint(0, 50, 30)
oh = np.eye(50)[idx]
zones, n_bins = fc.load_zones(False, cfg)
consts = np.stack([z.setup_consts() for z in zones])
sc = dict(eq_mean=np.zeros(10), eq_std=np.ones(10), seis_mean=np.zeros(7), seis_std=np.ones(7), dt_mean=10.0, dt_std=3.0)
model, order = fc.build_model(cfg, 50, consts.shape[1], consts, sc)
lay = model.get_layer("location_onehot_dense")
lay.set_weights(fcm.get_weights())
print("location lookup vs one-hot dense max diff:", float(np.max(np.abs(lay(idx[:, None].astype(float)).numpy() - fcm(oh).numpy()))))

# %% [283] 2026-12-11 16:14 UTC | Time training/eval with twin encoders and check head
import os, sys, time, json
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.append("forecast_v4/ml/fern")
import numpy as np
import fern_core as fc
tf = fc.tf_setup(); ns = fc.fern_namespace()
cfg = dict(fc.BASE_CFG)
zones, n_bins = fc.load_zones(True, cfg)
ex = fc.Examples(zones, fc.td("2004-01-01"), fc.td("2005-01-01"), cfg, seed=0)
rng = np.random.RandomState(0)
idx, w = ex.sample(cfg["p_comp"], rng); arr = ex.arrays(idx, w)
consts = np.stack([z.setup_consts() for z in zones])
sc = fc.fit_scalers(ex, arr, cfg, {z.zi: z.setup_consts() for z in zones})
print("eq scaler", np.round(sc["eq_mean"], 5), np.round(sc["eq_std"], 5))
zone_col = ex.iv_zone[arr["ti"]].astype(np.float64)
for twins in (True, False):
    model, order = fc.build_model(cfg, n_bins, consts.shape[1], consts, sc, twins=twins)
    opt, train_step, eval_step = fc.make_fns(model, order, cfg["side_deg"] ** 2)
    perm = rng.permutation(idx.size)
    for bs in ((32, 256) if twins else (32,)):
        n = 0
        for a in range(0, min(perm.size, 150 * bs), bs):
            sel = perm[a:a + bs]; train_step(*fc.batch_inputs(arr, sel, ex.tables, zone_col)); n += 1
            if n == 5: t1 = time.time()
        dtm = (time.time() - t1) / (n - 5)
        print(f"twins={twins} batch {bs}: {dtm * 1000:.2f} ms/step, {dtm / bs * 1e6:.1f} us/example")
    t0 = time.time(); L = fc.total_loss(eval_step, arr, ex.tables, zone_col); te_ = time.time() - t0
    print(f"twins={twins} eval: loss {L:.2f}, {te_ / idx.size * 1e6:.1f} us/example")
emb_model, Hh = fc.head_parts(model)   # last built (notebook encoders); head identical in both
model, order = fc.build_model(cfg, n_bins, consts.shape[1], consts, sc, twins=True)
opt, train_step, eval_step = fc.make_fns(model, order, cfg["side_deg"] ** 2)
for a in range(0, 50 * 256, 256):
    sel = perm[a:a + 256]; train_step(*fc.batch_inputs(arr, sel, ex.tables, zone_col))
emb_model, Hh = fc.head_parts(model)
sel = perm[:4000]
eq, se, lb, dt, mk, ww = fc.batch_inputs(arr, sel, ex.tables, zone_col)
_, cum, haz = eval_step(eq, se, lb, dt, mk, ww)
d = {"current_location": lb, "delta_time": dt, "earthquakes": eq, "earthquakes_mask": mk, "seismicity": se}
t0 = time.time(); emb = emb_model([d[n] for n in order], training=False).numpy(); te_ = time.time() - t0
ldt = (np.log(dt) - sc["dt_mean"]) / sc["dt_std"]
lam, dlam = fc.head_np(Hh, emb, ldt)
haz_np = dlam[:, 0] / (sc["dt_std"] * dt[:, 0]) * 86400 / cfg["side_deg"] ** 2
print("head check: max |Lambda diff|", float(np.max(np.abs(lam[:, 0] - cum.numpy()[:, 0]))), "max rel hazard diff",
      float(np.max(np.abs(haz_np - haz.numpy()[:, 0]) / haz.numpy()[:, 0])), f"| embedding {te_ / 4000 * 1e6:.1f} us/example")
print("Lambda at dt->0 (offset), median over examples:", float(np.median(fc.head_np(Hh, emb, np.full((emb.shape[0], 1), (np.log(1e-3) - sc['dt_mean']) / sc['dt_std']))[0])))

# %% [284] 2026-12-11 16:17 UTC | Test the blind-window Monte Carlo predictor on one zone
import os, sys, time, importlib, json
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd, torch
torch.set_num_threads(1)
from threadpoolctl import threadpool_limits
_lim = threadpool_limits(1)
sys.path.insert(0, "forecast_v4/ml/recast")
import recast_lib as rl
importlib.reload(rl)
W = os.environ["QUAKE_WORKDIR"]
g = {}
exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
ZN = g["ZN"]
model = rl.eq.models.RecurrentTPP.load_from_checkpoint(f"{rl.CACHE}/dev_lr0.05_s0.ckpt", map_location="cpu").eval()
print("hparams:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in dict(model.hparams).items()})
T1, T2 = 7305.0, 10959.0
z = "KE/PA#0"; zi = ZN.index(z)
t, m = rl.events_study(g, z)
fc = rl.Forecaster(model, t, m, g["ZMC"][z], 0.0, T2)
pred = rl.MCPredictor(model)
# targets: M6+ in 2010-2019
k = (t >= T1) & (t < T2) & (m >= 5.95)
tq = t[k]
gen = torch.Generator().manual_seed(1)
t0 = time.time()
lam, var, p, h = pred.predictive(fc, tq, rl.DL, 4000, gen)
print(f"{k.sum()} targets, predictive in {time.time()-t0:.1f} s; paths {pred.paths}, path-steps {pred.steps}, capped {pred.capped}")
D = pd.DataFrame(dict(t=tq, mag=m[k], p=p, h=h, lam=lam, rel_se=np.sqrt(var) / lam, ratio=lam / h))
print(D.describe().round(4).to_string())
# repeat with a different seed to see Monte Carlo spread in log lam
lam2, var2, _, _ = pred.predictive(fc, tq, rl.DL, 4000, torch.Generator().manual_seed(2))
print("sd of log-lam difference between two seeds:", np.std(np.log(lam) - np.log(lam2)).round(4), " max abs:", np.abs(np.log(lam) - np.log(lam2)).max().round(4))
# expected-count correction for this zone: timing and size
edges = np.r_[T1 + 91.0 * np.arange(0, 40), T2]
t0 = time.time()
C, V, info = pred.correction(fc, edges, rl.DL, 32, torch.Generator().manual_seed(3))
E0 = np.diff(fc.cumulative(edges, rl.DL))
print(f"correction: {info}, {time.time()-t0:.1f} s; E0 total {E0.sum():.1f}, C total {C.sum():.2f} (+{100*C.sum()/E0.sum():.1f}%), MC sd {np.sqrt(V.sum()):.2f}; capped {pred.capped}")
# quadrature check: integrate h itself with the same nodes vs exact
fcq = fc
tt_ = fcq.t; ws, we = tt_ + rl.DL, np.r_[tt_[1:] + rl.DL, np.inf]
print("observed events in period:", int(((t >= T1) & (t < T2)).sum()))

# %% [285] 2026-12-11 16:17 UTC | Pilot FERN+ training run on 2004-2005 for 3 epochs
VARIANT = "fern_plus"; TRAIN = ("2004-01-01", "2006-01-01"); VALID = ("2006-01-01", "2007-01-01"); TAG = "pilot"; MAX_EPOCHS = 3
exec(open("forecast_v4/ml/fern/run_train.py").read())

# %% [286] 2026-12-11 16:17 UTC | Rerun the blind-window Monte Carlo test on one zone
import os, sys, time, importlib, json, warnings
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd, torch
torch.set_num_threads(1)
from threadpoolctl import threadpool_limits
_lim = threadpool_limits(1)
sys.path.insert(0, "forecast_v4/ml/recast")
import recast_lib as rl
importlib.reload(rl)
W = os.environ["QUAKE_WORKDIR"]
g = {}
exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
ZN = g["ZN"]
model = rl.eq.models.RecurrentTPP.load_from_checkpoint(f"{rl.CACHE}/dev_lr0.05_s0.ckpt", map_location="cpu").eval()
T1, T2 = 7305.0, 10959.0
z = "KE/PA#0"
t, m = rl.events_study(g, z)
fc = rl.Forecaster(model, t, m, g["ZMC"][z], 0.0, T2)
print("max shape param over contexts:", fc.shape.max().round(2), " min:", fc.shape.min().round(4))
pred = rl.MCPredictor(model)
k = (t >= T1) & (t < T2) & (m >= 5.95)
tq = t[k]
t0 = time.time()
lam, var, p, h = pred.predictive(fc, tq, rl.DL, 4000, torch.Generator().manual_seed(1))
print(f"{k.sum()} targets, predictive in {time.time()-t0:.1f} s; paths {pred.paths}, path-steps {pred.steps}, capped {pred.capped}")
D = pd.DataFrame(dict(mag=m[k], p=p, h=h, lam=lam, rel_se=np.sqrt(var) / lam, ratio=lam / h))
print(D.describe().round(4).to_string())
lam2, var2, _, _ = pred.predictive(fc, tq, rl.DL, 4000, torch.Generator().manual_seed(2))
print("sd of log-lam difference between two seeds:", np.std(np.log(lam) - np.log(lam2)).round(4), " max abs:", np.abs(np.log(lam) - np.log(lam2)).max().round(4))
edges = np.r_[T1 + 91.0 * np.arange(0, 40), T2]
t0 = time.time()
C, V, info = pred.correction(fc, edges, rl.DL, 32, torch.Generator().manual_seed(3))
E0 = np.diff(fc.cumulative(edges, rl.DL))
print(f"correction: {info}, {time.time()-t0:.1f} s; E0 total {E0.sum():.1f}, C total {C.sum():.2f} (+{100*C.sum()/E0.sum():.1f}%), MC sd {np.sqrt(V.sum()):.2f}; capped {pred.capped}")
print("observed M>=mc events in period:", int(((t >= T1) & (t < T2)).sum()))

# %% [287] 2026-12-11 16:18 UTC | Debug the Monte Carlo component sampling step
import os, sys, time, importlib
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, torch
torch.set_num_threads(1)
sys.path.insert(0, "forecast_v4/ml/recast")
import recast_lib as rl
importlib.reload(rl)
W = os.environ["QUAKE_WORKDIR"]
g = {}
exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
model = rl.eq.models.RecurrentTPP.load_from_checkpoint(f"{rl.CACHE}/dev_lr0.05_s0.ckpt", map_location="cpu").eval()
T1, T2 = 7305.0, 10959.0
z = "KE/PA#0"
t, m = rl.events_study(g, z)
fc = rl.Forecaster(model, t, m, g["ZMC"][z], 0.0, T2)
pred = rl.MCPredictor(model)
k_ = (t >= T1) & (t < T2) & (m >= 5.95)
T = t[k_][:5]
delay = rl.DL
k = fc.index(T, delay); s0 = fc.t[k - 1]; x = T - s0; u = np.maximum(x - delay, 0.0)
print("k", k, "x", x.round(4), "u", u.round(4))
M = 3
gen = torch.Generator().manual_seed(0)
rep = lambda a: torch.as_tensor(np.repeat(np.asarray(a), M, axis=0))
ctx = rep(fc.ctx[k]); sc, sh, lw = rep(fc.scale[k]), rep(fc.shape[k]), rep(fc.logw[k])
uu, xx = rep(u), rep(x)
a_u = sc * uu[:, None] ** sh; a_x = sc * xx[:, None] ** sh
print("a_u finite:", torch.isfinite(a_u).all().item(), "a_x finite:", torch.isfinite(a_x).all().item(), "lw finite:", torch.isfinite(lw).all().item())
fin = torch.isfinite(a_u)
dax = torch.where(fin, a_x - torch.where(fin, a_u, 0.0), 0.0)
logq = torch.where(fin, lw - torch.where(fin, a_u, 0.0) + torch.log(-torch.expm1(-dax).clamp_min(1e-300)), torch.full_like(a_u, -np.inf))
print("logq finite rows:", torch.isfinite(logq).any(1).tolist())
pr = torch.softmax(logq, -1)
print("softmax ok:", torch.isfinite(pr).all().item(), pr.sum(1))
print("lw dtype", lw.dtype, "pr dtype", pr.dtype)
j = torch.multinomial(pr, 1, generator=gen)
print("picked", j[:, 0].tolist())

# %% [288] 2026-12-11 16:18 UTC | Rerun the blind-window Monte Carlo test after the fix
import os, sys, time, importlib, json, warnings
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd, torch
torch.set_num_threads(1)
from threadpoolctl import threadpool_limits
_lim = threadpool_limits(1)
sys.path.insert(0, "forecast_v4/ml/recast")
import recast_lib as rl
importlib.reload(rl)
W = os.environ["QUAKE_WORKDIR"]
g = {}
exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
ZN = g["ZN"]
model = rl.eq.models.RecurrentTPP.load_from_checkpoint(f"{rl.CACHE}/dev_lr0.05_s0.ckpt", map_location="cpu").eval()
T1, T2 = 7305.0, 10959.0
z = "KE/PA#0"
t, m = rl.events_study(g, z)
fc = rl.Forecaster(model, t, m, g["ZMC"][z], 0.0, T2)
pred = rl.MCPredictor(model)
k = (t >= T1) & (t < T2) & (m >= 5.95)
tq = t[k]
t0 = time.time()
lam, var, p, h = pred.predictive(fc, tq, rl.DL, 4000, torch.Generator().manual_seed(1))
print(f"{k.sum()} targets, predictive in {time.time()-t0:.1f} s; paths {pred.paths}, path-steps {pred.steps}, capped {pred.capped}")
D = pd.DataFrame(dict(mag=m[k], p=p, h=h, lam=lam, rel_se=np.sqrt(var) / lam, ratio=lam / h))
print(D.describe().round(4).to_string())
lam2, var2, _, _ = pred.predictive(fc, tq, rl.DL, 4000, torch.Generator().manual_seed(2))
print("sd of log-lam difference between two seeds:", np.std(np.log(lam) - np.log(lam2)).round(4), " max abs:", np.abs(np.log(lam) - np.log(lam2)).max().round(4))
edges = np.r_[T1 + 91.0 * np.arange(0, 40), T2]
t0 = time.time()
C, V, info = pred.correction(fc, edges, rl.DL, 32, torch.Generator().manual_seed(3))
E0 = np.diff(fc.cumulative(edges, rl.DL))
print(f"correction: {info}, {time.time()-t0:.1f} s; E0 total {E0.sum():.1f}, C total {C.sum():.2f} (+{100*C.sum()/E0.sum():.1f}%), MC sd {np.sqrt(V.sum()):.2f}; capped {pred.capped}")
print("observed M>=mc events in period:", int(((t >= T1) & (t < T2)).sum()))

# %% [289] 2026-12-11 16:18 UTC | Train FERN on 2000-2007, validate on 2008-2009
VARIANT = "fern"; TRAIN = ("2000-01-01", "2008-01-01"); VALID = ("2008-01-01", "2010-01-01"); TAG = "dev"
exec(open("forecast_v4/ml/fern/run_train.py").read())

# %% [290] 2026-12-11 16:18 UTC | Train FERN+ on 2000-2007, validate on 2008-2009
VARIANT = "fern_plus"; TRAIN = ("2000-01-01", "2008-01-01"); VALID = ("2008-01-01", "2010-01-01"); TAG = "dev"
exec(open("forecast_v4/ml/fern/run_train.py").read())

# %% [291] 2026-12-11 16:19 UTC | Fit the three delivered models on 2000-2009
import os, sys, time, pickle, json
os.environ["OMP_NUM_THREADS"] = "1"
from threadpoolctl import threadpool_limits
sys.path.insert(0, "forecast_v4/be")
import numpy as np, pandas as pd
import belib as bl, becomp as cp, be_model as bm

g, A, FITS0 = bl.load_data()
ZN = g["ZN"]
sh = cp.shifts()
S = pd.DataFrame(sh).T
print("long-term completeness shifts (decade: mean, share of zones > 0):", {d: (round(S[d].mean(), 3), round((S[d] > 0).mean(), 2)) for d in S.columns}, flush=True)
t0 = time.time()
with threadpool_limits(1):
    st, nd_, be = bm.fit_all(g, A, "2000_2009")
print(f"fits for 2000_2009 in {time.time()-t0:.0f} s; Nandan theta {({k: round(v, 4) for k, v in nd_['theta'].items()})}, EM iterations {nd_['iterations']}", flush=True)
print("BE scales:", {round(d * 1440, 1): {k: round(v, 4) for k, v in s.items()} for d, s in be["scales"].items()}, flush=True)

# %% [292] 2026-12-11 16:20 UTC | Score RECAST against strong ETAS B and S on 2010-2019 at 1 hour
exec(open("forecast_v4/ml/recast/eval_dev.py").read())

# %% [293] 2026-12-11 16:20 UTC | Train the final RECAST on 2000-2019 (validation 2014-2019)
exec(open("forecast_v4/ml/recast/train_final.py").read())

# %% [294] 2026-12-11 16:25 UTC | Score the delivered 2000-2009 models on 2010-2019 against B and S
import os, sys, time, pickle, json
os.environ["OMP_NUM_THREADS"] = "1"
from threadpoolctl import threadpool_limits
sys.path.insert(0, "forecast_v4/be")
import numpy as np, pandas as pd
import belib as bl, becomp as cp, be_model as bm

g, A, FITS0 = bl.load_data()
ZN = g["ZN"]
DEV = pickle.load(open(f"{bl.CACHE}/dev_B_terms.pkl", "rb"))
wk = bl.weeks()
# S weekly terms against B (forecast_v3 steps 3: s, kappa global)
s_, kap = 0.27668434200383557, 0.8336500751449236
DS = np.zeros(wk.size); NS = np.zeros(wk.size)
for z in ZN:
    r = DEV[z]
    d, n = bl.zone_terms(g, z, r["mu"] + kap * (r["tm"] + s_ * r["ts"]), r["mu"] + r["tm"],
                         r["bgw"] + kap * (r["cm"] + s_ * r["cs"]), r["bgw"] + r["cm"], r["qt"])
    DS += d; NS += n
print("S over B:", bl.block_ci(DS, NS), flush=True)
rows = []; TERMS = {"S": (DS, NS)}
for name, builder in [("ETAS-STAI", bm.build_etas_stai), ("Nandan-style global ETAS", bm.build_nandan), ("BE", bm.build_be)]:
    t0 = time.time()
    with threadpool_limits(1):
        MOD = {z: builder(g, z, A, "2000_2009", parents="dev") for z in ZN}
        gain, ci, D, N, per = bl.dev_score(g, MOD, DEV, return_terms=True)
    gS, ciS = bl.block_ci(D - DS, N)
    TERMS[name] = (D, N)
    rows.append(dict(model=name, over_B=gain, B_lo=ci[0], B_hi=ci[1], over_S=gS, S_lo=ciS[0], S_hi=ciS[1], n=int(N.sum())))
    print(f"{name}: over B {gain:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]; over S {gS:.4f} [{ciS[0]:.4f}, {ciS[1]:.4f}] ({time.time()-t0:.0f} s)", flush=True)
R = pd.DataFrame(rows); R.to_csv(f"{bl.CACHE}/dev_delivered_2000_2009.csv", index=False)
pickle.dump(TERMS, open(f"{bl.CACHE}/dev_delivered_terms.pkl", "wb"))
# the alternative (ratio-based) long-term completeness shifts, for comparison only
rs, pooled = cp.ratio_shifts(g, A)
Rr = pd.DataFrame(rs).T; Rm = pd.DataFrame(cp.shifts()).T
print("ratio-based pooled shifts:", {k: round(v, 3) for k, v in pooled.items()}, "; per-zone means:", Rr.mean().round(3).to_dict(),
      "; max-curvature means:", Rm.mean().round(3).to_dict())

# %% [295] 2026-12-11 16:28 UTC | Smoke-test forecaster expected counts and rates on pilot model
import os, sys, time
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.append("forecast_v4/ml/fern")
import numpy as np
import fern_core as fc
import fern_h2h as fh
t0 = time.time()
fx = fc.Forecaster(f"{fh.RUNS}/pilot_fern_plus", weights="weights_best.npz")
print(f"forecaster built {time.time()-t0:.1f} s; cfg N={fx.N}")
edges = fh.h2h.block_bounds(7305.0, 7305.0 + 7 * 26)        # first two 13-week blocks of 2010
for z in ("PA\\OK#0", "SC/AN#0"):
    zn = fx.zone(z)
    t1 = time.time()
    E, V, contrib, hs = fx.expected(z, edges, 1 / 24, seed=0, return_detail=True)
    k = (zn.tg["t"] >= edges[0]) & (zn.tg["t"] < edges[-1])
    print(f"{z}: {hs.size} histories, E per block {np.round(E, 2)}, MC sd {np.round(np.sqrt(V), 3)}, observed M>=mc {np.histogram(zn.tg['t'][k], edges)[0]}, {time.time()-t1:.1f} s")
    # finer, 4 shifts, as a check of the estimator
    E2, V2 = fx.expected(z, edges, 1 / 24, seed=5, n_shifts=4, side=0.5)
    print(f"   side 0.5 x4 shifts: E {np.round(E2, 2)}, sd {np.round(np.sqrt(V2), 3)}")
# log rates at some quakes of PA\OK in 2010
zn = fx.zone("PA\\OK#0")
k = (zn.tg["t"] >= 7305) & (zn.tg["t"] < 7400)
lr = fx.log_rate("PA\\OK#0", zn.tg["t"][k][:10], zn.tg["lat"][k][:10], zn.tg["lon"][k][:10], 1 / 24)
print("ln rate density (per day per km^2):", np.round(lr, 2))

# %% [296] 2026-12-11 16:30 UTC | Ablate the long-term completeness choice for ETAS-STAI
import os, sys, time, pickle, json
os.environ["OMP_NUM_THREADS"] = "1"
from threadpoolctl import threadpool_limits
sys.path.insert(0, "forecast_v4/be")
import numpy as np, pandas as pd
import belib as bl, becomp as cp, be_model as bm

g, A, FITS0 = bl.load_data()
ZN = g["ZN"]
DEV = pickle.load(open(f"{bl.CACHE}/dev_B_terms.pkl", "rb"))
cp.set_ratio_shifts(g, A)
out = {}
for mode in ("none", "ratio"):
    cp.LT_MODE = mode
    t0 = time.time()
    with threadpool_limits(1):
        fit = bm.fit_stai(g, A, "2000_2009")
        MOD = {z: bm.BEModel(bm._fmodel(g, z, A, fit, "dev"), None, "ETAS-STAI") for z in ZN}
        gain, ci, D, N, per = bl.dev_score(g, MOD, DEV, return_terms=True)
    out[mode] = dict(fit=fit, gain=gain, ci=ci, per=per)
    print(f"ETAS-STAI, long-term {mode}: over B {gain:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] ({time.time()-t0:.0f} s)", flush=True)
pickle.dump({k: dict(gain=v["gain"], ci=v["ci"], per=v["per"]) for k, v in out.items()}, open(f"{bl.CACHE}/dev_stai_longterm_ablation.pkl", "wb"))
pickle.dump(out["none"]["fit"], open(f"{bl.CACHE}/fit_stai_2000_2009_ltnone.pkl", "wb"))
pickle.dump(out["ratio"]["fit"], open(f"{bl.CACHE}/fit_stai_2000_2009_ltratio.pkl", "wb"))

# %% [297] 2026-12-11 16:32 UTC | Score the other tied development checkpoint for run-to-run sensitivity
exec(open("forecast_v4/ml/recast/eval_dev_alt.py").read())

# %% [298] 2026-12-11 16:32 UTC | Refit the delivered models, score development, refit on 2000-2019
import os, sys, time, pickle, json
os.environ["OMP_NUM_THREADS"] = "1"
from threadpoolctl import threadpool_limits
sys.path.insert(0, "forecast_v4/be")
import numpy as np, pandas as pd
import belib as bl, becomp as cp, be_model as bm

assert cp.LT_MODE == "none"
g, A, FITS0 = bl.load_data()
ZN = g["ZN"]
DEV = pickle.load(open(f"{bl.CACHE}/dev_B_terms.pkl", "rb"))
t0 = time.time()
with threadpool_limits(1):
    st, nd_, be = bm.fit_all(g, A, "2000_2009")
print(f"2000_2009 fits {time.time()-t0:.0f} s; Nandan theta {({k: round(v, 4) for k, v in nd_['theta'].items()})}; EM {nd_['iterations']}", flush=True)
print("BE scales 2000_2009:", {round(d * 1440, 1): {k: round(v, 4) for k, v in s.items()} for d, s in be["scales"].items()}, flush=True)
# development scores of the delivered objects (parents as forecast_v3 development)
wk = bl.weeks()
s_, kap = 0.27668434200383557, 0.8336500751449236
DS = np.zeros(wk.size); NS = np.zeros(wk.size)
for z in ZN:
    r = DEV[z]
    d, n = bl.zone_terms(g, z, r["mu"] + kap * (r["tm"] + s_ * r["ts"]), r["mu"] + r["tm"], r["bgw"] + kap * (r["cm"] + s_ * r["cs"]), r["bgw"] + r["cm"], r["qt"])
    DS += d; NS += n
rows = [dict(model="S", over_B=bl.block_ci(DS, NS)[0], B_lo=bl.block_ci(DS, NS)[1][0], B_hi=bl.block_ci(DS, NS)[1][1], n=int(NS.sum()))]
TERMS = {"S": (DS, NS)}
for name, builder in [("ETAS-STAI", bm.build_etas_stai), ("Nandan-style global ETAS", bm.build_nandan), ("BE", bm.build_be)]:
    with threadpool_limits(1):
        MOD = {z: builder(g, z, A, "2000_2009", parents="dev") for z in ZN}
        gain, ci, D, N, per = bl.dev_score(g, MOD, DEV, return_terms=True)
    gS, ciS = bl.block_ci(D - DS, N)
    TERMS[name] = (D, N, per)
    rows.append(dict(model=name, over_B=gain, B_lo=ci[0], B_hi=ci[1], over_S=gS, S_lo=ciS[0], S_hi=ciS[1], n=int(N.sum())))
    print(f"{name}: over B {gain:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]; over S {gS:.4f} [{ciS[0]:.4f}, {ciS[1]:.4f}]", flush=True)
pd.DataFrame(rows).to_csv(f"{bl.CACHE}/dev_delivered_2000_2009.csv", index=False)
pickle.dump(TERMS, open(f"{bl.CACHE}/dev_delivered_terms.pkl", "wb"))
t0 = time.time()
with threadpool_limits(1):
    st2, nd2, be2 = bm.fit_all(g, A, "2000_2019")
print(f"2000_2019 fits {time.time()-t0:.0f} s; Nandan theta {({k: round(v, 4) for k, v in nd2['theta'].items()})}; EM {nd2['iterations']}", flush=True)
print("BE scales 2000_2019:", {round(d * 1440, 1): {k: round(v, 4) for k, v in s.items()} for d, s in be2["scales"].items()}, flush=True)

# %% [299] 2026-12-11 16:35 UTC | Retrain FERN on 2000-2009 for the selected 3 epochs
VARIANT = "fern"; TRAIN = ("2000-01-01", "2010-01-01"); VALID = None; TAG = "devfull"; MAX_EPOCHS = 3
exec(open("forecast_v4/ml/fern/run_train.py").read())

# %% [300] 2026-12-11 16:42 UTC | Build FERN dev inputs (2010-2019, 1 h) and info-set check
RUN_TAG = "devfull"; VARIANT = "fern"; WEIGHTS = "weights_best.npz"
exec(open("forecast_v4/ml/fern/run_dev_inputs.py").read())

# %% [301] 2026-12-11 16:42 UTC | Build FERN dev inputs (2010-2019, 1 h) and info-set check
RUN_TAG = "devfull"; VARIANT = "fern"; WEIGHTS = "weights_best.npz"
exec(open("forecast_v4/ml/fern/run_dev_inputs.py").read())

# %% [302] 2026-12-11 16:43 UTC | Cross-check the blind-hour intensity against the official RECAST sampler
import os, sys, time, importlib
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, torch
torch.set_num_threads(1)
sys.path.insert(0, "forecast_v4/ml/recast")
import recast_lib as rl
importlib.reload(rl)
W = os.environ["QUAKE_WORKDIR"]
g = {}
exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
model = rl.eq.models.RecurrentTPP.load_from_checkpoint(f"{rl.CACHE}/dev_lr0.01_s0.ckpt", map_location="cpu").eval()
T1, T2 = 7305.0, 10959.0
z = "PA\\OK#0"
t, m = rl.events_study(g, z)
mc = g["ZMC"][z]
fc = rl.Forecaster(model, t, m, mc, 0.0, T2)
pred = rl.MCPredictor(model)
k = np.nonzero((t >= T1) & (t < T2) & (m >= 5.95))[0]
picks = k[[0, 3, 10, 30]]
eps = rl.DL / 6
rows = []
for i in picks:
    T = t[i]; s = T - rl.DL
    lam, var, p, h = pred.predictive(fc, np.array([T]), rl.DL, 20000, torch.Generator().manual_seed(5))
    # the official sampler: continuations from the history up to s (survival to s known), events counted in (T, T + eps]
    past = rl.make_sequence(t, m, mc, 0.0, s, 0.0, dtype=torch.float32)
    torch.manual_seed(11)
    t0 = time.time()
    with torch.no_grad():
        bt = model.float().sample(batch_size=20000, duration=rl.DL + eps, past_seq=past)
    at = bt.arrival_times.numpy(); msk = bt.mask.numpy() > 0
    n_in = ((at > rl.DL) & (at <= rl.DL + eps) & msk).sum(1)
    est = n_in.mean() / eps; se = n_in.std() / np.sqrt(n_in.size) / eps
    # crude correction: the window (T, T + eps] averages lambda over eps; also give the predictive at T + eps/2 (info still at s)
    lam_mid, _, _, _ = pred.predictive(fc, np.array([T + eps / 2]), rl.DL + eps / 2, 20000, torch.Generator().manual_seed(6))
    rows.append((round(T, 3), round(float(m[i]), 1), round(float(h[0]), 3), round(float(lam[0]), 3), round(float(lam_mid[0]), 3),
                 round(est, 3), round(se, 3), round(time.time() - t0, 1)))
print("zone", z, "| t, mag, hazard no-new-event, E[lam(T)|H(T-1h)] MC, E[lam(T+eps/2)|H(T-1h)] MC, official sampler rate in (T,T+eps], its se, s")
for r in rows:
    print(r)

# %% [303] 2026-12-11 16:44 UTC | Redo the cross-check with the sampler's real events only
import os, sys, time, importlib
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, torch
torch.set_num_threads(1)
sys.path.insert(0, "forecast_v4/ml/recast")
import recast_lib as rl
importlib.reload(rl)
W = os.environ["QUAKE_WORKDIR"]
g = {}
exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
model = rl.eq.models.RecurrentTPP.load_from_checkpoint(f"{rl.CACHE}/dev_lr0.01_s0.ckpt", map_location="cpu").eval()
T1, T2 = 7305.0, 10959.0
z = "PA\\OK#0"
t, m = rl.events_study(g, z)
mc = g["ZMC"][z]
fc = rl.Forecaster(model, t, m, mc, 0.0, T2)
pred = rl.MCPredictor(model)
k = np.nonzero((t >= T1) & (t < T2) & (m >= 5.95))[0]
picks = k[[0, 3, 10, 30]]
eps = rl.DL / 6
N = 40000
print("zone", z, "| T, mag | no-new-event hazard h(T) | MC E[lam(T)|H(T-1h)] | MC average of E[lam(s)|H(T-1h)] over s in (T, T+eps] | official sampler: rate in (T, T+eps] given H(T-1h) (se)")
for i in picks:
    T = t[i]; s = T - rl.DL
    lam, var, p, h = pred.predictive(fc, np.array([T]), rl.DL, N, torch.Generator().manual_seed(5))
    # information fixed at s = T - 1h: E[lam(T + a) | H(s)] = predictive at time T + a with delay 1h + a
    aa = (np.arange(6) + 0.5) / 6 * eps
    lam_w = np.mean([pred.predictive(fc, np.array([T + a]), rl.DL + a, N, torch.Generator().manual_seed(6 + j))[0][0] for j, a in enumerate(aa)])
    past = rl.make_sequence(t, m, mc, 0.0, s, 0.0, dtype=torch.float32)
    torch.manual_seed(11)
    with torch.no_grad():
        bt = model.float().sample(batch_size=N, duration=rl.DL + eps, past_seq=past)
    at = bt.arrival_times.numpy()
    real = np.arange(at.shape[1])[None, :] < bt.end_idx.numpy()[:, None]
    n_in = ((at > rl.DL) & (at <= rl.DL + eps) & real).sum(1)
    est = n_in.mean() / eps; se = n_in.std() / np.sqrt(N) / eps
    print(f"{T:.3f} M{m[i]:.1f} | h {h[0]:.3f} | MC {lam[0]:.3f} | MC window {lam_w:.3f} | sampler {est:.3f} ({se:.3f})", flush=True)

# %% [304] 2026-12-11 16:46 UTC | Cross-check excluding the sampler's end-of-window entries
import os, sys, time, importlib
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, torch
torch.set_num_threads(1)
sys.path.insert(0, "forecast_v4/ml/recast")
import recast_lib as rl
importlib.reload(rl)
W = os.environ["QUAKE_WORKDIR"]
g = {}
exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
model = rl.eq.models.RecurrentTPP.load_from_checkpoint(f"{rl.CACHE}/dev_lr0.01_s0.ckpt", map_location="cpu").eval()
T1, T2 = 7305.0, 10959.0
z = "PA\\OK#0"
t, m = rl.events_study(g, z)
mc = g["ZMC"][z]
fc = rl.Forecaster(model, t, m, mc, 0.0, T2)
pred = rl.MCPredictor(model)
k = np.nonzero((t >= T1) & (t < T2) & (m >= 5.95))[0]
picks = k[[0, 3, 10, 30]]
eps = rl.DL / 6
N = 40000
print("zone", z, "| T, mag | no-new-event hazard h(T) | MC average of E[lam(s)|H(T-1h)] over s in (T, T+eps) | official sampler: rate in (T, T+eps) given H(T-1h) (se)")
for i in picks:
    T = t[i]; s = T - rl.DL
    lam, var, p, h = pred.predictive(fc, np.array([T]), rl.DL, N, torch.Generator().manual_seed(5))
    aa = (np.arange(6) + 0.5) / 6 * eps
    lam_w = np.mean([pred.predictive(fc, np.array([T + a]), rl.DL + a, N, torch.Generator().manual_seed(6 + j))[0][0] for j, a in enumerate(aa)])
    past = rl.make_sequence(t, m, mc, 0.0, s, 0.0, dtype=torch.float32)
    torch.manual_seed(11)
    with torch.no_grad():
        bt = model.float().sample(batch_size=N, duration=rl.DL + eps, past_seq=past)
    at = bt.arrival_times.numpy()
    real = np.arange(at.shape[1])[None, :] < bt.end_idx.numpy()[:, None]
    # the sampler clamps a first waiting time beyond the window to the window's end, so a path with no event gets an
    # entry at exactly t_end; count only (T, T + eps) strictly inside
    n_in = ((at > rl.DL) & (at < rl.DL + eps - 1e-6) & real).sum(1)
    est = n_in.mean() / eps; se = n_in.std() / np.sqrt(N) / eps
    print(f"{T:.3f} M{m[i]:.1f} | h {h[0]:.3f} | MC at T {lam[0]:.3f} | MC window {lam_w:.3f} | sampler {est:.3f} ({se:.3f})", flush=True)

# %% [305] 2026-12-11 16:48 UTC | Retrain FERN+ on 2000-2009 for the selected 10 epochs
VARIANT = "fern_plus"; TRAIN = ("2000-01-01", "2010-01-01"); VALID = None; TAG = "devfull"; MAX_EPOCHS = 10
exec(open("forecast_v4/ml/fern/run_train.py").read())

# %% [306] 2026-12-11 16:52 UTC | Check the final RECAST harness interface on a 2019 window (no scoring)
exec(open("forecast_v4/ml/recast/test_final_interface.py").read())

# %% [307] 2026-12-11 16:54 UTC | Check BE rates by brute force and expected counts by numerical integrals
import os, sys, time, pickle, json
os.environ["OMP_NUM_THREADS"] = "1"
from threadpoolctl import threadpool_limits
sys.path.insert(0, "forecast_v4/be")
import numpy as np, pandas as pd
import belib as bl, be_model as bm, be_checks as ck

g, A, FITS0 = bl.load_data()
rng = np.random.default_rng(3)
rows = []
for z in ["BH/CL#0", "OK/PA#0"]:
    t0 = time.time()
    with threadpool_limits(1):
        mod = bm.build_be(g, z, A, "2000_2019")
    a = A[z]; a = a[(a.t >= 7305) & (a.t < 10957)]
    big = a.sort_values("magnitude").iloc[-1]
    p = mod.parents(1 / 24)
    pm = p["sets"]["main"]
    qt = np.r_[big.t + np.array([0.05, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]), rng.uniform(7305, 10957, 8)]
    base = np.r_[np.full(7, big.latitude), pm["la"][rng.integers(0, pm["la"].size, 8)]], np.r_[np.full(7, big.longitude), pm["lo"][rng.integers(0, pm["lo"].size, 8)]]
    qla = base[0] + rng.normal(0, 0.5, 15); qlo = base[1] + rng.normal(0, 0.5, 15)
    for dl in (0.0, 1 / 24):
        with threadpool_limits(1):
            r_m = mod.rate(qt, qla, qlo, dl)
        r_b = ck.brute_rate(mod, qt, qla, qlo, dl)
        rows.append(dict(zone=z, check=f"rate, delay {dl*24:.0f} h (15 points)", max_rel_diff=float(np.max(np.abs(r_m / r_b - 1)))))
    for (T1, T2, lab) in [(big.t, big.t + 7.0, f"week after M{big.magnitude:.1f}"), (8000.0, 8091.0, "13 weeks from day 8000")]:
        with threadpool_limits(1):
            E = float(np.diff(mod.comp_bounds([T1, T2], 1 / 24))[0])
            num = ck.expected_numeric(mod, T1, T2, 1 / 24, g, n_space=60, rng=rng)
        tot_num = num["bg_num"] + num["trig_num"]
        rows.append(dict(zone=z, check=f"expected count, {lab}", model=E, numeric=tot_num, max_rel_diff=abs(E / tot_num - 1),
                         bg_model=num["bg_model"], bg_numeric=num["bg_num"], trig_model=E - num["bg_model"], trig_numeric=num["trig_num"],
                         trig_closed_form_time=num["trig_model_fin"]))
    print(f"{z} checked in {time.time()-t0:.0f} s", flush=True)
R = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(R.round(6).to_string(index=False))
R.to_csv(f"{bl.CACHE}/checks_be_2000_2019.csv", index=False)

# %% [308] 2026-12-11 16:55 UTC | Repeat the checks on the zone of the largest 2010-2019 quake
import os, sys, time, pickle, json
os.environ["OMP_NUM_THREADS"] = "1"
from threadpoolctl import threadpool_limits
sys.path.insert(0, "forecast_v4/be")
import numpy as np, pandas as pd
import belib as bl, be_model as bm, be_checks as ck

g, A, FITS0 = bl.load_data()
mx = {z: float(A[z][(A[z].t >= 7305) & (A[z].t < 10957)].magnitude.max()) for z in g["ZN"] if ((A[z].t >= 7305) & (A[z].t < 10957)).any()}
top = sorted(mx.items(), key=lambda kv: -kv[1])[:3]
print("largest 2010-2019 quakes by zone:", top, flush=True)
z = top[0][0]
rng = np.random.default_rng(4)
rows = []
with threadpool_limits(1):
    mod = bm.build_be(g, z, A, "2000_2019")
a = A[z]; a = a[(a.t >= 7305) & (a.t < 10957)]
big = a.sort_values("magnitude").iloc[-1]
qt = big.t + np.array([0.042, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0, 60.0, 120.0])
qla = big.latitude + rng.normal(0, 1.0, 15); qlo = big.longitude + rng.normal(0, 1.0, 15)
for dl in (0.0, 1 / 24, 1.0):
    with threadpool_limits(1):
        r_m = mod.rate(qt, qla, qlo, dl)
    r_b = ck.brute_rate(mod, qt, qla, qlo, dl)
    rows.append(dict(check=f"rate, delay {dl*24:.0f} h", max_rel_diff=float(np.max(np.abs(r_m / r_b - 1)))))
for (T1, T2, lab) in [(big.t, big.t + 7.0, "week after the mainshock"), (big.t + 7.0, big.t + 98.0, "next 13 weeks")]:
    with threadpool_limits(1):
        E = float(np.diff(mod.comp_bounds([T1, T2], 1 / 24))[0])
        num = ck.expected_numeric(mod, T1, T2, 1 / 24, g, n_space=60, rng=rng)
    tot = num["bg_num"] + num["trig_num"]
    rows.append(dict(check=f"expected count, {lab}", max_rel_diff=abs(E / tot - 1), model=E, numeric=tot,
                     time_part_rel_diff=abs(num["trig_model_fin"] / (E - num["bg_model"]) - 1), bg_rel_diff=abs(num["bg_model"] / num["bg_num"] - 1)))
R = pd.DataFrame(rows)
print(f"zone {z}, mainshock M{big.magnitude:.1f} at day {big.t:.3f}")
print(R.to_string(index=False, float_format=lambda v: f"{v:.3e}"))
R.to_csv(f"{bl.CACHE}/checks_be_2000_2019_bigzone.csv", index=False)

# %% [309] 2026-12-11 16:55 UTC | Break down BE's development gain by zone
import os, sys, pickle
sys.path.insert(0, "forecast_v4/be")
import numpy as np, pandas as pd
import belib as bl
T = pickle.load(open(f"{bl.CACHE}/dev_delivered_terms.pkl", "rb"))
D, N, per = T["BE"]
tot = sum(v[0] for v in per.values()); n = sum(v[1] for v in per.values())
P = pd.DataFrame([(z, v[0], v[1]) for z, v in per.items()], columns=["zone", "score", "n"]).sort_values("score", ascending=False)
print(f"BE over B: total score {tot:.1f} nats over {n} quakes (gain {np.exp(tot/n):.4f}); zones with positive score: {(P.score > 0).sum()} of {len(P)}")
print(P.head(5).round(2).to_string(index=False))
print(P.tail(3).round(2).to_string(index=False))
for k in (1, 2):
    s = tot - P.score.iloc[:k].sum(); nn = n - P.n.iloc[:k].sum()
    print(f"without the top {k} zone(s): gain {np.exp(s/nn):.4f}")

# %% [310] 2026-12-11 16:56 UTC | Score FERN against B and S on 2010-2019 with the harness
import os
W = os.environ["QUAKE_WORKDIR"]
FERN_INPUTS = [f"{W}/.cache/forecast_v4/ml/fern/inputs/devfull_fern_dev_2010_2019_1h.pkl"]; TAG = "fern_only"
exec(open("forecast_v4/ml/fern/score_dev.py").read())

# %% [311] 2026-12-11 16:56 UTC | Smoke-test the three builders for both windows
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, "forecast_v4/be")
import numpy as np
import belib as bl, be_model as bm
g, A, FITS0 = bl.load_data()
z = "TO/PA#0"
for name, f in [("ETAS-STAI", bm.build_etas_stai), ("Nandan", bm.build_nandan), ("BE", bm.build_be)]:
    for w in ("2000_2009", "2000_2019"):
        m = f(g, z, A, w)
        qt = np.array([8000.0, 9000.5]); qla = np.array([-20.0, -18.0]); qlo = np.array([0.0, 1.0])
        e = m.comp_bounds([8000.0, 8091.0, 8182.0], 1 / 24)
        p = m.parents(1 / 24)
        print(name, w, "rate", np.round(m.rate(qt, qla, qlo, 1 / 24), 8), "E per 13 weeks", np.round(np.diff(e), 3),
              "sets", {k: len(v["t"]) for k, v in p["sets"].items()}, "bg_scale", round(p["bg_scale"], 3), "bg/day", round(m.bg_day_at(1 / 24), 4))

# %% [312] 2026-12-11 16:57 UTC | Diagnose FERN calibration and cumulative-hazard offset
import os, sys, time, json
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.append("forecast_v4/ml/fern")
import numpy as np
import fern_core as fc
tf = fc.tf_setup()
run = f"{fc.CACHE}/runs/devfull_fern"
fx = fc.Forecaster(run)
cfg = fx.cfg
# training-period lattice (2000-2009), full compensator on a uniform sample of intervals
ex = fc.Examples(fx.zones, fc.td("2000-01-01"), fc.td("2010-01-01"), cfg, seed=cfg["seed"])
rng = np.random.RandomState(7)
iv_pick = np.sort(rng.choice(ex.iv_zone.size, 1500, replace=False))
sel = np.nonzero(np.isin(ex.pt_iv, iv_pick))[0]
arr = ex.arrays(sel, np.ones(sel.size))
zone_col = ex.iv_zone[arr["ti"]].astype(np.float64)
lam_dt, lam_0, nev = 0.0, 0.0, int(arr["mk"].sum())
logh = 0.0
for a in range(0, sel.size, 4096):
    s_ = np.arange(a, min(sel.size, a + 4096))
    eq, se, lb, dt, mk, w = fc.batch_inputs(arr, s_, ex.tables, zone_col)
    d = {"current_location": lb, "delta_time": dt, "earthquakes": eq, "earthquakes_mask": mk, "seismicity": se}
    emb = fx.emb_model([d[n] for n in fx.order], training=False).numpy()
    ldt = (np.log(np.c_[dt[:, 0], np.full(dt.shape[0], 1e-3), np.full(dt.shape[0], 3600.0)]) - fx.sc["dt_mean"]) / fx.sc["dt_std"]
    lam, dl = fc.head_np(fx.H, emb, ldt)
    lam_dt += lam[:, 0].sum(); lam_0 += lam[:, 1].sum()
    haz = dl[:, 0] / (fx.sc["dt_std"] * dt[:, 0])
    logh += np.sum(np.log(haz[mk[:, 0] == 1] * 86400 / 0.25))
print(f"{iv_pick.size} training intervals (of {ex.iv_zone.size}), {sel.size} cells, {nev} targets")
print(f"sum Lambda(dt) = {lam_dt:.1f}  (FERN's compensator; MLE calibration expects about {nev})")
print(f"sum Lambda(1e-3 s) = {lam_0:.1f}  (offset carried by every interval and cell, not part of the hazard)")
print(f"hazard integral = {lam_dt - lam_0:.1f} -> ratio to targets {(lam_dt - lam_0) / nev:.3f}")
# the same expected-count code on a training-period window for comparison with observed
z_obs, z_exp = 0, 0.0
edges = np.array([fc.td("2004-01-01"), fc.td("2006-01-01")])
for zn in fx.zones[:57:4]:
    E, V = fx.expected(zn.zi, edges, 1 / 24)
    k = (zn.tg["t"] >= edges[0]) & (zn.tg["t"] < edges[1])
    z_obs += int(k.sum()); z_exp += float(E.sum())
print(f"2004-2005 (in training), every 4th zone: expected M>=mc {z_exp:.1f} vs observed {z_obs}")

# %% [313] 2026-12-11 17:00 UTC | Build FERN+ dev inputs (2010-2019, 1 h) and info-set check
RUN_TAG = "devfull"; VARIANT = "fern_plus"; WEIGHTS = "weights_best.npz"
exec(open("forecast_v4/ml/fern/run_dev_inputs.py").read())

# %% [314] 2026-12-11 17:02 UTC | Train delay-trained FERN on 2000-2007, validate 2008-2009
VARIANT = "fern"; TRAIN = ("2000-01-01", "2008-01-01"); VALID = ("2008-01-01", "2010-01-01"); TAG = "devd"; OBJECTIVE = "delayed"
exec(open("forecast_v4/ml/fern/run_train.py").read())

# %% [315] 2026-12-11 17:03 UTC | Check BE base adapter, find Tohoku zone, inspect dev inputs
import os, sys, time, json, pickle
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
_lim = threadpool_limits(1)
sys.path.insert(0, "forecast_v4/v4")
import v4lib as v4
import corr as cr
t0 = time.time()
C = v4.load_common()
g, A, ZN = C["g"], C["A"], C["ZN"]
print(f"common {time.time()-t0:.0f} s; {len(ZN)} zones")
# Tohoku zone: the zone holding the 2011 M9 quake
for z in ZN:
    a = A[z]; k = (a.magnitude >= 8.95) & (a.t > 7305) & (a.t < 10959)
    if k.any():
        print("M9 in dev:", z, a[k][["t", "magnitude", "latitude", "longitude"]].to_dict("records"))
SS = json.load(open(f"{v4.V3}/step6_S_settings.json")); F3 = pickle.load(open(f"{v4.V3}/steps345_fits.pkl", "rb"))["F3"]
print("SS", SS, "F3 s,kappa", F3["s"], F3["kappa"])
ZP = pickle.load(open(f"{v4.W}/.cache/forecast_v2/zones_prepared.pkl", "rb"))
z0 = ZN[0]; mp = ZP["MAPS"][z0]["fit"]
print("map fit:", type(mp), mp[0].keys() if isinstance(mp[0], dict) else None, "cref", mp[1], "n la", len(mp[0]["la"]))
ev = g["zone_events"](z0); k = (ev.t >= 3652) & (ev.t < 7305)
print("2000-2009 count/days:", k.sum() / (7305 - 3652), "| zone_events n", len(ev))
# BE adapter checks on three zones
zs = ["OK/PA#0", "SL/AN#0", ZN[20]]
t1 = time.time()
BEM = v4.be_models(g, A, "be", "2000_2009", zones=zs)
print(f"BE models for 3 zones {time.time()-t1:.1f} s")
for z in zs:
    bem = BEM[z]; b = v4.BEBase(bem, v4.DL, g["BETA"][z])
    sets = b.parents()
    rng = np.random.default_rng(5)
    Cc = cr.sample_controls(b, v4.EV1, v4.EV2, v4.DL, 2.0, rng)
    E_exact = float(np.diff(b.comp_bounds(np.array([v4.EV1, v4.EV2]), v4.DL))[0])
    q = slice(0, 500)
    r1 = b.rate(Cc["t"][q], Cc["la"][q], Cc["lo"][q], v4.DL); r2 = bem.rate(Cc["t"][q], Cc["la"][q], Cc["lo"][q], v4.DL)
    print(z, "sets", len(sets), "scales", b.sc, "| Lam sampler", round(Cc["Lam"], 2), "exact", round(E_exact, 2),
          "| n ctl", Cc["t"].size, "req", Cc["n_req"], "| rate diff", float(np.max(np.abs(r1 / r2 - 1))),
          "| bg share", round(Cc["Lbg"] / Cc["Lam"], 3))
print(f"total {time.time()-t0:.0f} s")

# %% [316] 2026-12-11 17:04 UTC | Build BE-base development rows (2000-2009 train, 2010-2019 eval, 1 h)
FAMILY = "be"
exec(open("forecast_v4/v4/dev_rows.py").read())

# %% [317] 2026-12-11 17:04 UTC | Build Nandan-base development rows (2000-2009 train, 2010-2019 eval, 1 h)
FAMILY = "nandan"
exec(open("forecast_v4/v4/dev_rows.py").read())

# %% [318] 2026-12-11 17:08 UTC | Train G on each base (S, Nandan, BE) and score base x G on 2010-2019
exec(open("forecast_v4/v4/dev_fitG.py").read())

# %% [319] 2026-12-11 17:11 UTC | Score FERN and FERN+ against B and S on 2010-2019
import os
W = os.environ["QUAKE_WORKDIR"]
FERN_INPUTS = [f"{W}/.cache/forecast_v4/ml/fern/inputs/devfull_fern_dev_2010_2019_1h.pkl",
               f"{W}/.cache/forecast_v4/ml/fern/inputs/devfull_fern_plus_dev_2010_2019_1h.pkl"]; TAG = "fern_and_plus"
exec(open("forecast_v4/ml/fern/score_dev.py").read())

# %% [320] 2026-12-11 17:11 UTC | Delayed-objective validation loss of standard FERN and FERN+
RUNS_TO_CHECK = [("dev_fern", "weights_best.npz"), ("dev_fern_plus", "weights_best.npz")]
exec(open("forecast_v4/ml/fern/valid_delayed.py").read())

# %% [321] 2026-12-11 17:13 UTC | Final retrain of FERN+ on 2000-2019 for 10 epochs
VARIANT = "fern_plus"; TRAIN = ("2000-01-01", "2020-01-01"); VALID = None; TAG = "final"; MAX_EPOCHS = 10; OBJECTIVE = "standard"
exec(open("forecast_v4/ml/fern/run_train.py").read())

# %% [322] 2026-12-11 17:13 UTC | Rebuild BE-base development rows with a second set of control seeds
FAMILY = "be"; TAG = "_s2"; SEED_TR = 4000; SEED_EV = 5000
exec(open("forecast_v4/v4/dev_rows.py").read())

# %% [323] 2026-12-11 17:13 UTC | Rebuild Nandan-base development rows with a second set of control seeds
FAMILY = "nandan"; TAG = "_s2"; SEED_TR = 4000; SEED_EV = 5000
exec(open("forecast_v4/v4/dev_rows.py").read())

# %% [324] 2026-12-11 17:18 UTC | Compute challengers' log rates at every development row for stacking features
ROWS = [("be", ""), ("nandan", ""), ("S", "")]
exec(open("forecast_v4/v4/dev_stack_rates.py").read())

# %% [325] 2026-12-11 17:18 UTC | Fit G variants: second control seeds and M5.5+ training targets for BE and Nandan bases
VARIANTS = [
    dict(name="be_base", base="be"),
    dict(name="be_base_s2", base="be", tag="_s2"),
    dict(name="nandan_base", base="nandan"),
    dict(name="nandan_base_s2", base="nandan", tag="_s2"),
    dict(name="be_mt55", base="be", mt=5.5),
    dict(name="be_mt55_s2", base="be", tag="_s2", mt=5.5),
    dict(name="nandan_mt55", base="nandan", mt=5.5),
    dict(name="nandan_mt55_s2", base="nandan", tag="_s2", mt=5.5),
    dict(name="be_seed1", base="be", seed=1),
]
exec(open("forecast_v4/v4/dev_variants.py").read())

# %% [326] 2026-12-11 17:18 UTC | Check expected-count integration at 1 vs 0.5 degree lattices
import os, sys, time
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.append("forecast_v4/ml/fern")
import numpy as np
import fern_core as fc
import fern_h2h as fh
inp = fh.h2h.load_inputs(f"{fc.CACHE}/inputs/devfull_fern_plus_dev_2010_2019_1h.pkl")
fx = fc.Forecaster(f"{fh.RUNS}/devfull_fern_plus")
rows = []
for z in ["PA\\OK#0", "NZ\\SA#0", "SB/SS#0", "MS\\BH#0", "SC/AN#0"]:
    zi = inp.zones.index(z)
    t0 = time.time()
    E2, V2 = fx.expected(z, inp.edges, inp.delay, seed=11, side=0.5, n_shifts=2)
    used, usedV = inp.models["FERN+"]["E"][zi], inp.models["FERN+"]["V"][zi]
    zdiff = (used.sum() - E2.sum()) / np.sqrt(usedV.sum() + V2.sum())
    rows.append((z, used.sum(), np.sqrt(usedV.sum()), E2.sum(), np.sqrt(V2.sum()), zdiff, time.time() - t0))
    print(f"{z}: 1-deg x2 (used) {used.sum():.1f} +- {np.sqrt(usedV.sum()):.1f} | 0.5-deg x2 {E2.sum():.1f} +- {np.sqrt(V2.sum()):.1f} | z {zdiff:+.2f} | {time.time()-t0:.0f} s", flush=True)

# %% [327] 2026-12-11 17:24 UTC | Fit and check the blend, then run the development head-to-head for BE x G
BASE = "be"; TAG = ""
exec(open("forecast_v4/v4/dev_h2h.py").read())

# %% [328] 2026-12-11 17:31 UTC | Write the frozen v4 settings file from development results
import os, sys, json, pickle
import numpy as np, pandas as pd
sys.path.insert(0, "forecast_v4/v4")
W = os.environ["QUAKE_WORKDIR"]; OUT = f"{W}/.cache/forecast_v4/v4"; FINAL = f"{OUT}/final"
os.makedirs(FINAL, exist_ok=True)
import corr as cr
bl = json.load(open(f"{OUT}/dev_blend.json"))
base_res = pd.read_csv(f"{OUT}/dev_base_results.csv").set_index("base")
fz = {
  "frozen": "2026-12-11, from development data only (fit 2000-2009, score 2010-2019, 1-hour delay), before any test-period score",
  "base": "be",
  "base_fit": "forecast_v4/be BE refitted on 2000-2019 (fit_be_2000_2019.pkl; be_model.build_be(g, z, A, '2000_2019'), parents: zone_m40 ComCat quakes from 1973)",
  "G": {"size": "tiny", "params": cr.TINY, "features": "forecast_v4/corr baseline set (groups=(), drop=None): forecast_v3 step 6's catalog features with the base's rate, background share and background density",
        "mt_train": 5.0, "stack": [],
        "controls": "drawn from BE's own intensity at the delay, r = 4.8 per expected quake, seed 7000 + zone index",
        "train_window_days": [3652.0, 10957.0], "targets": "zone_m40 quakes at or above completeness, M5+",
        "delays_days": {"1h": 1/24, "instant": 0.0, "10min": 10/1440, "1d": 1.0},
        "constant_features": "dropped before fitting (corr.fit keeps a column only if it takes at least two values)"},
  "blend": {"parts": ["BE x G", "basic ETAS", "map"], "weights": bl["weights"], "keep": bl["keep"], "fit_2010_2016": bl["fit"],
            "check_2017_2019": bl["check"], "check_ci": bl["check_ci"],
            "final_parts": "h2h.BasicETAS (study's 2000-2019 'full' basic ETAS, parents = forecast_v3 final ETAS parents from 1973) spread by h2h.PastMap (30 km smoothing of M >= mc quakes from 1973 to the period start)"},
  "scoring_object": {"controls_per_expected_quake": 9.6, "seed": 31000, "expected_counts": "BE exact + control-variate Monte Carlo term with its variance"},
  "development_choice": {k: dict(base_x_G_over_B=float(base_res.loc[k, "XG_over_B"]), lo=float(base_res.loc[k, "XG_lo"]), hi=float(base_res.loc[k, "XG_hi"]))
                         for k in ("S", "nandan", "be")},
}
json.dump(fz, open(f"{FINAL}/v4_frozen.json", "w"), indent=1)
print(json.dumps(fz, indent=1)[:2500])

# %% [329] 2026-12-11 17:31 UTC | Write the frozen v4 settings file from development results
import os, sys, json, pickle
import numpy as np, pandas as pd
sys.path.insert(0, "forecast_v4/v4")
import v4lib as v4
import corr as cr
OUT = v4.OUT; FINAL = f"{OUT}/final"
os.makedirs(FINAL, exist_ok=True)
bl = json.load(open(f"{OUT}/dev_blend.json"))
base_res = pd.read_csv(f"{OUT}/dev_base_results.csv").set_index("base")
fz = {
  "frozen": "2026-12-11, from development data only (fit 2000-2009, score 2010-2019, 1-hour delay), before any test-period score",
  "base": "be",
  "base_fit": "forecast_v4/be BE refitted on 2000-2019 (fit_be_2000_2019.pkl; be_model.build_be(g, z, A, '2000_2019'), parents: zone_m40 ComCat quakes from 1973)",
  "G": {"size": "tiny", "params": cr.TINY, "features": "forecast_v4/corr baseline set (groups=(), drop=None): forecast_v3 step 6's catalog features with the base's rate, background share and background density",
        "mt_train": 5.0, "stack": [],
        "controls": "drawn from BE's own intensity at the delay, r = 4.8 per expected quake, seed 7000 + zone index",
        "train_window_days": [3652.0, 10957.0], "targets": "zone_m40 quakes at or above completeness, M5+",
        "delays_days": {"1h": 1/24, "instant": 0.0, "10min": 10/1440, "1d": 1.0},
        "constant_features": "dropped before fitting (corr.fit keeps a column only if it takes at least two values)"},
  "blend": {"parts": ["BE x G", "basic ETAS", "map"], "weights": bl["weights"], "keep": bl["keep"], "fit_2010_2016": bl["fit"],
            "check_2017_2019": bl["check"], "check_ci": bl["check_ci"],
            "final_parts": "h2h.BasicETAS (study's 2000-2019 'full' basic ETAS, parents = forecast_v3 final ETAS parents from 1973) spread by h2h.PastMap (30 km smoothing of M >= mc quakes from 1973 to the period start)"},
  "scoring_object": {"controls_per_expected_quake": 9.6, "seed": 31000, "expected_counts": "BE exact + control-variate Monte Carlo term with its variance"},
  "development_choice": {k: dict(base_x_G_over_B=float(base_res.loc[k, "XG_over_B"]), lo=float(base_res.loc[k, "XG_lo"]), hi=float(base_res.loc[k, "XG_hi"]))
                         for k in ("S", "nandan", "be")},
}
json.dump(fz, open(f"{FINAL}/v4_frozen.json", "w"), indent=1)
print(json.dumps(fz, indent=1)[:3000])

# %% [330] 2026-12-11 17:31 UTC | Train the final G on 2000-2019 rows for the 1-hour and instant delays
import os
os.environ["OMP_NUM_THREADS"] = "1"
import sys, time
from threadpoolctl import threadpool_limits
sys.path.insert(0, "forecast_v4/v4")
import v4_final as vf
with threadpool_limits(1):
    for dname in ("1h", "instant"):
        vf.train_final(dname, log=lambda s: print(s, flush=True))

# %% [331] 2026-12-11 17:31 UTC | Train the final G on 2000-2019 rows for the 10-minute and 1-day delays
import os
os.environ["OMP_NUM_THREADS"] = "1"
import sys, time
from threadpoolctl import threadpool_limits
sys.path.insert(0, "forecast_v4/v4")
import v4_final as vf
with threadpool_limits(1):
    for dname in ("10min", "1d"):
        vf.train_final(dname, log=lambda s: print(s, flush=True))

# %% [332] 2026-12-11 17:32 UTC | Tabulate the development head-to-head for v4 and sanity numbers
import os, sys, json
import numpy as np, pandas as pd
W = os.environ["QUAKE_WORKDIR"]; OUT = f"{W}/.cache/forecast_v4/v4"
R = pd.read_csv(f"{OUT}/dev_h2h_v4_2010_2019.csv")
NT = pd.read_csv(f"{OUT}/dev_h2h_v4_no_tohoku.csv")
pick = lambda R, X, Y, Mt=6.0, sc="raw": R[(R.model == X) & (R.ref == Y) & (R.Mt == Mt) & (R.score == sc)].iloc[0]
refs = ["B", "S", "ETAS-STAI", "Nandan", "BE", "ETAS-ensemble", "RECAST", "RECAST0", "SxG", "FERN", "FERN+", "BExG"]
rows = []
for ref in refs:
    a, b, c, d = pick(R, "v4", ref), pick(R, "v4", ref, 6.0, "level"), pick(R, "v4", ref, 7.0), pick(R, "v4", ref, 7.0, "level")
    rows.append(dict(ref=ref, raw6=a.gain, raw6_lo=a.lo, raw6_hi=a.hi, won6=f"{a.zones_won}/{a.zones_with_targets}", sign_p6=a.sign_p,
                     lvl6=b.gain, lvl6_lo=b.lo, lvl6_hi=b.hi, lvl_won6=f"{b.zones_won}/{b.zones_with_targets}",
                     raw7=c.gain, raw7_lo=c.lo, raw7_hi=c.hi, won7=f"{c.zones_won}/{c.zones_with_targets}", lvl7=d.gain, lvl7_lo=d.lo, lvl7_hi=d.hi,
                     mc_se=a.mc_se_nats_per_quake))
T = pd.DataFrame(rows)
T.to_csv(f"{OUT}/dev_v4_summary.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(T.round(4).to_string(index=False))
print("\nsanity, each model over B (raw M6+):")
for m in ["S", "ETAS-STAI", "Nandan", "BE", "ETAS-ensemble", "RECAST", "SxG", "BExG", "FERN", "FERN+", "v4"]:
    r = pick(R, m, "B"); print(f"  {m:<14} {r.gain:.4f} ({r.lo:.4f} to {r.hi:.4f}) E_model {r.E_model:.1f} vs n {r.n_targets}; MC se {r.mc_se_nats_per_quake:.4f}")
print("\nwithout the Tohoku zone (PA\\OK#0):")
for ref in ["BE", "SxG", "Nandan", "ETAS-ensemble", "B"]:
    for sc in ("raw", "level"):
        r = pick(NT, "v4", ref, 6.0, sc); print(f"  {sc:<5} v4 over {ref:<14} {r.gain:.4f} ({r.lo:.4f} to {r.hi:.4f}) zones {r.zones_won}/{r.zones_with_targets}, n={r.n_targets}")
r = pick(NT, "BE", "B"); print(f"  BE over B without Tohoku: {r.gain:.4f} ({r.lo:.4f} to {r.hi:.4f})")
r = pick(NT, "BExG", "BE"); print(f"  BExG over BE without Tohoku: {r.gain:.4f} ({r.lo:.4f} to {r.hi:.4f})")
r = pick(R, "BExG", "BE"); print(f"  BExG over BE (all): {r.gain:.4f} ({r.lo:.4f} to {r.hi:.4f})")

# %% [333] 2026-12-11 17:32 UTC | Report-only try: development head-to-head of the M5.5+-trained G variant (not adopted)
BASE = "be"; TAG = "_alt_mt55"
V4_TERMS = "<workdir>/.cache/forecast_v4/v4/dev_var_be_mt55.pkl"
exec(open("forecast_v4/v4/dev_h2h.py").read())

# %% [334] 2026-12-11 17:33 UTC | Smoke-test the period builder and test-period guard
import os, sys, time
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.append("forecast_v4/ml/fern")
import numpy as np
import fern_core as fc
import fern_h2h as fh
T1, T2 = fc.td("2019-07-01"), fc.td("2020-01-01")
t0 = time.time()
path = fh.build_period_inputs("devfull", (T1, T2), 1 / 24, variant="fern_plus", name="FERN+")
print(f"{time.time() - t0:.0f} s")
# the period guard refuses a test period
for per in ("test_1983_1991", "test_1992_1999", "test_2020_2026"):
    try:
        fh.build_period_inputs("devfull", per, 1 / 24, variant="fern_plus", verbose=False)
        print(per, "NOT refused")
    except PermissionError as e:
        print(per, "refused:", str(e)[:60])
# zones without a target before each test period (the forecaster then uses 1973-01-01 as the first history)
cats, meta = fh.zone_catalogs()
for lab, T in (("1983", fc.td("1983-01-01")), ("1992", fc.td("1992-01-01")), ("2020", fc.td("2020-01-03"))):
    n0 = sum(int(((c.magnitude >= meta["ZMC"][z] - 0.05) & (c.t < T)).sum() == 0) for z, c in cats.items())
    print(f"zones with no M>=mc quake before {lab}: {n0}")

# %% [335] 2026-12-11 17:34 UTC | Check saved FERN inputs merge with harness targets
import os, sys, pickle
import numpy as np, pandas as pd
sys.path.insert(0, "forecast_v4/h2h"); import h2h
W = os.environ["QUAKE_WORKDIR"]
g = {}; exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
ZN = g["ZN"]; BETA = np.array([g["BETA"][z] for z in ZN]); MC = np.array([g["ZMC"][z] for z in ZN])
A = pickle.load(open(f"{W}/.cache/forecast_v3/zone_m40.pkl", "rb"))
T1, T2 = h2h.td("2019-07-01"), h2h.td("2020-01-01")
fern = h2h.load_inputs(f"{W}/.cache/forecast_v4/ml/fern/inputs/devfull_fern_plus_10773_10957_1h.pkl")
base = h2h.H2HInputs("chk", T1, T2, 1 / 24, ZN, BETA, MC, h2h.block_bounds(T1, T2), h2h.targets_from(A, ZN, T1, T2))
m = h2h.merge_inputs([base, fern])
print("merged models:", list(m.models), "| targets", len(m.targets), "| ids equal:", bool((m.targets.id.astype(str).to_numpy() == fern.targets.id.astype(str).to_numpy()).all()))
print("E total", round(float(m.models["FERN+"]["E"].sum()), 1), "| finite log rates:", bool(np.isfinite(m.models["FERN+"]["logr"]).all()))

# %% [336] 2026-12-11 17:36 UTC | Check the final model object's code path reproduces development BE x G exactly
PARTS = (1,); TAGC = "_part1"
exec(open("forecast_v4/v4/check_final_object.py").read())

# %% [337] 2026-12-11 17:40 UTC | Interface check of the frozen v4 object for each delay on 2019 Q4 (inputs only, no scoring)
PARTS = (2,); TAGC = "_part2"
exec(open("forecast_v4/v4/check_final_object.py").read())

# %% [338] 2026-12-11 17:43 UTC | Write v4_frozen_settings.md listing every frozen choice with its development evidence
import os, json
import numpy as np, pandas as pd
W = os.environ["QUAKE_WORKDIR"]; OUT = f"{W}/.cache/forecast_v4/v4"; FIN = f"{OUT}/final"
BR = pd.read_csv(f"{OUT}/dev_base_results.csv").set_index("base")
PR = pd.read_csv(f"{OUT}/dev_base_pairs.csv")
VR = pd.read_csv(f"{OUT}/dev_variants.csv").set_index("variant")
BL = json.load(open(f"{OUT}/dev_blend.json")); BLa = json.load(open(f"{OUT}/dev_blend_alt_mt55.json"))
BB = json.load(open(f"{OUT}/dev_basic_2000_2009.json"))
SUM = pd.read_csv(f"{OUT}/dev_v4_summary.csv").set_index("ref")
R = pd.read_csv(f"{OUT}/dev_h2h_v4_2010_2019.csv"); NT = pd.read_csv(f"{OUT}/dev_h2h_v4_no_tohoku.csv")
RA = pd.read_csv(f"{OUT}/dev_h2h_v4_alt_mt55_2010_2019.csv"); NTA = pd.read_csv(f"{OUT}/dev_h2h_v4_alt_mt55_no_tohoku.csv")
GI = {d: json.load(open(f"{FIN}/G_{d}_info.json")) for d in ("1h", "instant", "10min", "1d")}
C1 = json.load(open(f"{FIN}/check_final_object_part1.json")); C2 = json.load(open(f"{FIN}/check_final_object_part2.json"))
FZ = json.load(open(f"{FIN}/v4_frozen.json"))
pick = lambda R, X, Y, Mt=6.0, sc="raw": R[(R.model == X) & (R.ref == Y) & (R.Mt == Mt) & (R.score == sc)].iloc[0]
f4 = lambda g, lo, hi: f"{g:.3f} ({lo:.3f} to {hi:.3f})"
pr = lambda a, b: PR[(PR.model == a) & (PR.ref == b)].iloc[0]
w = BL["weights"]
L = []
L.append("# v4 frozen settings (forecast_v4, tag v4)\n")
L.append("Frozen 2026-12-11 from development data only: fits on 2000-01-01 to 2010-01-01, scores on 2010-01-01 to "
         "2020-01-03 (888 M6+ quakes, 95 M7+, 54 zones with targets), 1-hour reporting delay. No forecast was scored on "
         "1983-1991, 1992-1999 or 2020-2026. Code: forecast_v4/v4/ (v4lib.py, dev_*.py, v4_final.py, "
         "check_final_object.py). Machine-readable settings: final/v4_frozen.json. Every number below is read from the "
         "files named next to it in .cache/forecast_v4/v4/.\n")
L.append("## The frozen model\n")
L.append(f"v4 = {w[0]:.4f} x (BE x G_delay) + {w[1]:.4f} x basic ETAS + {w[2]:.4f} x map (linear pool of rate densities of "
         "quakes at or above each zone's completeness). BE x G_delay = BE(t, x) exp(f_delay(t, x) + alpha_delay).\n")
L.append("Harness object: `v4_final.build(delay)` (delay 1/24, 0, 10/1440 or 1 day) returns an h2h model named \"v4\" "
         "(prepare, log_rate, expected); `v4_final.save_period_inputs(period, delay, path, allow_test=...)` saves its inputs "
         "for h2h.merge_inputs. Expected counts: BE's exact count plus a control-variate Monte Carlo term over controls drawn "
         "from BE's own intensity (9.6 per expected quake, seed 31000 + zone index), with its variance.\n")
L.append("## Frozen choices and their development evidence\n")
L.append("| # | Choice | Frozen value | Development evidence |\n|---|---|---|---|")
L.append(f"| 1 | Base | BE (forecast_v4/be: Nandan-style global ETAS with per-delay scale factors on background, quakes above completeness and M4 auxiliary quakes) | "
         f"base x G over B, 2010-2019: BE {f4(BR.loc['be','XG_over_B'], BR.loc['be','XG_lo'], BR.loc['be','XG_hi'])}, "
         f"Nandan-style {f4(BR.loc['nandan','XG_over_B'], BR.loc['nandan','XG_lo'], BR.loc['nandan','XG_hi'])}, "
         f"S {f4(BR.loc['S','XG_over_B'], BR.loc['S','XG_lo'], BR.loc['S','XG_hi'])} (dev_base_results.csv). Second control-seed set: "
         f"BE {VR.loc['be_base_s2','over_B']:.4f}, Nandan-style {VR.loc['nandan_base_s2','over_B']:.4f} (dev_variants.csv). Paired: BE x G over "
         f"Nandan x G {f4(pr('bexG','nandanxG').gain, pr('bexG','nandanxG').lo, pr('bexG','nandanxG').hi)}, over S x G "
         f"{f4(pr('bexG','SxG').gain, pr('bexG','SxG').lo, pr('bexG','SxG').hi)} (dev_base_pairs.csv). BE's 1% lead over "
         "Nandan-style held on both control-seed sets (seed-to-seed change 0.2% or less), so it is above control-seed noise, "
         "though inside sampling noise; BE kept. |")
L.append("| 2 | Base fit for the final | BE refitted on 2000-2019 by forecast_v4/be (fit_be_2000_2019.pkl); parents: every zone_m40 ComCat quake from 1973 | "
         "development used the same family fitted on 2000-2009 (fit_be_2000_2009.pkl); BE over B reproduced here as "
         f"{f4(BR.loc['be','base_over_B'], BR.loc['be','base_lo'], BR.loc['be','base_hi'])} (forecast_v4/be reported 1.194) |")
L.append(f"| 3 | Learned correction G | forecast_v4/corr's tiny boosted trees ({FZ['G']['params']}), baseline feature set (66 features), "
         "M5+ training targets, BE as offset, controls drawn from BE's own intensity (4.8 per expected quake) | "
         f"G over BE, 2010-2019: {f4(BR.loc['be','G_over_base'], BR.loc['be','G_lo'], BR.loc['be','G_hi'])}, Monte Carlo SE "
         f"{BR.loc['be','mc_se_nats_per_quake']:.4f} nats per quake, largest single control {100*BR.loc['be','max_ctl_share_of_block']:.1f}% of its block's "
         "expected count; size and feature set from corr's development on S (tiny and the full baseline set best) |")
L.append(f"| 4 | Blend | weights (BE x G, basic ETAS, map) = ({w[0]:.4f}, {w[1]:.4f}, {w[2]:.4f}); kept | fitted on 2010-01-01 to 2017-01-06 "
         f"({BL['fit_n']} M6+): blend over BE x G {BL['fit']:.4f}; checked on 2017-01-06 to 2020-01-03 ({BL['check_n']} M6+): "
         f"{f4(BL['check'], *BL['check_ci'])}, above 1, so kept (dev_blend.json). Development parts: basic ETAS refitted on 2000-2009 "
         f"(K {BB['K']:.4f}, alpha {BB['alpha']:.3f}, c {BB['c']:.4f}, p {BB['p']:.3f}; dev_basic_2000_2009.json; forecast_v3 used the study's "
         "2000-2019 fit here) on the study catalogue, spread by forecast_v2's 2000-2009 map; map = that 30 km map with its 2000-2009 rate |")
L.append("| 5 | Blend parts for the final | h2h.BasicETAS (the study's 2000-2019 basic ETAS, parents from 1973) spread by h2h.PastMap (30 km smoothing of M >= mc quakes from 1973 to the period start), as forecast_v3's final | weights from development (row 4) |")
gi = "; ".join(f"{d}: {GI[d]['rows']} rows, {GI[d]['targets_M5']} M5+ targets, alpha {GI[d]['alpha']:.4f}, {GI[d]['n_features']} features"
               + (f" ({len(GI[d]['dropped_constant'])} constant 1-day-window features dropped)" if GI[d]['dropped_constant'] else "") for d in GI)
L.append(f"| 6 | Final G | retrained per delay on 2000-01-01 to 2020-01-01 rows (BE 2000-2019 at that delay, controls 4.8 per expected quake, seed 7000 + zone index): {gi} | final/G_<delay>.pkl, G_<delay>_info.json |")
L.append(f"| 7 | Scoring object | expected counts from 9.6 controls per expected quake, seed 31000 | the object's code path reproduces development BE x G exactly "
         f"(ln rates at the 888 targets within {C1['dev_code_path']['max_abs_logr_diff']:.0e}, block expected counts identical; check_final_object_part1.json); "
         "frozen objects for all four delays build finite inputs on 2019 Q4 (no scoring; check_final_object_part2.json) |")
L.append("\n## Development head-to-head (harness, 2010-2019, 1 hour; v4 over each model)\n")
L.append("| Challenger | M6+ raw gain (95% CI) | zones won | M6+ level-matched | M7+ raw | M7+ level-matched |\n|---|---|---|---|---|---|")
for ref in ["B", "S", "ETAS-STAI", "Nandan", "BE", "ETAS-ensemble", "RECAST", "SxG", "FERN", "FERN+", "BExG"]:
    s = SUM.loc[ref]
    L.append(f"| {ref} | {f4(s.raw6, s.raw6_lo, s.raw6_hi)} | {s.won6} | {f4(s.lvl6, s.lvl6_lo, s.lvl6_hi)} | {f4(s.raw7, s.raw7_lo, s.raw7_hi)} | {f4(s.lvl7, s.lvl7_lo, s.lvl7_hi)} |")
L.append("\nSource: dev_h2h_v4_2010_2019.csv (dev_v4_summary.csv). Nandan = Nandan-style global ETAS; SxG = corr's S x G; BExG = v4 without the blend; "
         "RECAST and FERN/FERN+ from their agents' saved development inputs. The blend weights were fitted on 2010-2016, so 680 of the 888 M6+ "
         "targets are in-sample for the three blend weights.\n")
L.append("Without the Tohoku zone (PA\\OK#0; 779 M6+), dev_h2h_v4_no_tohoku.csv: " + "; ".join(
    f"v4 over {ref} {f4(pick(NT,'v4',ref).gain, pick(NT,'v4',ref).lo, pick(NT,'v4',ref).hi)}" for ref in ["BE", "ETAS-ensemble", "SxG", "Nandan", "B"])
    + f"; BE x G over BE {f4(pick(NT,'BExG','BE').gain, pick(NT,'BExG','BE').lo, pick(NT,'BExG','BE').hi)}.\n")
L.append("## Every try (step 4 was not triggered: v4 beat every challenger with the interval above 1)\n")
for nm in ["be_base", "be_base_s2", "nandan_base", "nandan_base_s2", "be_mt55", "be_mt55_s2", "nandan_mt55", "nandan_mt55_s2"]:
    v = VR.loc[nm]
    L.append(f"- {nm}: G over its base {f4(v.G_over_base, v.G_over_base_lo, v.G_over_base_hi)}, base x G over B {v.over_B:.4f}, over BE "
             f"{f4(v.over_BE, v.over_BE_lo, v.over_BE_hi)}, over S x G {f4(v.over_SxG, v.over_SxG_lo, v.over_SxG_hi)}")
a = lambda ref, D=RA: pick(D, "v4", ref)
L.append(f"- Report-only alternative (not adopted): the same pipeline with G trained on M5.5+ targets: blend weights "
         f"({', '.join(f'{x:.4f}' for x in BLa['weights'])}), check 2017-2019 {f4(BLa['check'], *BLa['check_ci'])}; v4-alt over BE "
         f"{f4(a('BE').gain, a('BE').lo, a('BE').hi)}, over the ETAS ensemble {f4(a('ETAS-ensemble').gain, a('ETAS-ensemble').lo, a('ETAS-ensemble').hi)}, "
         f"over S x G {f4(a('SxG').gain, a('SxG').lo, a('SxG').hi)}; without Tohoku over BE {f4(pick(NTA,'v4','BE').gain, pick(NTA,'v4','BE').lo, pick(NTA,'v4','BE').hi)}, "
         f"over the ensemble {f4(pick(NTA,'v4','ETAS-ensemble').gain, pick(NTA,'v4','ETAS-ensemble').lo, pick(NTA,'v4','ETAS-ensemble').hi)} "
         "(dev_h2h_v4_alt_mt55_*.csv). Chosen after looking at 2010-2019, so its development numbers carry selection bias.")
L.append("- Stacking (challengers' ln rate ratios to B as G features): challenger rates computed at the BE rows (dev_be_train_lr.pkl, dev_be_eval_lr.pkl); "
         "stopped before any fit once step 4 turned out not to be needed.\n")
L.append("## Caveats\n")
L.append(f"- The margin over the equal-weight ETAS ensemble is the thinnest (lower bound {SUM.loc['ETAS-ensemble','raw6_lo']:.3f}); without the Tohoku zone it is "
         f"{f4(pick(NT,'v4','ETAS-ensemble').gain, pick(NT,'v4','ETAS-ensemble').lo, pick(NT,'v4','ETAS-ensemble').hi)}. M7+ intervals against BE, the ensemble, S, RECAST and S x G include 1.")
L.append("- G's own gain over BE is concentrated in the Tohoku zone (without it BE x G over BE "
         f"{f4(pick(NT,'BExG','BE').gain, pick(NT,'BExG','BE').lo, pick(NT,'BExG','BE').hi)}); the blend supplies the rest.")
L.append("- Development BE and Nandan-style over B differ from forecast_v4/be's reported 1.194 and 1.170 by under 0.002 (same fits, harness targets from zone_m40).")
open(f"{OUT}/v4_frozen_settings.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))

# %% [339] 2026-12-11 17:43 UTC | Import the edited v4_final module and build the 1-hour object (no period, no scoring)
import os
os.environ["OMP_NUM_THREADS"] = "1"
import sys
sys.path.insert(0, "forecast_v4/v4")
import v4_final as vf
V4 = vf.build(1 / 24)
print(type(V4).__name__, V4.name, [p.name for p in V4.parts], list(V4.w.round(4)), vf.frozen()["base"], vf.frozen()["G"]["mt_train"])

# %% [340] 2026-12-11 17:46 UTC | Smoke-test the final FERN+ model on a non-test window
import os, sys, time, json
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.append("forecast_v4/ml/fern")
import numpy as np
import fern_core as fc
import fern_h2h as fh
T1, T2 = fc.td("2019-07-01"), fc.td("2020-01-01")
t0 = time.time()
path = fh.build_period_inputs("final", (T1, T2), 1 / 24, out_path=f"{fc.CACHE}/inputs/final_fern_plus_smoketest_2019H2_1h.pkl")
inp = fh.h2h.load_inputs(path)
m = inp.models["FERN+"]
print(f"final FERN+ smoke test (not scored): {len(inp.targets)} targets, ln rates {np.round(np.percentile(m['logr'], [5, 50, 95]), 2)}, "
      f"E(M>=mc) {m['E'].sum():.1f} (MC sd {np.sqrt(m['V'].sum()):.1f}), observed M>=mc {sum(int(((c.t >= T1) & (c.t < T2) & (c.magnitude >= fh.json.load(open(f'{fc.PREP}/zones_meta.json'))['ZMC'][z] - 0.05)).sum()) for z, c in fh.zone_catalogs()[0].items())}, {time.time() - t0:.0f} s")
print(json.load(open(f"{fh.RUNS}/final_choice.json"))["variant"], os.listdir(f"{fh.RUNS}/final_fern_plus"))

# %% [341] 2026-12-11 17:49 UTC | Adopt the M5.5+ correction for v4 (better on development) and retrain the final correction for all four delays on 2000-2019
import os
os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, shutil, time
from threadpoolctl import threadpool_limits
W = os.environ["QUAKE_WORKDIR"]; V4 = f"{W}/.cache/forecast_v4/v4"; FIN = f"{V4}/final"
for p in ["forecast_v4/v4", "forecast_v4/corr", "forecast_v4/h2h", "forecast_v4/be",
          "forecast_v3", "forecast_v2", "etasfast"]:
    if p not in sys.path: sys.path.append(p)
bak = f"{V4}/final_mt50"
if not os.path.exists(bak):
    shutil.copytree(FIN, bak)
F = json.load(open(f"{bak}/v4_frozen.json"))
alt = json.load(open(f"{V4}/dev_blend_alt_mt55.json"))
F["G"]["mt_train"] = 5.5
F["G"]["targets"] = "zone_m40 quakes at or above completeness; G fitted on M5.5+ targets (controls weighted for M5.5+)"
F["blend"].update(weights=alt["weights"], fit_2010_2016=alt["fit"], check_2017_2019=alt["check"], check_ci=alt["check_ci"], keep=alt["keep"])
F["revision"] = ("2026-12-11, before any test-period score: G switched from M5+ to M5.5+ training targets because the M5.5+ version scored "
                 "higher on development against every challenger (v4 over BE 1.105 vs 1.092; paired BE x G(M5.5+) over BE x G(M5+) 1.029, "
                 "1.014 to 1.044, and 1.032, 1.016 to 1.046 on a second control-seed set); blend weights refitted on 2010-2016 for it "
                 "and checked on 2017-2019 (1.030, 0.987 to 1.094). Previous frozen files kept in final_mt50/.")
json.dump(F, open(f"{FIN}/v4_frozen.json", "w"), indent=1)
import v4_final
t0 = time.time()
with threadpool_limits(1):
    for d in ["1h", "instant", "10min", "1d"]:
        G, info = v4_final.train_final(d, log=lambda s: print(s, flush=True))
print(f"done in {time.time()-t0:.0f} s")

# %% [342] 2026-12-11 17:50 UTC | Frozen RECAST: build its forecasts on the three test periods at the 1-hour delay (no scoring)
import os
os.environ["OMP_NUM_THREADS"] = "1"
import sys, time, pickle
import torch
torch.set_num_threads(1)
W = os.environ["QUAKE_WORKDIR"]; OUT = f"{W}/.cache/forecast_v4/final_test"; os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, "forecast_v4/ml/recast")
import recast_final as rf
t0 = time.time()
for per in ["test_1983_1991", "test_1992_1999", "test_2020_2026"]:
    path = f"{OUT}/inputs_recast_{per}_1h.pkl"
    if not os.path.exists(path):
        rf.save_period_inputs(per, 1 / 24, path, allow_test=True)
    print(per, "saved", f"{time.time()-t0:.0f} s", flush=True)

# %% [343] 2026-12-11 17:59 UTC | Frozen FERN+: build its forecasts on the three test periods at the 1-hour delay (no scoring)
import os
os.environ["OMP_NUM_THREADS"] = "1"
import sys, time, shutil
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(1); tf.config.threading.set_inter_op_parallelism_threads(1)
W = os.environ["QUAKE_WORKDIR"]; OUT = f"{W}/.cache/forecast_v4/final_test"; os.makedirs(OUT, exist_ok=True)
sys.path.append("forecast_v4/ml/fern")
import fern_h2h as fh
t0 = time.time()
for per in ["test_1983_1991", "test_1992_1999", "test_2020_2026"]:
    dst = f"{OUT}/inputs_fern_{per}_1h.pkl"
    if not os.path.exists(dst):
        p = fh.build_period_inputs("final", per, 1 / 24, allow_test=True, out_path=dst)
        print(per, "saved to", p, flush=True)
    print(per, f"{time.time()-t0:.0f} s", flush=True)

# %% [344] 2026-12-11 17:59 UTC | Final test inputs, primary: frozen v3, ETAS challengers, ETAS ensemble and v4 forecasts on 1983-1991 at the 1-hour delay (no scoring yet)
PHASE, PERIOD, DELAY = "inputs", "test_1983_1991", 1 / 24
exec(open("forecast_v4/final_test.py").read())

# %% [345] 2026-12-11 18:04 UTC | Final test inputs for the remaining periods and delays (frozen models; no scoring yet)
import os
jobs = [(p, d) for p in ["test_1983_1991", "test_1992_1999", "test_2020_2026"] for d in [1 / 24, 0.0, 10 / 1440, 1.0]
        if not (p == "test_1983_1991" and d == 1 / 24)]
for PERIOD, DELAY in jobs:
    PHASE = "inputs"
    exec(open("forecast_v4/final_test.py").read())

# %% [346] 2026-12-11 18:11 UTC | Score the primary test once: every model pair on 1983-1991 at the 1-hour delay
PHASE, PERIOD, DELAY = "score", "test_1983_1991", 1 / 24
exec(open("forecast_v4/final_test.py").read())
import pandas as pd
R = pd.read_csv(f"{OUT}/h2h_{PERIOD}_{dname}.csv")
pd.set_option("display.width", 250)
for Mt in (6.0, 7.0):
    t = R[(R.model == "v4") & (R.Mt == Mt)].pivot_table(index="ref", columns="score", values=["gain", "lo", "hi"], aggfunc="first")
    t["won"] = R[(R.model == "v4") & (R.Mt == Mt) & (R.score == "raw")].set_index("ref").apply(lambda r: f"{int(r.zones_won)}/{int(r.zones_with_targets)}", axis=1)
    print(f"--- v4 over each model, M{Mt:g}+, n = {int(R[(R.model=='v4')&(R.Mt==Mt)].n_targets.iloc[0])} ---")
    print(t.round(3).to_string())

# %% [347] 2026-12-11 18:25 UTC | Score the 1983-1991 secondary delays and all 1992-1999 runs once; summarize v4 and v3 against every challenger
import os, glob
import pandas as pd
OUTD = os.environ["QUAKE_WORKDIR"] + "/.cache/forecast_v4/final_test"
for PERIOD in ["test_1983_1991", "test_1992_1999"]:
    for DELAY in [1 / 24, 0.0, 10 / 1440, 1.0]:
        PHASE = "score"
        dn = {1/24: "1h", 0.0: "instant", 10/1440: "10min", 1.0: "1d"}[DELAY]
        if os.path.exists(f"{OUTD}/h2h_{PERIOD}_{dn}.csv"):
            continue
        exec(open("forecast_v4/final_test.py").read())
rows = []
for f in sorted(glob.glob(f"{OUTD}/h2h_test_*.csv")):
    R = pd.read_csv(f); per, dn = os.path.basename(f)[4:-4].rsplit("_", 1)
    for who in ("v4", "final"):
        r = R[(R.model == who) & (R.score == "raw")]
        for _, x in r.iterrows():
            rows.append(dict(period=per, delay=dn, Mt=x.Mt, model=who, ref=x.ref, n=int(x.n_targets), gain=x.gain, lo=x.lo, hi=x.hi,
                             won=f"{int(x.zones_won)}/{int(x.zones_with_targets)}"))
S = pd.DataFrame(rows); S.to_csv(f"{OUTD}/summary_v4_v3.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
for per in ["test_1983_1991", "test_1992_1999"]:
    t = S[(S.period == per) & (S.delay == "1h") & (S.Mt == 6.0)]
    print(f"=== {per} 1h M6+ ===")
    print(t.pivot_table(index="ref", columns="model", values=["gain", "lo", "hi"], aggfunc="first").round(3).to_string())
    t2 = S[(S.period == per) & (S.Mt == 6.0) & (S.model == "v4") & (S.ref.isin(["BE", "final", "ETAS-ensemble", "B"]))]
    print(t2.pivot_table(index="ref", columns="delay", values="gain", aggfunc="first").round(3).to_string())

# %% [348] 2026-12-11 18:36 UTC | Score 2020-2026 once, then build the full summary: v4 and v3 against every model, without Tohoku, Monte Carlo errors and target counts
import os, sys, glob
import pandas as pd
OUTD = os.environ["QUAKE_WORKDIR"] + "/.cache/forecast_v4/final_test"
for DELAY in [1 / 24, 0.0, 10 / 1440, 1.0]:
    PHASE, PERIOD = "score", "test_2020_2026"
    dn = {1/24: "1h", 0.0: "instant", 10/1440: "10min", 1.0: "1d"}[DELAY]
    if not os.path.exists(f"{OUTD}/h2h_{PERIOD}_{dn}.csv"):
        exec(open("forecast_v4/final_test.py").read())
rows = []
for f in sorted(glob.glob(f"{OUTD}/h2h_test_*.csv")):
    R = pd.read_csv(f); per, dn = os.path.basename(f)[4:-4].rsplit("_", 1)
    for who in ("v4", "final"):
        for _, x in R[R.model == who].iterrows():
            rows.append(dict(period=per, delay=dn, Mt=x.Mt, score=x.score, model=who, ref=x.ref, n=int(x.n_targets), gain=x.gain,
                             lo=x.lo, hi=x.hi, won=int(x.zones_won), zones=int(x.zones_with_targets), mc_se=x.mc_se_nats_per_quake))
S = pd.DataFrame(rows); S.to_csv(f"{OUTD}/summary_v4_v3.csv", index=False)
import v4lib as v4, h2h
nt = []
for per in ["test_1983_1991", "test_1992_1999", "test_2020_2026"]:
    inp = h2h.merge_inputs([f"{OUTD}/inputs_all_{per}_1h.pkl"])
    r = h2h.score_h2h(v4.subset_inputs(inp, drop_zones=["PA\\OK#0"]), mts=(6.0,))
    r = r[(r.score == "raw") & (r.model.isin(["v4", "final"]))]
    for _, x in r.iterrows():
        nt.append(dict(period=per, model=x.model, ref=x.ref, n=int(x.n_targets), gain=x.gain, lo=x.lo, hi=x.hi))
NT = pd.DataFrame(nt); NT.to_csv(f"{OUTD}/summary_no_tohoku_1h.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
t = S[(S.period == "test_2020_2026") & (S.delay == "1h") & (S.Mt == 6.0) & (S.score == "raw")]
print("=== 2020-2026 1h M6+ ===")
print(t.pivot_table(index="ref", columns="model", values=["gain", "lo", "hi"], aggfunc="first").round(3).to_string())
print("=== without Tohoku zone, 1h M6+ (v4 and v3 over each) ===")
print(NT.pivot_table(index="ref", columns=["period", "model"], values="gain", aggfunc="first").round(3).to_string())
print("min lower bound, v4 over external challengers, 1983-1991 1h no-Tohoku:",
      NT[(NT.period == "test_1983_1991") & (NT.model == "v4") & (~NT.ref.isin(["final", "SxG"]))].lo.min().round(3))
print("targets:", S.groupby("period").n.max().to_dict(), "| max Monte Carlo SE (nats/quake):", S.mc_se.max())
print("=== level-matched, 1983-1991 1h M6+ ===")
lv = S[(S.period == "test_1983_1991") & (S.delay == "1h") & (S.Mt == 6.0) & (S.score == "level")]
print(lv.pivot_table(index="ref", columns="model", values=["gain", "lo"], aggfunc="first").round(3).to_string())

# %% [349] 2026-12-11 18:37 UTC | Print the head-to-head summary tables from the saved results
import os
import pandas as pd
OUTD = os.environ["QUAKE_WORKDIR"] + "/.cache/forecast_v4/final_test"
S = pd.read_csv(f"{OUTD}/summary_v4_v3.csv"); NT = pd.read_csv(f"{OUTD}/summary_no_tohoku_1h.csv")
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
t = S[(S.period == "test_2020_2026") & (S.delay == "1h") & (S.Mt == 6.0) & (S.score == "raw")]
print("=== 2020-2026 1h M6+ ===")
print(t.pivot_table(index="ref", columns="model", values=["gain", "lo", "hi"], aggfunc="first").round(3).to_string())
print("=== without Tohoku zone, 1h M6+: gain (lower bound) ===")
NT["g"] = NT.gain.round(3).astype(str) + " (" + NT.lo.round(3).astype(str) + ")"
print(NT.pivot_table(index="ref", columns=["period", "model"], values="g", aggfunc="first").to_string())
print("targets:", S.groupby("period").n.max().to_dict(), "| max Monte Carlo SE (nats/quake):", round(S.mc_se.max(), 4))
lv = S[(S.period == "test_1983_1991") & (S.delay == "1h") & (S.Mt == 6.0) & (S.score == "level")]
print("=== level-matched, 1983-1991 1h M6+ ===")
print(lv.pivot_table(index="ref", columns="model", values=["gain", "lo"], aggfunc="first").round(3).to_string())
w = S[(S.Mt == 6.0) & (S.score == "raw") & (S.model == "final") & (S.ref == "v4")][["period", "delay", "gain", "lo", "hi"]]
print("=== v3 over v4, every period and delay ===\n", w.round(3).to_string(index=False))

# %% [350] 2026-12-11 18:38 UTC | Draw the head-to-head figure (our two models against every challenger on 1983-1991; v4 against v3 by period and delay) and check its layout
# (helper-library setup for figure styling and paper lookups omitted)
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
from PIL import Image
OUTD = os.environ["QUAKE_WORKDIR"] + "/.cache/forecast_v4/final_test"
S = pd.read_csv(f"{OUTD}/summary_v4_v3.csv")
apply_figure_style(sizes=(9, 8, 7))
CV4, CV3 = "#1f5fa8", "#d07a12"
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.55))
refs = [("FERN+", "FERN+ (official code)"), ("RECAST", "RECAST (official code)"), ("ETAS-ensemble", "ETAS ensemble"), ("BE", "Best ETAS (BE)"),
        ("Nandan", "Nandan-style global ETAS"), ("ETAS-STAI", "ETAS with missed small quakes"), ("S", "ETAS + small triggers (S)"), ("B", "Strong ETAS (B)")]
t = S[(S.period == "test_1983_1991") & (S.delay == "1h") & (S.Mt == 6.0) & (S.score == "raw")]
y = np.arange(len(refs))
for who, col, dy, lab in (("v4", CV4, 0.17, "v4 (pre-registered contender)"), ("final", CV3, -0.17, "v3 (frozen earlier)")):
    r = t[t.model == who].set_index("ref").loc[[k for k, _ in refs]]
    ax1.errorbar(r.gain, y + dy, xerr=[r.gain - r.lo, r.hi - r.gain], fmt="o", color=col, ms=4.5, lw=1.2, capsize=0, label=lab, zorder=3)
ax1.axvline(1.0, color="#9a9a9a", lw=0.9, zorder=1)
ax1.set_yticks(y); ax1.set_yticklabels([l for _, l in refs])
ax1.set_xscale("log"); ax1.set_xlim(0.93, 1.65)
ax1.xaxis.set_major_locator(FixedLocator([1.0, 1.2, 1.4, 1.6])); ax1.xaxis.set_minor_locator(NullLocator())
ax1.xaxis.set_major_formatter(FixedFormatter(["1x", "1.2x", "1.4x", "1.6x"]))
ax1.set_xlabel("Our gain per M6+ quake over the challenger")
ax1.set_title("Both our models beat every challenger\non untouched 1983-1991 (1-hour delay)", loc="left")
ax1.legend(loc="lower right", handletextpad=0.3, borderaxespad=0.2)
ax1.set_ylim(-0.6, len(refs) - 0.4)
per = [("test_1983_1991", "1983-1991\n(primary)"), ("test_1992_1999", "1992-1999"), ("test_2020_2026", "2020-2026\n(seen)")]
dl = [("instant", "instant"), ("10min", "10 min"), ("1h", "1 hour"), ("1d", "1 day")]
off = np.linspace(-0.24, 0.24, 4)
shades = ["#a9c4e6", "#6f9fd8", CV4, "#123a6b"]
w = S[(S.Mt == 6.0) & (S.score == "raw") & (S.model == "v4") & (S.ref == "final")]
for j, (dk, dlab) in enumerate(dl):
    for i, (pk, _) in enumerate(per):
        r = w[(w.period == pk) & (w.delay == dk)].iloc[0]
        ax2.errorbar(i + off[j], r.gain, yerr=[[r.gain - r.lo], [r.hi - r.gain]], fmt="o", color=shades[j], ms=4, lw=1.1, capsize=0,
                     label=dlab if i == 0 else None, zorder=3)
ax2.axhline(1.0, color="#9a9a9a", lw=0.9, zorder=1)
ax2.set_xticks(range(3)); ax2.set_xticklabels([l for _, l in per]); ax2.set_xlim(-0.5, 2.5)
ax2.set_yscale("log"); ax2.set_ylim(0.84, 1.13)
ax2.yaxis.set_major_locator(FixedLocator([0.9, 1.0, 1.1])); ax2.yaxis.set_minor_locator(NullLocator())
ax2.yaxis.set_major_formatter(FixedFormatter(["0.9x", "1x", "1.1x"]))
ax2.set_ylabel("v4's gain per M6+ quake over v3")
ax2.set_title("v3 wins the 1980s,\nv4 the 1990s", loc="left")
ax2.legend(loc="upper right", ncol=2, handletextpad=0.2, columnspacing=0.6, borderaxespad=0.2, title="reporting delay", title_fontsize=7)
panel_letter(ax1, "a", dx=-0.62); panel_letter(ax2, "b", dx=-0.3)
# Methods:
# 1. All models were fitted or trained on 2000-2019 only and frozen before any test score (pre-registration and file checksums in results).
# 2. Gain per M6+ quake = exp(mean exact point-process log-likelihood difference) between two models given the same quakes and reporting delay.
# 3. Error bars are 95% intervals from 2,000 bootstrap resamples of 13-week blocks, including Monte Carlo variance of expected counts.
# 4. Panel a: 1983-1991 (669 M6+ quakes, 51 zones), 1-hour delay; challengers are our implementations of published ETAS variants and the official RECAST and FERN code adapted to these zones.
# 5. Panel b: v4 against v3 on each test period (669, 703 and 511 M6+ quakes) and reporting delay.
fig.savefig("forecast_v4_test.png")
plt.close(fig)
scratch = pathlib.Path(os.environ.get("QUAKE_WORKDIR", ".")).absolute() / ".cache"
scratch.mkdir(parents=True, exist_ok=True)
final_w, min_pt = 7.2, 7
found = render_check(fig, final_width_in=final_w, min_pt=min_pt)
findings = {k: v for k, v in found.items() if v}
saved_dpi = round(Image.open("forecast_v4_test.png").info.get("dpi", (0,))[0], 1) or 400
saved_w = round(Image.open("forecast_v4_test.png").size[0] / saved_dpi, 2)
print(f"layout check: {saved_w} in wide (target {final_w} in);", f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")):
    stale.unlink(missing_ok=True)
im = Image.open("forecast_v4_test.png"); w_ = round(final_w * 100)
im.resize((w_, round(im.height * w_ / im.width))).save(scratch / "whole.png")
for letter, box in panel_crops(fig, dpi=saved_dpi).items():
    Image.open("forecast_v4_test.png").crop(box).save(scratch / f"crop_{letter}.png")
print(f"saved in {scratch}: whole.png", *sorted(p.name for p in scratch.glob("crop_*.png")))

# %% [351] 2026-12-11 18:39 UTC | Redraw the head-to-head figure with legends off the data and full intervals, then check its layout
# (helper-library setup for figure styling and paper lookups omitted)
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
from PIL import Image
OUTD = os.environ["QUAKE_WORKDIR"] + "/.cache/forecast_v4/final_test"
S = pd.read_csv(f"{OUTD}/summary_v4_v3.csv")
apply_figure_style(sizes=(9, 8, 7))
CV4, CV3 = "#1f5fa8", "#d07a12"
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.6), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.5))
refs = [("FERN+", "FERN+ (official code)"), ("RECAST", "RECAST (official code)"), ("ETAS-ensemble", "ETAS ensemble"), ("BE", "Best ETAS (BE)"),
        ("Nandan", "Nandan-style global ETAS"), ("ETAS-STAI", "ETAS with missed small quakes"), ("S", "ETAS + small triggers (S)"), ("B", "Strong ETAS (B)")]
t = S[(S.period == "test_1983_1991") & (S.delay == "1h") & (S.Mt == 6.0) & (S.score == "raw")]
y = np.arange(len(refs))
for who, col, dy, lab in (("v4", CV4, 0.17, "v4 (pre-registered contender)"), ("final", CV3, -0.17, "v3 (frozen earlier)")):
    r = t[t.model == who].set_index("ref").loc[[k for k, _ in refs]]
    ax1.errorbar(r.gain, y + dy, xerr=[r.gain - r.lo, r.hi - r.gain], fmt="o", color=col, ms=4.5, lw=1.2, capsize=0, label=lab, zorder=3)
ax1.axvline(1.0, color="#9a9a9a", lw=0.9, zorder=1)
ax1.set_yticks(y); ax1.set_yticklabels([l for _, l in refs])
ax1.set_xscale("log"); ax1.set_xlim(0.93, 1.65)
ax1.xaxis.set_major_locator(FixedLocator([1.0, 1.2, 1.4, 1.6])); ax1.xaxis.set_minor_locator(NullLocator())
ax1.xaxis.set_major_formatter(FixedFormatter(["1x", "1.2x", "1.4x", "1.6x"]))
ax1.set_xlabel("Our gain per M6+ quake over the challenger")
ax1.set_title("Both our models beat every challenger\non untouched 1983-1991 (1-hour delay)", loc="left")
ax1.legend(loc="upper right", handletextpad=0.3, borderaxespad=0.2)
ax1.set_ylim(-0.6, len(refs) + 0.4)
per = [("test_1983_1991", "1983-1991\n(primary)"), ("test_1992_1999", "1992-1999"), ("test_2020_2026", "2020-2026\n(seen)")]
dl = [("instant", "instant"), ("10min", "10 min"), ("1h", "1 hour"), ("1d", "1 day")]
off = np.linspace(-0.24, 0.24, 4)
shades = ["#a9c4e6", "#6f9fd8", CV4, "#123a6b"]
w = S[(S.Mt == 6.0) & (S.score == "raw") & (S.model == "v4") & (S.ref == "final")]
for j, (dk, dlab) in enumerate(dl):
    for i, (pk, _) in enumerate(per):
        r = w[(w.period == pk) & (w.delay == dk)].iloc[0]
        ax2.errorbar(i + off[j], r.gain, yerr=[[r.gain - r.lo], [r.hi - r.gain]], fmt="o", color=shades[j], ms=4, lw=1.1, capsize=0,
                     label=dlab if i == 0 else None, zorder=3)
ax2.axhline(1.0, color="#9a9a9a", lw=0.9, zorder=1)
ax2.set_xticks(range(3)); ax2.set_xticklabels([l for _, l in per]); ax2.set_xlim(-0.5, 2.5)
ax2.set_yscale("log"); ax2.set_ylim(0.80, 1.20)
ax2.yaxis.set_major_locator(FixedLocator([0.9, 1.0, 1.1])); ax2.yaxis.set_minor_locator(NullLocator())
ax2.yaxis.set_major_formatter(FixedFormatter(["0.9x", "1x", "1.1x"]))
ax2.set_ylabel("v4's gain per M6+ quake over v3")
ax2.set_title("v3 wins the 1980s,\nv4 the 1990s", loc="left")
ax2.legend(loc="lower right", ncol=2, handletextpad=0.2, columnspacing=0.6, borderaxespad=0.2, title="reporting delay", title_fontsize=7)
panel_letter(ax1, "a", dx=-0.62); panel_letter(ax2, "b", dx=-0.3)
# Methods:
# 1. All models were fitted or trained on 2000-2019 only and frozen before any test score (pre-registration and file checksums in results).
# 2. Gain per M6+ quake = exp(mean exact point-process log-likelihood difference) between two models given the same quakes and reporting delay.
# 3. Error bars are 95% intervals from 2,000 bootstrap resamples of 13-week blocks, including Monte Carlo variance of expected counts.
# 4. Panel a: 1983-1991 (669 M6+ quakes, 51 zones), 1-hour delay; challengers are our implementations of published ETAS variants and the official RECAST and FERN code adapted to these zones.
# 5. Panel b: v4 against v3 on each test period (669, 703 and 511 M6+ quakes) and reporting delay.
fig.savefig("forecast_v4_test.png")
plt.close(fig)
scratch = pathlib.Path(os.environ.get("QUAKE_WORKDIR", ".")).absolute() / ".cache"
scratch.mkdir(parents=True, exist_ok=True)
final_w, min_pt = 7.2, 7
found = render_check(fig, final_width_in=final_w, min_pt=min_pt)
findings = {k: v for k, v in found.items() if v}
saved_dpi = round(Image.open("forecast_v4_test.png").info.get("dpi", (0,))[0], 1) or 400
saved_w = round(Image.open("forecast_v4_test.png").size[0] / saved_dpi, 2)
print(f"layout check: {saved_w} in wide (target {final_w} in);", f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")):
    stale.unlink(missing_ok=True)
im = Image.open("forecast_v4_test.png"); w_ = round(final_w * 100)
im.resize((w_, round(im.height * w_ / im.width))).save(scratch / "whole.png")
for letter, box in panel_crops(fig, dpi=saved_dpi).items():
    Image.open("forecast_v4_test.png").crop(box).save(scratch / f"crop_{letter}.png")
print(f"saved in {scratch}: whole.png", *sorted(p.name for p in scratch.glob("crop_*.png")))

# %% [352] 2026-12-11 18:39 UTC | Final touch on the head-to-head figure: more room above the legend, page width; recheck layout
# (helper-library setup for figure styling and paper lookups omitted)
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
from PIL import Image
OUTD = os.environ["QUAKE_WORKDIR"] + "/.cache/forecast_v4/final_test"
S = pd.read_csv(f"{OUTD}/summary_v4_v3.csv")
apply_figure_style(sizes=(9, 8, 7))
CV4, CV3 = "#1f5fa8", "#d07a12"
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 3.7), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.5))
refs = [("FERN+", "FERN+ (official code)"), ("RECAST", "RECAST (official code)"), ("ETAS-ensemble", "ETAS ensemble"), ("BE", "Best ETAS (BE)"),
        ("Nandan", "Nandan-style global ETAS"), ("ETAS-STAI", "ETAS with missed small quakes"), ("S", "ETAS + small triggers (S)"), ("B", "Strong ETAS (B)")]
t = S[(S.period == "test_1983_1991") & (S.delay == "1h") & (S.Mt == 6.0) & (S.score == "raw")]
y = np.arange(len(refs))
for who, col, dy, lab in (("v4", CV4, 0.17, "v4 (pre-registered contender)"), ("final", CV3, -0.17, "v3 (frozen earlier)")):
    r = t[t.model == who].set_index("ref").loc[[k for k, _ in refs]]
    ax1.errorbar(r.gain, y + dy, xerr=[r.gain - r.lo, r.hi - r.gain], fmt="o", color=col, ms=4.5, lw=1.2, capsize=0, label=lab, zorder=3)
ax1.axvline(1.0, color="#9a9a9a", lw=0.9, zorder=1)
ax1.set_yticks(y); ax1.set_yticklabels([l for _, l in refs])
ax1.set_xscale("log"); ax1.set_xlim(0.93, 1.65)
ax1.xaxis.set_major_locator(FixedLocator([1.0, 1.2, 1.4, 1.6])); ax1.xaxis.set_minor_locator(NullLocator())
ax1.xaxis.set_major_formatter(FixedFormatter(["1x", "1.2x", "1.4x", "1.6x"]))
ax1.set_xlabel("Our gain per M6+ quake over the challenger")
ax1.set_title("Both our models beat every challenger\non untouched 1983-1991 (1-hour delay)", loc="left")
ax1.legend(loc="upper right", handletextpad=0.3, borderaxespad=0.2)
ax1.set_ylim(-0.6, len(refs) + 1.0)
per = [("test_1983_1991", "1983-1991\n(primary)"), ("test_1992_1999", "1992-1999"), ("test_2020_2026", "2020-2026\n(seen)")]
dl = [("instant", "instant"), ("10min", "10 min"), ("1h", "1 hour"), ("1d", "1 day")]
off = np.linspace(-0.24, 0.24, 4)
shades = ["#a9c4e6", "#6f9fd8", CV4, "#123a6b"]
w = S[(S.Mt == 6.0) & (S.score == "raw") & (S.model == "v4") & (S.ref == "final")]
for j, (dk, dlab) in enumerate(dl):
    for i, (pk, _) in enumerate(per):
        r = w[(w.period == pk) & (w.delay == dk)].iloc[0]
        ax2.errorbar(i + off[j], r.gain, yerr=[[r.gain - r.lo], [r.hi - r.gain]], fmt="o", color=shades[j], ms=4, lw=1.1, capsize=0,
                     label=dlab if i == 0 else None, zorder=3)
ax2.axhline(1.0, color="#9a9a9a", lw=0.9, zorder=1)
ax2.set_xticks(range(3)); ax2.set_xticklabels([l for _, l in per]); ax2.set_xlim(-0.5, 2.5)
ax2.set_yscale("log"); ax2.set_ylim(0.80, 1.20)
ax2.yaxis.set_major_locator(FixedLocator([0.9, 1.0, 1.1])); ax2.yaxis.set_minor_locator(NullLocator())
ax2.yaxis.set_major_formatter(FixedFormatter(["0.9x", "1x", "1.1x"]))
ax2.set_ylabel("v4's gain per M6+ quake over v3")
ax2.set_title("v3 wins the 1980s,\nv4 the 1990s", loc="left")
ax2.legend(loc="lower right", ncol=2, handletextpad=0.2, columnspacing=0.6, borderaxespad=0.2, title="reporting delay", title_fontsize=7)
panel_letter(ax1, "a", dx=-0.62); panel_letter(ax2, "b", dx=-0.3)
# Methods:
# 1. All models were fitted or trained on 2000-2019 only and frozen before any test score (pre-registration and file checksums in results).
# 2. Gain per M6+ quake = exp(mean exact point-process log-likelihood difference) between two models given the same quakes and reporting delay.
# 3. Error bars are 95% intervals from 2,000 bootstrap resamples of 13-week blocks, including Monte Carlo variance of expected counts.
# 4. Panel a: 1983-1991 (669 M6+ quakes, 51 zones), 1-hour delay; challengers are our implementations of published ETAS variants and the official RECAST and FERN code adapted to these zones.
# 5. Panel b: v4 against v3 on each test period (669, 703 and 511 M6+ quakes) and reporting delay.
fig.savefig("forecast_v4_test.png")
plt.close(fig)
scratch = pathlib.Path(os.environ.get("QUAKE_WORKDIR", ".")).absolute() / ".cache"
scratch.mkdir(parents=True, exist_ok=True)
final_w, min_pt = 7.2, 7
found = render_check(fig, final_width_in=final_w, min_pt=min_pt)
findings = {k: v for k, v in found.items() if v}
saved_dpi = round(Image.open("forecast_v4_test.png").info.get("dpi", (0,))[0], 1) or 400
saved_w = round(Image.open("forecast_v4_test.png").size[0] / saved_dpi, 2)
print(f"layout check: {saved_w} in wide (target {final_w} in);", f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")):
    stale.unlink(missing_ok=True)
im = Image.open("forecast_v4_test.png"); w_ = round(final_w * 100)
im.resize((w_, round(im.height * w_ / im.width))).save(scratch / "whole.png")
for letter, box in panel_crops(fig, dpi=saved_dpi).items():
    Image.open("forecast_v4_test.png").crop(box).save(scratch / f"crop_{letter}.png")
print(f"saved in {scratch}: whole.png", *sorted(p.name for p in scratch.glob("crop_*.png")))

# %% [353] 2026-12-11 18:40 UTC | Check the claim that both models beat every outside challenger at every delay on 1983-1991
import os
import pandas as pd
S = pd.read_csv(os.environ["QUAKE_WORKDIR"] + "/.cache/forecast_v4/final_test/summary_v4_v3.csv")
ext = ["B", "S", "ETAS-STAI", "Nandan", "BE", "ETAS-ensemble", "RECAST", "RECAST0", "FERN+"]
t = S[(S.period == "test_1983_1991") & (S.Mt == 6.0) & (S.score == "raw") & (S.ref.isin(ext))]
print(t.groupby(["delay", "model"]).apply(lambda d: f"min lower bound {d.lo.min():.3f} ({d.loc[d.lo.idxmin(), 'ref']}), refs {len(d)}").to_string())

# %% [354] 2026-12-11 19:36 UTC | Reproduce benchmark ETAS test scores for ComCat_25
import os, sys, time, json
import numpy as np, pandas as pd
os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, "forecast_v4/npp")
import npp
W = os.environ["QUAKE_WORKDIR"]
t0 = time.time()
dat = npp.load(W, "ComCat_25")
print("events", dat["t"].size, "test", dat["test_idx"].size, "first test idx", dat["test_idx"][0], "load s", round(time.time()-t0,1))
t0 = time.time()
B = npp.Base(dat)
print("base built s", round(time.time()-t0,1), "fin mean", B.fin.mean().round(4), "fin min", B.fin.min().round(4))
i1 = dat["test_idx"][0]
t0 = time.time()
ev = B.event_terms(i1 - 1, dat["t"].size)
print("event terms s", round(time.time()-t0,1))
sc = npp.etas_scores(B, ev, i1)
mine = dict(nll=-sc["LL"].mean(), tll=sc["TLL"].mean(), sll=sc["SLL"].mean())
print("mine  ", {k: round(v, 5) for k, v in mine.items()})
print("theirs", {k: round(v, 5) for k, v in dat["scores"]["ETAS"].items()})
# per-event comparison with their augmented catalog
aug = pd.read_csv(f"{W}/{npp.REPO_REL}/Experiments/ETAS/output_data_ComCat_25/augmented_catalog.csv")
aug = aug[aug.int_lambd != 0].reset_index(drop=True)
print("aug test rows", len(aug))
for col, v in (("lambd", sc["lam"]), ("lambd_star", sc["gP"]), ("int_lambd", sc["intP"]), ("LL", sc["LL"]), ("TLL", sc["TLL"])):
    a = aug[col].to_numpy()
    if a.size == v.size:
        rel = (v - a) / np.maximum(np.abs(a), 1e-12)
        print(col, "mean diff", np.mean(v - a), "max abs rel", np.max(np.abs(rel)), "median abs rel", np.median(np.abs(rel)))
    else:
        print(col, "size mismatch", a.size, v.size)
np.savez(f"{W}/.cache/forecast_v4/npp_bench/etas_terms_ComCat_25.npz", **{k: v for k, v in sc.items()})

# %% [355] 2026-12-11 19:39 UTC | Re-validate scoring with faster C kernels
import os, sys, time, json
import numpy as np, pandas as pd
sys.path.insert(0, "forecast_v4/npp")
import npp
sys.path.insert(0, "etasfast")
from etasfast.core import time_integral
W = os.environ["QUAKE_WORKDIR"]
dat = npp.load(W, "ComCat_25")
t0 = time.time(); B = npp.Base(dat); print("base s", round(time.time()-t0, 1))
# table check
x = np.exp(np.random.default_rng(0).uniform(np.log(1e-6), np.log(2e4), 2000))
ex = time_integral(B.c, B.omega, B.tau, np.zeros(x.size), x)
print("I table max rel err", np.max(np.abs(B.I(x) / ex - 1)))
xi = B.I_inv(ex); print("I_inv max rel err", np.max(np.abs(xi / x - 1)))
i1 = dat["test_idx"][0]
t0 = time.time(); ev = B.event_terms(i1 - 1, dat["t"].size); print("event terms s", round(time.time()-t0, 1))
sc = npp.etas_scores(B, ev, i1)
print("mine  ", dict(nll=round(-sc["LL"].mean(), 5), tll=round(sc["TLL"].mean(), 5), sll=round(sc["SLL"].mean(), 5)))
print("theirs", {k: round(v, 5) for k, v in dat["scores"]["ETAS"].items()})
aug = pd.read_csv(f"{W}/{npp.REPO_REL}/Experiments/ETAS/output_data_ComCat_25/augmented_catalog.csv")
aug = aug[aug.int_lambd != 0].reset_index(drop=True)
for col, v in (("lambd", sc["lam"]), ("lambd_star", sc["gP"]), ("LL", sc["LL"])):
    a = aug[col].to_numpy(); print(col, "median abs rel", np.median(np.abs(v/a-1)), "max abs rel", np.max(np.abs(v/a-1)))
# rate_at at the test events (t_j < t_i) vs event terms
k = np.arange(i1, i1 + 3000)
t0 = time.time(); lam_q, g_q = B.rate(B.t[k], B.la[k], B.lo[k]); dt_ = time.time()-t0
print("rate_at 3000 pts s", round(dt_, 2), "max rel diff vs events", np.max(np.abs(lam_q / sc["lam"][:3000] - 1)), np.max(np.abs(g_q / sc["gR"][:3000] - 1)))
# cumulative compensator at event times vs event terms
cP, cR = B.cum(B.t[k][:200])
print("cum_at vs LP max rel", np.max(np.abs(cP / ev["LP"][1:201] - 1)), "LR", np.max(np.abs(cR / ev["LR"][1:201] - 1)))
print("region vs plane: mean ln gR - ln gP", np.mean(np.log(sc["gR"]) - np.log(sc["gP"])))

# %% [356] 2026-12-11 19:42 UTC | Smoke-test rows, fit, map and samplers
import os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, "forecast_v4/npp")
import npp
W = os.environ["QUAKE_WORKDIR"]
t0 = time.time()
dat = npp.load(W, "ComCat_25"); B = npp.Base(dat)
T1, T2 = dat["T_val"] - 365, dat["T_val"]
F, C = npp.rows(B, T1, T2, 3.0, 1, groups=("cat", "base", "loc"))
print("rows", F.shape, "targets", int(F.is_target.sum()), "controls", int((~F.is_target).sum()), "Lam", round(C["Lam"], 1), "L", round(C["L"], 4), "s", round(time.time()-t0, 1))
print("NaN share by col (top 5):", F.isna().mean().sort_values(ascending=False).head(5).round(3).to_dict())
# controls vs targets sanity: compare mean log base rate
tv = F.is_target.to_numpy()
print("mean log10 lam base: targets", F.log10_lam_base[tv].mean().round(3), "controls", F.log10_lam_base[~tv].mean().round(3))
# expected count check: controls' Lam vs exact region expectation
print("Lam (sampler) vs expected_region", C["Lam"], B.expected_region([T1, T2])[0])
Fv, Cv = npp.rows(B, T2, T2 + 365, 5.0, 2, groups=("cat", "base", "loc"))
cols = npp.feat_cols(F, ("cat", "base"))
t1 = time.time()
m = npp.fit(F, cols, dict(learning_rate=0.05, max_iter=150, max_leaf_nodes=7, min_samples_leaf=200, l2_regularization=1.0))
print("fit s", round(time.time()-t1, 1), "alpha", round(m.alpha_, 4), "n cols", len(cols))
f = npp.f_of(m, Fv) + m.alpha_
a, b = npp.gain_terms(Fv, f)
print("val gain per quake", (a.sum() - b.sum()) / a.size, "n", a.size)
mp = npp.Map(B, 0.0, T2, 5.0, 10.0)
tv2 = Fv.is_target.to_numpy()
print("map: min density at val targets", mp.density(Fv.la[tv2], Fv.lo[tv2]).min(), "mean log", np.mean(np.log(mp.density(Fv.la[tv2], Fv.lo[tv2]))))
# integral check of the map density over R by uniform points
rng = np.random.default_rng(3); ula, ulo = B.uniform_in_region(200000, rng)
print("map integral over R (MC)", B.area * mp.density(ula, ulo).mean())
la_, lo_ = B.space_points(int(np.searchsorted(B.t, T2)), 32, rng); print("space pts ok", la_.shape, np.isfinite(la_).all())
print("total s", round(time.time()-t0, 1))

# %% [357] 2026-12-11 19:42 UTC | Run v3 method on ComCat_25 (train, validate, refit, test)
import os, sys
sys.path.insert(0, "forecast_v4/npp")
import run_npp
R, info = run_npp.main(os.environ["QUAKE_WORKDIR"], "ComCat_25")
print(R.to_string())

# %% [358] 2026-12-11 19:49 UTC | Run frozen v3 recipe on the six remaining datasets
import os, sys, gc, traceback
sys.path.insert(0, "forecast_v4/npp")
import run_npp
W = os.environ["QUAKE_WORKDIR"]
for name in ["SCEDC_20", "SCEDC_25", "SCEDC_30", "WHITE_06", "SanJac_10", "SaltonSea_10"]:
    try:
        R, info = run_npp.main(W, name)
    except Exception:
        print(f"FAILED {name}")
        traceback.print_exc()
    gc.collect()
S = run_npp.write_summary(W)
print(S[["dataset", "n_test", "ETAS_theirs_total", "ETAS_region_total", "v3_total", "gain_vs_ETAS_region", "gain_lo", "gain_hi", "best_neural_model", "best_neural_total_mean"]].to_string())

# %% [359] 2026-12-11 20:13 UTC | ComCat coarse-scale validation diagnostic and final summary
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, "forecast_v4/npp")
import npp, run_npp
W = os.environ["QUAKE_WORKDIR"]
name = "ComCat_25"
dat = npp.load(W, name); B = npp.Base(dat)
Ftr, _ = npp.rows(B, dat["T_train"], dat["T_val"], run_npp.R_TRAIN, 101, groups=("cat", "base", "loc"))
Fva, _ = npp.rows(B, dat["T_val"], dat["T_test"], run_npp.R_EVAL, 102, groups=("cat", "base", "loc"))
nva = int(Fva.is_target.sum())
out = {}
for tag, cols in (("full", npp.feat_cols(Ftr, run_npp.GROUPS["cat+loc"])), ("coarse", run_npp.coarse_cols(npp.feat_cols(Ftr, run_npp.GROUPS["cat+loc"])))):
    m = npp.fit(Ftr, cols, run_npp.SIZES["L"])
    a, b = npp.gain_terms(Fva, npp.f_of(m, Fva) + m.alpha_)
    out[tag] = (a.sum() - b.sum()) / nva
    print(tag, len(cols), "val gain", round(out[tag], 4))
fi = f"{W}/.cache/forecast_v4/npp_bench/info_{name}.json"
info = json.load(open(fi))
info["coarse_scales_val_gain"] = float(out["coarse"])
info["full_scales_val_gain_recheck"] = float(out["full"])
json.dump(info, open(fi, "w"), indent=1, default=float)
S = run_npp.write_summary(W)
pd.set_option("display.width", 250)
print(S.T.to_string())
for n in npp.DATASETS:
    i = json.load(open(f"{W}/.cache/forecast_v4/npp_bench/info_{n}.json"))
    print(n, "chosen", i["chosen_G"], "tll_sub_se", round(i["tll_sub_se"], 4), "mc_se_G", round(i["mc_se_G"], 4), "region-plane", round(i["region_minus_plane_ETAS"], 4), "coarse", round(i.get("coarse_scales_val_gain", np.nan), 4), "val best", round(max(c["val_gain"] for c in i["val_candidates"]), 4), "gain vs published", [round(x, 4) for x in i["gain_v3_vs_ETASpublished"]])

# %% [360] 2026-12-11 20:32 UTC | Count ETH source-target pairs per catalog and window
import os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, "forecast_v4/npp"); sys.path.insert(0, "etasfast")
import npp
from etasfast.core import lib
import etas
print("etas package", getattr(etas, "__version__", "?"))
W = os.environ["QUAKE_WORKDIR"]
for name in npp.DATASETS:
    dat = npp.load(W, name)
    t = dat["t"]; m = dat["m"]
    for tag, tw1 in (("train", dat["T_val"]), ("trainval", dat["T_test"])):
        s = t < tw1
        tg = s & (t > dat["T_train"])
        ns, nt = int(s.sum()), int(tg.sum())
        ts = (t[s] * 86400e9).astype(np.int64); tt = (t[tg] * 86400e9).astype(np.int64)
        rng_sq = np.square(np.power(10, 0.59 * m[s] - 2.44) * 100)
        offs = np.zeros(ns + 1, np.int64)
        t0 = time.time()
        lib.ef_build_pairs(0, ns, np.ascontiguousarray(ts), np.radians(dat["la"][s]).copy(), np.radians(dat["lo"][s]).copy(), np.ascontiguousarray(rng_sq),
                           nt, np.ascontiguousarray(tt), np.radians(dat["la"][tg]).copy(), np.radians(dat["lo"][tg]).copy(), 6378.1, offs, None, None, None)
        npairs = int(offs.sum())
        print(f"{name:13s} {tag:8s} sources {ns:7d} targets {nt:7d} pairs {npairs/1e6:9.1f} M  ({npairs*20/1e9:5.2f} GB)  count s {time.time()-t0:5.1f}", flush=True)

# %% [361] 2026-12-11 20:35 UTC | Test free-background ETAS fit and validation score on ComCat
import os, sys, time, gc
import numpy as np
sys.path.insert(0, "forecast_v4/npp")
import npp, freefit
W = os.environ["QUAKE_WORKDIR"]
dat = npp.load(W, "ComCat_25")
val_end = npp.VAL_START["ComCat_25"] + " 00:00:00"
t0 = time.time()
f = freefit.fit_free(W, dat, val_end, 5.0)
print("fit s", round(time.time() - t0, 1), "iters", f["iterations"], "pairs", f["n_pairs"], "nan pbg", f["n_nan"], "n_t", f["n_t"], "n_hat", round(f["n_hat"], 1))
print({k: (round(v, 4) if v is not None else None) for k, v in f["theta"].items()})
t0 = time.time()
B = freefit.base_from(dat, f)
print("base s", round(time.time() - t0, 1), "bg/day in R", round(B.bg_day_R, 3), "plane", round(B.bg_day_P, 3), "fin mean", round(B.bg["fin"].mean(), 4))
# check KDE integrates to bg_day_R over R
rng = np.random.default_rng(1); ula, ulo = B.uniform_in_region(200000, rng)
print("MC integral of mu over R", round(B.area * B.mu_at(ula, ulo).mean(), 3))
t0 = time.time()
print("ETAS-free(train fit, 5 km) val LL", freefit.window_ll(B, dat["T_val"], dat["T_test"]), "s", round(time.time()-t0, 1))
P = npp.Base(dat)
print("published ETAS (fit on train+val, in-sample) val LL", freefit.window_ll(P, dat["T_val"], dat["T_test"]))
t0 = time.time()
f2 = freefit.fit_free(W, dat, val_end, 5.0, tol=1e-6)
print("tight fit s", round(time.time() - t0, 1), "iters", f2["iterations"])
B2 = freefit.base_from(dat, f2)
print("tight val LL", freefit.window_ll(B2, dat["T_val"], dat["T_test"]))
print({k: (round(v, 4) if v is not None else None) for k, v in f2["theta"].items()})

# %% [362] 2026-12-11 20:38 UTC | ETAS-free and v3-on-ETAS-free for ComCat_25
import os, sys
sys.path.insert(0, "forecast_v4/npp")
import run_free
R, info = run_free.main(os.environ["QUAKE_WORKDIR"], "ComCat_25")
print(R.to_string())

# %% [363] 2026-12-11 20:47 UTC | ETAS-free and v3-on-ETAS-free for the six other catalogs
import os, sys, gc, traceback
sys.path.insert(0, "forecast_v4/npp")
import run_free
W = os.environ["QUAKE_WORKDIR"]
for name in ["SCEDC_20", "SCEDC_25", "SCEDC_30", "WHITE_06", "SanJac_10", "SaltonSea_10"]:
    try:
        run_free.main(W, name)
    except Exception:
        print(f"FAILED {name}")
        traceback.print_exc()
    gc.collect()
S = run_free.write_summary(W)
cols = ["dataset", "chosen_bw_km", "theirs_total", "free_total", "v3frozen_total", "v3free_total", "gain_free_vs_theirs", "gain_v3frozen_vs_free", "gain_v3free_vs_free", "gain_v3free_vs_theirs"]
print(S[cols].to_string())

# %% [364] 2026-12-11 21:02 UTC | Audit check 1: test event counts, near-duplicates/ties, per-block gain concentration
import os, sys, json, time
sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
import shapely
from shapely.geometry import Polygon

W = os.environ["QUAKE_WORKDIR"]
REPO = f"{W}/.cache/forecast_v4/npp_bench/repo"
BENCH = f"{W}/.cache/forecast_v4/npp_bench"
VAL_START = {"ComCat_25": "1998-01-01", "SCEDC_20": "2005-01-01", "SCEDC_25": "2005-01-01", "SCEDC_30": "2005-01-01",
             "WHITE_06": "2014-01-01", "SanJac_10": "2014-01-01", "SaltonSea_10": "2014-01-01"}
DATASETS = list(VAL_START)

# where can I write scratch?
OUT = "audit"
try:
    with open(f"{OUT}/write_test.txt", "w") as fh: fh.write("ok\n")
except OSError as e:
    print("cannot write to audit:", e); OUT = f"{W}/.cache/audit_npp"; os.makedirs(OUT, exist_ok=True)
print("scratch dir:", OUT)

def load(name):
    """Re-implementation of npp.load's filtering (no pickle): window, region, rounding, M >= mc, time sort."""
    cfg = json.load(open(f"{REPO}/Experiments/ETAS/config/{name}.json"))
    cat = pd.read_csv(os.path.normpath(f"{REPO}/Experiments/ETAS/{cfg['fn_catalog']}"))
    cat["time"] = pd.to_datetime(cat["time"])
    aux, tw_end, test_end = (pd.Timestamp(cfg[k]) for k in ("auxiliary_start", "timewindow_end", "testwindow_end"))
    cat = cat[(cat.time >= aux) & (cat.time < test_end)]
    coords = np.load(os.path.normpath(f"{REPO}/Experiments/ETAS/{cfg['shape_coords']}"), allow_pickle=False)
    poly = Polygon(coords)
    keep = shapely.intersects_xy(poly, cat.latitude.to_numpy(), cat.longitude.to_numpy())
    cat = cat[keep].sort_values(by="time")
    dm, mc = float(cfg["delta_m"]), float(cfg["mc"])
    raw_m = cat["magnitude"].to_numpy(float)
    cat["magnitude"] = np.floor(cat["magnitude"] / dm + 0.5) * dm
    cat = cat[cat["magnitude"] >= mc].sort_values(by="time")
    t = ((cat.time - aux) / pd.Timedelta(days=1)).to_numpy()
    d = lambda ts: (pd.Timestamp(ts) - aux) / pd.Timedelta(days=1)
    return dict(cat=cat, t=t, la=cat.latitude.to_numpy(float), lo=cat.longitude.to_numpy(float), m=cat.magnitude.to_numpy(float),
                aux=aux, T_val=d(VAL_START[name]), T_test=d(tw_end), T_end=d(test_end), mc=mc, coords=coords, cfg=cfg)

KM = 6.3781e3 * np.pi / 180
rows = []
for name in DATASETS:
    D = load(name)
    t, la, lo = D["t"], D["la"], D["lo"]
    info = json.load(open(f"{BENCH}/info_{name}.json"))
    te = np.nonzero(t >= D["T_test"])[0]
    # min distance (km) to any earlier event within dt windows (strictly earlier position)
    res = {}
    for dts, lab in ((0.0, "tie"), (1 / 86400, "1s"), (10 / 86400, "10s"), (60 / 86400, "60s")):
        j0 = np.searchsorted(t, t[te] - dts, side="left")
        mind = np.full(te.size, np.inf)
        for k, i in enumerate(te):
            if j0[k] < i:
                js = np.arange(j0[k], i)
                dy = (la[js] - la[i]) * KM; dx = (lo[js] - lo[i]) * KM * np.cos(np.radians(la[i]))
                mind[k] = np.sqrt(dx * dx + dy * dy).min()
        res[lab] = mind
    same_time = np.sum(np.diff(t)[te[0] - 1:] == 0)
    exact_dup = np.sum((res["tie"] < 0.01))
    rows.append(dict(dataset=name, n_test_mine=te.size, n_test_info=info["n_test"],
                     ties_any=int(same_time), exact_dup_lt10m=int(exact_dup),
                     prev_1s_1km=int(np.sum(res["1s"] <= 1)), prev_10s_2km=int(np.sum(res["10s"] <= 2)),
                     prev_60s_5km=int(np.sum(res["60s"] <= 5)), frac_60s_5km=float(np.mean(res["60s"] <= 5))))
R1 = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(R1.to_string(index=False))

# per-block gain decomposition
rows = []
for name in DATASETS:
    b = np.load(f"{BENCH}/blocks_{name}.npz")
    D_aux = pd.Timestamp(json.load(open(f"{REPO}/Experiments/ETAS/config/{name}.json"))["auxiliary_start"])
    n, d = b["n_b"], b["LL_V_b"] - b["LL_E_b"]
    tot = d.sum() / n.sum()
    o = np.argsort(-d)
    top = o[:3]
    dates = [(D_aux + pd.Timedelta(days=float(b["edges"][k]))).strftime("%Y-%m-%d") for k in top]
    ex1 = (d.sum() - d[o[0]]) / (n.sum() - n[o[0]])
    ex3 = (d.sum() - d[o[:3]].sum()) / (n.sum() - n[o[:3]].sum())
    # bootstrap with longer blocks (merge consecutive 30-day blocks)
    cis = {}
    for merge in (1, 6, 12):
        k = np.arange(n.size) // merge
        nn, dd = np.bincount(k, n), np.bincount(k, d)
        idx = np.random.default_rng(1).integers(0, nn.size, (2000, nn.size))
        g = dd[idx].sum(1) / nn[idx].sum(1)
        cis[merge] = np.percentile(g, [2.5, 97.5]).round(3).tolist()
    pos_blocks = np.mean(d[n > 0] / n[n > 0] > 0)
    rows.append(dict(dataset=name, gain=round(tot, 4), top3_block_starts=dates, top3_share_of_gain=round(d[top].sum() / d.sum(), 3),
                     top3_share_of_events=round(n[top].sum() / n.sum(), 3), gain_excl_top1=round(ex1, 4), gain_excl_top3=round(ex3, 4),
                     ci_30d=cis[1], ci_180d=cis[6], ci_365d=cis[12], frac_blocks_positive=round(pos_blocks, 3)))
R2 = pd.DataFrame(rows)
print(R2.to_string(index=False))
R1.to_csv(f"{OUT}/check1_catalog_hygiene.csv", index=False)
R2.to_csv(f"{OUT}/check1_block_gain.csv", index=False)

# %% [365] 2026-12-11 21:05 UTC | Audit check 2: SCEDC_30 reproduction, independent compensator, sampler identities, gain decomposition, split bias
import os, sys, json, time
os.environ["OMP_NUM_THREADS"] = "2"
sys.dont_write_bytecode = True
sys.path.insert(0, "forecast_v4/npp")
import numpy as np, pandas as pd
import npp, run_npp
assert npp.__file__.startswith("forecast_v4/npp"), npp.__file__
t00 = time.time()
W = os.environ["QUAKE_WORKDIR"]
BENCH = f"{W}/.cache/forecast_v4/npp_bench"
OUT = "audit"
name = "SCEDC_30"
info = json.load(open(f"{BENCH}/info_{name}.json"))
Rpub = pd.read_csv(f"{BENCH}/results_{name}.csv").set_index("model")
dat = npp.load(W, name)
B = npp.Base(dat)
t, N = B.t, B.t.size
T_tr, T_va, T_te, T_end = dat["T_train"], dat["T_val"], dat["T_test"], dat["T_end"]
test_idx = dat["test_idx"]; n_test = test_idx.size
i1 = int(test_idx[0])
ev = B.event_terms(i1 - 1, N)
sc = npp.etas_scores(B, ev, i1)
lam_te, gR_te = sc["lam"], sc["gR"]
print(f"[{time.time()-t00:5.1f}s] ETAS plane repro {sc['LL'].mean():.6f} published {-dat['scores']['ETAS']['nll']:.6f}")

# ---- the frozen recipe's final step, same seeds as run_npp (seed0=100): refit 103, test 104 ----
gname, sname = info["chosen_G"].split("/")
groups = run_npp.GROUPS[gname]
Ftv, _ = npp.rows(B, T_tr, T_te, run_npp.R_TRAIN, 103, groups=("cat", "base", "loc"))
m_fin = npp.fit(Ftv, npp.feat_cols(Ftv, groups), run_npp.SIZES[sname])
print(f"[{time.time()-t00:5.1f}s] refit rows {len(Ftv)} alpha {m_fin.alpha_:.6f} (info {info['alpha_final']:.6f})")
Fte, Cte = npp.rows(B, T_te, T_end, run_npp.R_EVAL, 104, groups=("cat", "base", "loc"))
te = Fte.is_target.to_numpy()
assert np.array_equal(Fte.ev.to_numpy()[te], test_idx)
f_te = npp.f_of(m_fin, Fte) + m_fin.alpha_
G_ev = np.exp(f_te[te])
tc, Lc, Gc = Fte.t.to_numpy()[~te], Fte.L.to_numpy()[~te], np.exp(f_te[~te])
edges = np.arange(T_te, T_end, run_npp.BLOCK)
edges = np.r_[edges, T_end] if edges[-1] < T_end - 1e-9 else edges
nb = edges.size - 1
bc = np.clip(np.searchsorted(edges, tc, side="right") - 1, 0, nb - 1)
LamB = float(B.expected_region(edges).sum())
LamG = float(np.sum(Lc * Gc))
w1, w2, w3 = info["blend_w"]
assert w3 == 0.0
LL_E = (np.log(lam_te).sum() - LamB) / n_test
LL_G = (np.log(G_ev * lam_te).sum() - LamG) / n_test
LL_V = (np.log(w1 * G_ev * lam_te + w2 * lam_te).sum() - (w1 * LamG + w2 * LamB)) / n_test
print(f"[{time.time()-t00:5.1f}s] repro ETAS_region {LL_E:.6f} vs {Rpub.loc['ETAS_region','total']:.6f}; baseG {LL_G:.6f} vs "
      f"{Rpub.loc['baseG_region','total']:.6f}; v3 {LL_V:.6f} vs {Rpub.loc['v3_region','total']:.6f}")
print(f"   n_test {n_test}, Lam_base {LamB:.1f}, Lam_G (r=5, seed 104) {LamG:.1f}, mean log G at events {np.log(G_ev).mean():.4f}")

# ---- (a) independent compensator: new seed, 4x more controls ----
F2, C2 = npp.rows(B, T_te, T_end, 20.0, 9001, groups=("cat", "base", "loc"))
c2 = ~F2.is_target.to_numpy()
F2c = F2[c2].reset_index(drop=True)
G2 = np.exp(npp.f_of(m_fin, F2c) + m_fin.alpha_)
L2 = F2c.L.to_numpy()
LamG2 = float(np.sum(L2 * G2))
def tail(LG):
    s = np.sort(LG)[::-1]
    return dict(ess=float(LG.sum() ** 2 / np.sum(LG ** 2)), top10_share=float(s[:10].sum() / s.sum()), max_G=float(s[0] / LG.mean() * 1.0))
print(f"[{time.time()-t00:5.1f}s] Lam_G r=20 seed 9001: {LamG2:.1f} (r=5: {LamG:.1f}); shift in v3 gain per quake if r=20 used: "
      f"{-w1 * (LamG2 - LamG) / n_test:+.4f}; tails r=5 {tail(Lc * Gc)}, r=20 {tail(L2 * G2)}")
print(f"   max G at controls r=5 {Gc.max():.1f}, r=20 {G2.max():.1f}; max G at test quakes {G_ev.max():.1f}; "
      f"G quantiles at controls (1,50,99%) {np.percentile(G2,[1,50,99]).round(3)}")

# ---- (b) sampler identities (r=20 controls ~ base intensity on R x test window) ----
lamB_c = 10 ** F2c["log10_lam_base"].to_numpy()
share_bg = F2c["bshare_base"].to_numpy()
Lam2, area, Tw = C2["Lam"], B.area, T_end - T_te
Lbg = B.bg_day_R * Tw
id1 = np.mean(1 / lamB_c) * Lam2 / (area * Tw)
se1 = np.std(1 / lamB_c, ddof=1) / np.sqrt(lamB_c.size) * Lam2 / (area * Tw)
id2 = np.mean(1 - share_bg); target2 = (Lam2 - Lbg) / Lam2
print(f"   identity E[1/lam_B]*Lam/(|R| T) = {id1:.4f} +- {se1:.4f} (should be 1); E[triggered share] = {id2:.4f} vs Ltr/Lam = {target2:.4f}")

# ---- (c) gain decomposition by time since last quake within 5 km (exact: events minus controls per bin) ----
def last5(F):
    return 10 ** F["log10_last_r5"].to_numpy()
le, lc = last5(Fte[te]), last5(F2c)
bins = [0, 1 / 1440, 1 / 24, 1.0, 30.0, 365.0, 1e9]
labs = ["<1min", "1min-1h", "1h-1d", "1d-30d", "30d-1y", ">1y/none"]
ke, kc = np.digitize(le, bins) - 1, np.digitize(lc, bins) - 1
lg_ev = np.log(w1 * G_ev + w2)
dec = []
for k, lab in enumerate(labs):
    a = lg_ev[ke == k].sum(); b = w1 * np.sum((L2 * (G2 - 1))[kc == k])
    dec.append(dict(bin=lab, n_events=int((ke == k).sum()), exp_base=float(L2[kc == k].sum()), exp_v3=float(np.sum((L2 * (w1 * G2 + w2))[kc == k])),
                    sum_logratio=float(a), compensator_change=float(b), gain_per_test_quake=float((a - b) / n_test)))
dec = pd.DataFrame(dec)
print(dec.round(3).to_string(index=False))
print(f"   sum of bins {dec.gain_per_test_quake.sum():.4f} (total with r=20 compensator {(lg_ev.sum() - w1 * np.sum(L2 * (G2 - 1))) / n_test:.4f})")
# by background share of the base at the point
bb = [0, 0.1, 0.5, 0.9, 1.0001]
ke2, kc2 = np.digitize(Fte[te]["bshare_base"].to_numpy(), bb) - 1, np.digitize(share_bg, bb) - 1
dec2 = [dict(bg_share=f"{bb[k]}-{bb[k+1]}", n_events=int((ke2 == k).sum()), exp_base=float(L2[kc2 == k].sum()),
             gain_per_test_quake=float((lg_ev[ke2 == k].sum() - w1 * np.sum((L2 * (G2 - 1))[kc2 == k])) / n_test)) for k in range(4)]
print(pd.DataFrame(dec2).round(3).to_string(index=False))

# ---- (d) Jensen bias of the tll/sll split (K_SUB = 32 points per quake for the ground-rate ratio) ----
rng = np.random.default_rng(4242)
sub = np.sort(rng.choice(n_test, 300, replace=False))
K = 256
qt, qla, qlo = [], [], []
for s_ in sub:
    i = int(test_idx[s_]); la_, lo_ = B.space_points(i, K, rng)
    qt.append(np.full(la_.size, t[i])); qla.append(la_); qlo.append(lo_)
Fsp = npp.features(B, np.concatenate(qt), np.concatenate(qla), np.concatenate(qlo), groups=("cat", "base", "loc"))
Gsp = np.exp(npp.f_of(m_fin, Fsp) + m_fin.alpha_).reshape(-1, K)
r_full = np.log(w1 * Gsp.mean(1) + w2)
r_32 = np.log(w1 * Gsp.reshape(-1, 8, 32).mean(2) + w2)          # 8 disjoint K=32 estimates per quake
bias32 = (r_32.mean(1) - r_full).mean() * 8 / 7
print(f"[{time.time()-t00:5.1f}s] split bias: E[log ratio, K=32] - log ratio = {bias32:+.4f} per quake (tll too low, sll too high by this); "
      f"mean within-quake CV of G {np.mean(Gsp.std(1) / Gsp.mean(1)):.3f}")
np.savez(f"{OUT}/check2_{name}.npz", G_ev=G_ev, lam_te=lam_te, last5_ev=le, G2=G2, L2=L2, last5_c=lc, Gsp=Gsp, sub=sub)
dec.to_csv(f"{OUT}/check2_{name}_gain_by_last5.csv", index=False)
print(f"[{time.time()-t00:5.1f}s] done")

# %% [366] 2026-12-11 21:07 UTC | Audit check 3: null test, v3 correction on an ETAS-simulated SCEDC_30-like catalog (true ETAS as base)
import os, sys, json, time
os.environ["OMP_NUM_THREADS"] = "2"
sys.dont_write_bytecode = True
sys.path.insert(0, "forecast_v4/npp")
import numpy as np, pandas as pd
import npp, run_npp
assert npp.__file__.startswith("forecast_v4/npp")
t00 = time.time()
W = os.environ["QUAKE_WORKDIR"]
OUT = "audit"
name = "SCEDC_30"
dat = npp.load(W, name)
Br = npp.Base(dat)                       # helper: time-kernel table, region sampler, parameters
fp = dat["par"]["final_parameters"]
mc, beta, area, poly = dat["mc"], dat["beta"], dat["area"], dat["poly_xy"]
T_tr, T_va, T_te, T_end = dat["T_train"], dat["T_val"], dat["T_test"], dat["T_end"]
k0, a, gam, rho, d = Br.k0, Br.a, Br.gamma, Br.rho, Br.d
Iinf = float(Br.I(1e5))
# branching ratio over the plane for GR magnitudes truncated at m_max
M_MAX = 8.0
mm = np.linspace(mc, M_MAX, 20001); pm = beta * np.exp(-beta * (mm - mc)); pm /= np.trapz(pm, mm)
prod = k0 * np.exp(a * (mm - mc)) * np.pi / (rho * (d * np.exp(gam * (mm - mc))) ** rho) * Iinf
print(f"branching ratio (plane, m<= {M_MAX}) {np.trapz(prod * pm, mm):.3f}; mu*area per day {Br.mu*area:.4f}")

def gr(n, rng):
    u = rng.random(n)
    return mc - np.log(1 - u * (1 - np.exp(-beta * (M_MAX - mc)))) / beta

def simulate(seed):
    rng = np.random.default_rng(seed)
    nbg = rng.poisson(Br.mu * area * T_end)
    la, lo = Br.uniform_in_region(nbg, rng)
    ev_t, ev_la, ev_lo, ev_m = [rng.uniform(0, T_end, nbg)], [la], [lo], [gr(nbg, rng)]
    P = (ev_t[0], ev_la[0], ev_lo[0], ev_m[0]); gen = 0
    while P[0].size and gen < 200:
        pt, pla, plo, pm_ = P
        AS = k0 * np.exp(a * (pm_ - mc)) * np.pi / (rho * (d * np.exp(gam * (pm_ - mc))) ** rho)
        nk = rng.poisson(AS * Br.I(T_end - pt))
        par = np.repeat(np.arange(pt.size), nk)
        s = Br.I_inv(rng.random(par.size) * Br.I(T_end - pt[par]))
        ct = pt[par] + s
        D = d * np.exp(gam * (pm_[par] - mc))
        r = np.sqrt(D * ((1 - rng.random(par.size)) ** (-1 / rho) - 1)); th = rng.random(par.size) * 2 * np.pi
        cla = pla[par] + r * np.cos(th) / npp.KM_DEG
        clo = plo[par] + r * np.sin(th) / (npp.KM_DEG * np.cos(np.radians(pla[par])))
        ok = (ct < T_end) & np.isfinite(cla) & (np.abs(cla) < 89)
        ok[ok] = npp.pip(poly, cla[ok], clo[ok])
        P = (ct[ok], cla[ok], clo[ok], gr(int(ok.sum()), rng))
        for L_, v in zip((ev_t, ev_la, ev_lo, ev_m), P): L_.append(v)
        gen += 1
    t = np.concatenate(ev_t); o = np.argsort(t, kind="stable")
    return t[o], np.concatenate(ev_la)[o], np.concatenate(ev_lo)[o], np.concatenate(ev_m)[o], gen

res = []
for seed in (5, 6):
    t, la, lo, m, gen = simulate(seed)
    sim = dict(dat); sim.update(t=t, la=la, lo=lo, m=m, time=None)
    sim["test_idx"] = np.nonzero(t >= T_te)[0]
    nwin = [int(((t >= x) & (t < y)).sum()) for x, y in ((0, T_tr), (T_tr, T_va), (T_va, T_te), (T_te, T_end))]
    print(f"[{time.time()-t00:5.1f}s] sim seed {seed}: {t.size} events ({gen} generations), aux/train/val/test {nwin}, max M {m.max():.2f}")
    if t.size > 60000:
        print("  too large, skipped"); continue
    B = npp.Base(sim)                                # true parameters as the base
    groups = run_npp.GROUPS["cat+loc"]
    Ftv, _ = npp.rows(B, T_tr, T_te, run_npp.R_TRAIN, 103, groups=("cat", "base", "loc"))
    out = dict(seed=seed, n_events=t.size, n_test=nwin[3])
    for size in ("M", "L"):
        mdl = npp.fit(Ftv, npp.feat_cols(Ftv, groups), run_npp.SIZES[size])
        # in-sample gain on the training rows themselves
        fi = npp.f_of(mdl, Ftv) + mdl.alpha_
        ai, bi_ = npp.gain_terms(Ftv, fi)
        Fte, _ = npp.rows(B, T_te, T_end, run_npp.R_EVAL, 104, groups=("cat", "base", "loc"))
        f = npp.f_of(mdl, Fte) + mdl.alpha_
        a_, b_ = npp.gain_terms(Fte, f)
        n_t = int(Fte.is_target.sum())
        out[f"insample_gain_{size}"] = float((ai.sum() - bi_.sum()) / ai.size)
        out[f"test_gain_{size}"] = float((a_.sum() - b_.sum()) / n_t)
        out[f"test_mc_se_{size}"] = float(np.sqrt(np.sum(b_ ** 2)) / n_t)
        print(f"[{time.time()-t00:5.1f}s]   size {size}: in-sample gain {out[f'insample_gain_{size}']:+.4f}, TEST gain over true ETAS "
              f"{out[f'test_gain_{size}']:+.4f} (MC se {out[f'test_mc_se_{size}']:.4f})")
    res.append(out)
    if time.time() - t00 > 100: break
pd.DataFrame(res).to_csv(f"{OUT}/check3_null_sim_{name}.csv", index=False)
print(pd.DataFrame(res).round(4).to_string(index=False))

# %% [367] 2026-12-11 21:07 UTC | Audit check 3 (rerun): null test on an ETAS-simulated SCEDC_30-like catalog, true ETAS as base
import os, sys, json, time
os.environ["OMP_NUM_THREADS"] = "2"
sys.dont_write_bytecode = True
sys.path.insert(0, "forecast_v4/npp")
import numpy as np, pandas as pd
import npp, run_npp
assert npp.__file__.startswith("forecast_v4/npp")
t00 = time.time()
W = os.environ["QUAKE_WORKDIR"]
OUT = "audit"
name = "SCEDC_30"
dat = npp.load(W, name)
Br = npp.Base(dat)                       # helper: time-kernel table, region sampler, parameters
mc, beta, area, poly = dat["mc"], dat["beta"], dat["area"], dat["poly_xy"]
T_tr, T_va, T_te, T_end = dat["T_train"], dat["T_val"], dat["T_test"], dat["T_end"]
k0, a, gam, rho, d = Br.k0, Br.a, Br.gamma, Br.rho, Br.d
Iinf = float(Br.I(1e5))
M_MAX = 8.0
mm = np.linspace(mc, M_MAX, 20001); pm = beta * np.exp(-beta * (mm - mc)); pm /= np.trapezoid(pm, mm)
prod = k0 * np.exp(a * (mm - mc)) * np.pi / (rho * (d * np.exp(gam * (mm - mc))) ** rho) * Iinf
print(f"branching ratio (plane, m<= {M_MAX}) {np.trapezoid(prod * pm, mm):.3f}; mu*area per day {Br.mu*area:.4f}")

def gr(n, rng):
    u = rng.random(n)
    return mc - np.log(1 - u * (1 - np.exp(-beta * (M_MAX - mc)))) / beta

def simulate(seed):
    rng = np.random.default_rng(seed)
    nbg = rng.poisson(Br.mu * area * T_end)
    la, lo = Br.uniform_in_region(nbg, rng)
    ev_t, ev_la, ev_lo, ev_m = [rng.uniform(0, T_end, nbg)], [la], [lo], [gr(nbg, rng)]
    P = (ev_t[0], ev_la[0], ev_lo[0], ev_m[0]); gen = 0
    while P[0].size and gen < 200:
        pt, pla, plo, pm_ = P
        AS = k0 * np.exp(a * (pm_ - mc)) * np.pi / (rho * (d * np.exp(gam * (pm_ - mc))) ** rho)
        nk = rng.poisson(AS * Br.I(T_end - pt))
        par = np.repeat(np.arange(pt.size), nk)
        s = Br.I_inv(rng.random(par.size) * Br.I(T_end - pt[par]))
        ct = pt[par] + s
        D = d * np.exp(gam * (pm_[par] - mc))
        r = np.sqrt(D * ((1 - rng.random(par.size)) ** (-1 / rho) - 1)); th = rng.random(par.size) * 2 * np.pi
        cla = pla[par] + r * np.cos(th) / npp.KM_DEG
        clo = plo[par] + r * np.sin(th) / (npp.KM_DEG * np.cos(np.radians(pla[par])))
        ok = (ct < T_end) & np.isfinite(cla) & (np.abs(cla) < 89)
        ok[ok] = npp.pip(poly, cla[ok], clo[ok])
        P = (ct[ok], cla[ok], clo[ok], gr(int(ok.sum()), rng))
        for L_, v in zip((ev_t, ev_la, ev_lo, ev_m), P): L_.append(v)
        gen += 1
    t = np.concatenate(ev_t); o = np.argsort(t, kind="stable")
    return t[o], np.concatenate(ev_la)[o], np.concatenate(ev_lo)[o], np.concatenate(ev_m)[o], gen

res = []
for seed in (5, 6):
    t, la, lo, m, gen = simulate(seed)
    sim = dict(dat); sim.update(t=t, la=la, lo=lo, m=m, time=None)
    sim["test_idx"] = np.nonzero(t >= T_te)[0]
    nwin = [int(((t >= x) & (t < y)).sum()) for x, y in ((0, T_tr), (T_tr, T_va), (T_va, T_te), (T_te, T_end))]
    print(f"[{time.time()-t00:5.1f}s] sim seed {seed}: {t.size} events ({gen} generations), aux/train/val/test {nwin}, max M {m.max():.2f}")
    if t.size > 60000:
        print("  too large, skipped"); continue
    B = npp.Base(sim)                                # true parameters as the base
    groups = run_npp.GROUPS["cat+loc"]
    Ftv, _ = npp.rows(B, T_tr, T_te, run_npp.R_TRAIN, 103, groups=("cat", "base", "loc"))
    Fte, _ = npp.rows(B, T_te, T_end, run_npp.R_EVAL, 104, groups=("cat", "base", "loc"))
    out = dict(seed=seed, n_events=t.size, n_test=nwin[3])
    for size in ("M", "L"):
        mdl = npp.fit(Ftv, npp.feat_cols(Ftv, groups), run_npp.SIZES[size])
        fi = npp.f_of(mdl, Ftv) + mdl.alpha_
        ai, bi_ = npp.gain_terms(Ftv, fi)
        f = npp.f_of(mdl, Fte) + mdl.alpha_
        a_, b_ = npp.gain_terms(Fte, f)
        n_t = int(Fte.is_target.sum())
        out[f"insample_gain_{size}"] = float((ai.sum() - bi_.sum()) / ai.size)
        out[f"test_gain_{size}"] = float((a_.sum() - b_.sum()) / n_t)
        out[f"test_mc_se_{size}"] = float(np.sqrt(np.sum(b_ ** 2)) / n_t)
        print(f"[{time.time()-t00:5.1f}s]   size {size}: in-sample gain {out[f'insample_gain_{size}']:+.4f}, TEST gain over true ETAS "
              f"{out[f'test_gain_{size}']:+.4f} (MC se {out[f'test_mc_se_{size}']:.4f})")
    res.append(out)
    if time.time() - t00 > 100: break
pd.DataFrame(res).to_csv(f"{OUT}/check3_null_sim_{name}.csv", index=False)
print(pd.DataFrame(res).round(4).to_string(index=False))

# %% [368] 2026-12-11 21:41 UTC | Null-test prep: branching ratios and expected sizes per catalog under magnitude caps
import os, sys
os.environ["OMP_NUM_THREADS"] = "2"
sys.dont_write_bytecode = True
sys.path.insert(0, "forecast_v4/npp")
import numpy as np, pandas as pd
import npp
W = os.environ["QUAKE_WORKDIR"]
rows = []
for name in npp.DATASETS:
    dat = npp.load(W, name)
    fp = dat["par"]["final_parameters"]
    mc, beta, dm = dat["mc"], dat["beta"], float(dat["cfg"]["delta_m"])
    k0, a, gam, rho = 10 ** fp["log10_k0"], fp["a"], fp["gamma"], fp["rho"]
    d, c, om, tau = 10 ** fp["log10_d"], 10 ** fp["log10_c"], fp["omega"], 10 ** fp["log10_tau"]
    sys.path.insert(0, "etasfast")
    from etasfast.core import time_integral
    Iinf = float(time_integral(c, om, tau, np.zeros(1), np.array([np.inf]))[0])
    mmax_obs = float(dat["m"].max())
    out = dict(dataset=name, N_real=dat["t"].size, mmax_obs=mmax_obs, a_minus_rho_gamma=round(a - rho * gam, 3), beta=round(beta, 3),
               mu_area_day=10 ** fp["log10_mu"] * dat["area"], T_end=dat["T_end"])
    for cap in (mmax_obs + dm / 2, 8.0):
        grid = np.arange(mc, cap + 1e-9, dm)
        p = np.exp(-beta * (grid - mc)); p /= p.sum()
        prod = k0 * np.exp(a * (grid - mc)) * np.pi / (rho * (d * np.exp(gam * (grid - mc))) ** rho) * Iinf
        out[f"n_branch_cap{'obs' if cap < 8 else '8'}"] = float(np.sum(p * prod))
    out["bg_events_expected"] = out["mu_area_day"] * out["T_end"]
    out["N_sim_rough_capobs"] = out["bg_events_expected"] / max(1 - out["n_branch_capobs"], 1e-3)
    rows.append(out)
S = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(S.round(3).to_string(index=False))

# %% [369] 2026-12-11 21:43 UTC | Check repo .npy files load without pickle
import os, sys, json
import numpy as np
sys.path.insert(0, "forecast_v4/npp")
import npp
W = os.environ["QUAKE_WORKDIR"]
for name in npp.DATASETS:
    cfg = json.load(open(f"{W}/{npp.REPO_REL}/Experiments/ETAS/config/{name}.json"))
    p = os.path.normpath(f"{W}/{npp.REPO_REL}/Experiments/ETAS/{cfg['shape_coords']}")
    a = np.load(p, allow_pickle=False)
    dat = npp.load(W, name)
    print(name, os.path.basename(p), a.dtype, a.shape, "events", dat["t"].size, "test", dat["test_idx"].size)

# %% [370] 2026-12-11 21:43 UTC | Freeze: write sha256 of pipeline, imports and inputs
import os, sys, glob, hashlib, json, platform, subprocess, datetime
import numpy as np, scipy, sklearn, pandas as pd, shapely
import etas
W = os.environ["QUAKE_WORKDIR"]
REPO = f"{W}/.cache/forecast_v4/npp_bench/repo"
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
groups = {
 "pipeline (forecast_v4/npp)": [f"forecast_v4/npp/{f}" for f in ("npp.c", "libnpp.so", "npp.py", "run_npp.py", "freefit.py", "run_free.py")],
 "etasfast (imported by npp.Base and freefit)": sorted(glob.glob("etasfast/etasfast/*.py")) + ["etasfast/etasfast/libetasfast.so", "etasfast/csrc/etasfast.c", "etasfast/csrc/hot.c", "etasfast/build.sh"],
 "etas package 4.1.0 (imported by etasfast.fit)": sorted(glob.glob(os.path.dirname(etas.__file__) + "/*.py")),
 "benchmark inputs (EarthquakeNPP repo, read only)": sorted(set(
     [f"{REPO}/Datasets/ComCat/ComCat_catalog.csv", f"{REPO}/Datasets/ComCat/california_shape.npy",
      f"{REPO}/Datasets/SCEDC/SCEDC_catalog.csv", f"{REPO}/Datasets/SCEDC/SCEDC_shape.npy",
      f"{REPO}/Datasets/WHITE/WHITE_catalog.csv", f"{REPO}/Datasets/WHITE/WHITE_shape.npy",
      f"{REPO}/Datasets/QTM/SanJac_catalog.csv", f"{REPO}/Datasets/QTM/SanJac_shape.npy",
      f"{REPO}/Datasets/QTM/SaltonSea_catalog.csv", f"{REPO}/Datasets/QTM/SaltonSea_shape.npy",
      f"{REPO}/Experiments/out_metrics.csv", f"{REPO}/Experiments/ETAS/output_data_ComCat_25/augmented_catalog.csv"]
     + [f"{REPO}/Experiments/ETAS/config/{n}.json" for n in ("ComCat_25", "SCEDC_20", "SCEDC_25", "SCEDC_30", "WHITE_06", "SanJac_10", "SaltonSea_10")]
     + [f"{REPO}/Experiments/ETAS/output_data_{n}/{f}" for n in ("ComCat_25", "SCEDC_20", "SCEDC_25", "SCEDC_30", "WHITE_06", "SanJac_10", "SaltonSea_10") for f in ("parameters_0.json", "ll_scores.json")])),
}
gcc = subprocess.run(["gcc", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
lines = [f"# EarthquakeNPP v3 pipeline, frozen {datetime.datetime.utcnow().isoformat(timespec='seconds')}Z, after the two pre-publication fixes",
         "# (np.load allow_pickle=False for the repo's .npy files; tll/sll split Monte Carlo points 32 -> 256), before any new scoring.",
         f"# python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}, scikit-learn {sklearn.__version__}, pandas {pd.__version__}, shapely {shapely.__version__}, etas {etas.__version__}, {gcc}",
         "# sha256  path"]
for g, files in groups.items():
    lines.append(f"## {g}")
    for p in files:
        lines.append(f"{sha(p)}  {p}")
open("results/npp_frozen_hashes.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines[:12])); print("...", len(lines), "lines")
before = dict(l.split()[::-1] for l in open("results/npp_code_hashes_before_fixes.txt").read().strip().splitlines())
now = {os.path.basename(l.split()[1]): l.split()[0] for l in lines if l.startswith(tuple("0123456789abcdef")) and "/forecast_v4/npp/" in l}
for k in sorted(before):
    print(f"{k:12s} {'changed' if before[k] != now[k] else 'same'}")

# %% [371] 2026-12-11 21:44 UTC | Null test pass 1: SCEDC_30 rep 1 (simulate, refit ETAS, frozen recipe, score once)
import os, sys, hashlib
os.environ["OMP_NUM_THREADS"] = "2"
sys.dont_write_bytecode = True
sys.path.insert(0, "audit/null")
import null_driver as nd
print("driver sha256", hashlib.sha256(open(nd.__file__, "rb").read()).hexdigest()[:16], "| npp", nd.npp.__file__, "| etasfast", nd.ef.__file__)
W = os.environ["QUAKE_WORKDIR"]
name, rep = "SCEDC_30", 1
row = nd.run_one(name, rep, 1000 * rep + nd.npp.DATASETS.index(name), W)
print(row)

# %% [372] 2026-12-11 21:44 UTC | Step 3: re-score ComCat_25 from frozen code
import os, sys
sys.path.insert(0, "forecast_v4/npp")
import rescore_frozen
out = rescore_frozen.rescore(os.environ["QUAKE_WORKDIR"], "ComCat_25")
print(out.to_string())

# %% [373] 2026-12-11 21:48 UTC | Null test pass 1: SanJac_10 rep 1 (plus backfill of base x G MC se for SCEDC_30 rep 1)
import os, sys, json, hashlib
os.environ["OMP_NUM_THREADS"] = "2"
sys.dont_write_bytecode = True
sys.path.insert(0, "audit/null")
import pandas as pd
import null_driver as nd
print("driver sha256", hashlib.sha256(open(nd.__file__, "rb").read()).hexdigest()[:16])
# backfill the base x G Monte Carlo se for rows written before that column existed
df = pd.read_csv(nd.CSV)
if "mc_se_baseG" not in df.columns:
    df.insert(df.columns.get_loc("gain_baseG") + 1, "mc_se_baseG", [
        json.load(open(f"{nd.NULL}/runs/{r.catalog}_rep{r.replicate}/.cache/forecast_v4/npp_bench/info_{r.catalog}.json"))["mc_se_G"]
        for r in df.itertuples()])
    df.to_csv(nd.CSV, index=False)
print(df[["catalog", "replicate", "n_test", "gain_per_quake", "mc_se", "gain_baseG", "mc_se_baseG"]].to_string(index=False))
W = os.environ["QUAKE_WORKDIR"]
name, rep = "SanJac_10", 1
row = nd.run_one(name, rep, 1000 * rep + nd.npp.DATASETS.index(name), W)

# %% [374] 2026-12-11 21:53 UTC | Step 3: re-score ComCat_25 (one thread)
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys
from threadpoolctl import threadpool_limits
threadpool_limits(1)
sys.path.insert(0, "forecast_v4/npp")
import rescore_frozen
out = rescore_frozen.rescore(os.environ["QUAKE_WORKDIR"], "ComCat_25")
print(out.to_string())

# %% [375] 2026-12-11 21:53 UTC | Null test pass 1: SCEDC_25 rep 1 (simulate, refit ETAS, frozen recipe, score once)
import os, sys, hashlib
os.environ["OMP_NUM_THREADS"] = "2"
sys.dont_write_bytecode = True
sys.path.insert(0, "audit/null")
import null_driver as nd
print("driver sha256", hashlib.sha256(open(nd.__file__, "rb").read()).hexdigest()[:16])
W = os.environ["QUAKE_WORKDIR"]
name, rep = "SCEDC_25", 1
row = nd.run_one(name, rep, 1000 * rep + nd.npp.DATASETS.index(name), W)

# %% [376] 2026-12-11 22:00 UTC | Null test pass 1: SCEDC_25 rep 1, single-threaded (restart after OpenMP oversubscription stall)
import os, sys, hashlib
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
sys.dont_write_bytecode = True
sys.path.insert(0, "audit/null")
import null_driver as nd
print("driver sha256", hashlib.sha256(open(nd.__file__, "rb").read()).hexdigest()[:16])
W = os.environ["QUAKE_WORKDIR"]
name, rep = "SCEDC_25", 1
row = nd.run_one(name, rep, 1000 * rep + nd.npp.DATASETS.index(name), W)

# %% [377] 2026-12-11 22:02 UTC | Null test pass 1: SaltonSea_10 rep 1 (near-critical ETAS; size-bounded redraws)
import os, sys, hashlib
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
sys.dont_write_bytecode = True
sys.path.insert(0, "audit/null")
import null_driver as nd
print("driver sha256", hashlib.sha256(open(nd.__file__, "rb").read()).hexdigest()[:16])
W = os.environ["QUAKE_WORKDIR"]
name, rep = "SaltonSea_10", 1
row = nd.run_one(name, rep, 1000 * rep + nd.npp.DATASETS.index(name), W)

# %% [378] 2026-12-11 22:04 UTC | Null test pass 1: WHITE_06 rep 1 (simulate, refit ETAS, frozen recipe, score once)
import os, sys, hashlib
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
sys.dont_write_bytecode = True
sys.path.insert(0, "audit/null")
import null_driver as nd
print("driver sha256", hashlib.sha256(open(nd.__file__, "rb").read()).hexdigest()[:16])
W = os.environ["QUAKE_WORKDIR"]
name, rep = "WHITE_06", 1
row = nd.run_one(name, rep, 1000 * rep + nd.npp.DATASETS.index(name), W)

# %% [379] 2026-12-11 22:11 UTC | Null test pass 1: ComCat_25 rep 1 (simulate, refit ETAS, frozen recipe, score once)
import os, sys, hashlib
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
sys.dont_write_bytecode = True
sys.path.insert(0, "audit/null")
import null_driver as nd
print("driver sha256", hashlib.sha256(open(nd.__file__, "rb").read()).hexdigest()[:16])
W = os.environ["QUAKE_WORKDIR"]
name, rep = "ComCat_25", 1
row = nd.run_one(name, rep, 1000 * rep + nd.npp.DATASETS.index(name), W)

# %% [380] 2026-12-11 22:15 UTC | Null test pass 1: SCEDC_20 rep 1 (largest catalog; simulate, refit ETAS, frozen recipe, score once)
import os, sys, hashlib
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
sys.dont_write_bytecode = True
sys.path.insert(0, "audit/null")
import null_driver as nd
print("driver sha256", hashlib.sha256(open(nd.__file__, "rb").read()).hexdigest()[:16])
W = os.environ["QUAKE_WORKDIR"]
name, rep = "SCEDC_20", 1
row = nd.run_one(name, rep, 1000 * rep + nd.npp.DATASETS.index(name), W)

# %% [381] 2026-12-11 22:18 UTC | Step 3: re-score the six other catalogs (one thread)
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, gc, traceback
from threadpoolctl import threadpool_limits
threadpool_limits(1)
sys.path.insert(0, "forecast_v4/npp")
import rescore_frozen
W = os.environ["QUAKE_WORKDIR"]
for name in ["SCEDC_20", "SCEDC_25", "SCEDC_30", "WHITE_06", "SanJac_10", "SaltonSea_10"]:
    try:
        out = rescore_frozen.rescore(W, name)
        print(out[["dataset", "model", "total_reported", "total_rescored", "abs_diff", "match_1e4", "same_validation_choice"]].to_string(), flush=True)
    except Exception:
        print(f"FAILED {name}"); traceback.print_exc()
    gc.collect()

# %% [382] 2026-12-11 22:18 UTC | Test adaptive-background ETAS on SanJac (one thread)
import os
os.environ["OMP_NUM_THREADS"] = "1"
import sys, time
import numpy as np
from threadpoolctl import threadpool_limits
threadpool_limits(1)
sys.path.insert(0, "forecast_v4/npp")
import npp, freefit, adaptive as ad
W = os.environ["QUAKE_WORKDIR"]
dat = npp.load(W, "SanJac_10")
val_end = npp.VAL_START["SanJac_10"] + " 00:00:00"
for k, fl in ((5, 0.2), (2, 0.05)):
    t0 = time.time()
    f = ad.fit_adaptive(W, dat, val_end, k, fl)
    B = ad.AdaptiveBase(dat, f)
    ll, n, Lam = freefit.window_ll(B, dat["T_val"], dat["T_test"])
    rng = np.random.default_rng(1); ula, ulo = B.uniform_in_region(200000, rng)
    print(f"k {k} floor {fl}: {f['iterations']} it, fit {f['fit_s']:.1f}s, nnz {f['nnz']}, median width {f['bw_median']:.3f} km, NaN {f['n_nan']}, "
          f"n_hat {f['n_hat']:.0f} of {f['n_t']}; bg/day in R {B.bg_day_R:.3f}, MC integral {B.area * B.mu_at(ula, ulo).mean():.3f}; "
          f"val LL {ll:.4f} (expected {Lam:.0f} vs {n}); total s {time.time()-t0:.1f}")
    print({kk: round(v, 4) for kk, v in f["theta"].items() if v is not None})
    C = B.sample_controls(dat["T_val"], dat["T_val"] + 30, 2.0, np.random.default_rng(2))
    print("controls sampled", C["n"], "Lam", round(C["Lam"], 1), "exact", round(B.expected_region([dat["T_val"], dat["T_val"] + 30])[0], 1))

# %% [383] 2026-12-11 22:23 UTC | Null test pass 2: reps 2-3 for SCEDC_30, SanJac_10, SCEDC_25, SaltonSea_10 (CSV written after each)
import os, sys, hashlib, traceback, gc
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
sys.dont_write_bytecode = True
sys.path.insert(0, "audit/null")
import pandas as pd
import null_driver as nd
print("driver sha256", hashlib.sha256(open(nd.__file__, "rb").read()).hexdigest()[:16])
print(pd.read_csv(nd.CSV)[["catalog", "replicate", "n_test", "gain_per_quake", "mc_se", "gain_baseG", "truth_minus_refitETAS", "v3_minus_truth"]].round(4).to_string(index=False))
W = os.environ["QUAKE_WORKDIR"]
for rep in (2, 3):
    for name in ("SCEDC_30", "SanJac_10", "SCEDC_25", "SaltonSea_10"):
        try:
            nd.run_one(name, rep, 1000 * rep + nd.npp.DATASETS.index(name), W)
        except Exception:
            print(f"FAILED {name} rep {rep}"); traceback.print_exc()
        gc.collect()
print(pd.read_csv(nd.CSV)[["catalog", "replicate", "n_test", "gain_per_quake", "mc_se", "gain_baseG", "truth_minus_refitETAS", "v3_minus_truth"]].round(4).to_string(index=False))

# %% [384] 2026-12-11 22:46 UTC | Step 4: ETAS-adaptive on all seven catalogs (one thread)
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, gc, traceback
from threadpoolctl import threadpool_limits
threadpool_limits(1)
sys.path.insert(0, "forecast_v4/npp")
import run_adaptive
W = os.environ["QUAKE_WORKDIR"]
for name in ["ComCat_25", "SCEDC_20", "SCEDC_25", "SCEDC_30", "WHITE_06", "SanJac_10", "SaltonSea_10"]:
    try:
        R, info = run_adaptive.main(W, name)
        print(R.to_string(), flush=True)
    except Exception:
        print(f"FAILED {name}"); traceback.print_exc()
    gc.collect()
S = run_adaptive.write_summary(W)
print(S[["dataset", "chosen_k", "chosen_floor_km", "theirs_total", "free_total", "adaptive_total", "v3frozen_total"]].to_string())

# %% [385] 2026-12-11 23:17 UTC | Step 5: gain breakdown for ComCat_25 (one thread)
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, time
from threadpoolctl import threadpool_limits
threadpool_limits(1)
import pandas as pd
sys.path.insert(0, "forecast_v4/npp")
import breakdown
W = os.environ["QUAKE_WORKDIR"]
t0 = time.time()
D = breakdown.main(W, "ComCat_25")
pd.set_option("display.width", 220)
print("s", round(time.time() - t0, 1))
print(D[["breakdown", "bin", "n_quakes", "share_quakes", "gain_nats", "gain_per_quake_in_bin", "share_of_gain", "gain_per_test_quake"]].to_string())
print("strongest", D.strongest_etas.iloc[0], "check total gain", D.check_total_gain.iloc[0], "v3 total recomputed", D.check_v3_total.iloc[0], "scored", D.check_v3_total_scored.iloc[0])

# %% [386] 2026-12-11 23:19 UTC | Step 5: breakdowns for all catalogs as inputs become ready
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, time, traceback
from threadpoolctl import threadpool_limits
threadpool_limits(1)
import numpy as np, pandas as pd
sys.path.insert(0, "forecast_v4/npp")
import breakdown, npp
W = os.environ["QUAKE_WORKDIR"]
out_dir = f"{W}/.cache/forecast_v4/npp_bench"; s5 = f"{out_dir}/step5"
for name in npp.DATASETS:
    need = [f"{out_dir}/results_adaptive_{name}.csv", f"{s5}/{name}_adaptive_fit.pkl", f"{s5}/{name}_perm_importance.csv", f"{s5}/{name}_v3test.npz", f"{out_dir}/results_frozen_{name}.csv"]
    while not all(os.path.exists(p) for p in need):
        time.sleep(30)
    time.sleep(5)
    try:
        t0 = time.time()
        D = breakdown.main(W, name)
        b = D[D.breakdown.str.startswith(("days", "km"))]
        sums = b.groupby("breakdown").gain_per_test_quake.sum().round(5).to_dict()
        print(f"{name}: strongest {D.strongest_etas.iloc[0]}, gain {D.check_total_gain.iloc[0]:.5f}, bin sums {sums}, "
              f"v3 recomputed {D.check_v3_total.iloc[0]:.6f} vs scored {D.check_v3_total_scored.iloc[0]:.6f}, {time.time() - t0:.0f}s", flush=True)
    except Exception:
        print(f"FAILED {name}"); traceback.print_exc()
A = breakdown.write_all(W)
print("wrote gain_breakdown.csv", A.shape)

# %% [387] 2026-12-12 00:13 UTC | Assemble step 3-5 tables, re-check frozen hashes, hash new code
import os
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import re, hashlib
import numpy as np, pandas as pd
W = os.environ["QUAKE_WORKDIR"]
D = f"{W}/.cache/forecast_v4/npp_bench"
NAMES = ["ComCat_25", "SCEDC_20", "SCEDC_25", "SCEDC_30", "WHITE_06", "SanJac_10", "SaltonSea_10"]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)

# ---- Step 3: re-score check
fr = pd.concat([pd.read_csv(f"{D}/results_frozen_{n}.csv") for n in NAMES], ignore_index=True)
print("STEP 3: catalogs", fr.dataset.nunique(), "| all totals within 1e-4:", bool(fr.match_1e4.all()),
      "| same validation choices:", bool(fr.same_validation_choice.all()), "| max abs diff %.1e" % fr.abs_diff.max())
v3 = fr[fr.model == "v3_region"].set_index("dataset").loc[NAMES]
fb = fr[fr.model == "ETAS_free"].set_index("dataset").loc[NAMES]
t3 = pd.DataFrame({"v3_total": v3.total_rescored, "v3_diff": v3.abs_diff, "free_total": fb.total_rescored, "free_diff": fb.abs_diff,
                   "free_bw": fb.chosen, "v3_tll_32pt": v3.tll_reported, "v3_tll_256pt": v3.tll_rescored})
t3["tll_shift"] = t3.v3_tll_256pt - t3.v3_tll_32pt
print(t3.to_string(float_format=lambda x: f"{x:.6g}"))

# ---- Step 4 table
sa = pd.read_csv(f"{D}/summary_adaptive.csv").set_index("dataset").loc[NAMES]
r4 = pd.DataFrame({
    "k": sa.chosen_k, "floor": sa.chosen_floor_km,
    "a_vs_theirs": sa.gain_adaptive_vs_theirs, "lo1": sa.gain_adaptive_vs_theirs_lo, "hi1": sa.gain_adaptive_vs_theirs_hi,
    "tll1": sa.adaptive_tll - sa.theirs_tll, "sll1": sa.adaptive_sll - sa.theirs_sll,
    "a_vs_free": sa.gain_adaptive_vs_free, "lo2": sa.gain_adaptive_vs_free_lo, "hi2": sa.gain_adaptive_vs_free_hi,
    "tll2": sa.adaptive_tll - sa.free_tll, "sll2": sa.adaptive_sll - sa.free_sll,
    "v3_vs_a": sa.gain_v3frozen_vs_adaptive, "lo3": sa.gain_v3frozen_vs_adaptive_lo, "hi3": sa.gain_v3frozen_vs_adaptive_hi,
    "tll3": sa.v3frozen_tll - sa.adaptive_tll, "sll3": sa.v3frozen_sll - sa.adaptive_sll})
print("\nSTEP 4 (nats per test quake)"); print(r4.round(3).to_string())
print("check parts sum:", np.allclose(r4.tll3 + r4.sll3, r4.v3_vs_a), np.allclose(r4.tll1 + r4.sll1, r4.a_vs_theirs))

# ---- Step 5 tables
gb = pd.read_csv(f"{D}/gain_breakdown.csv")
print("\nSTEP 5: rows", gb.shape, "catalogs", gb.dataset.nunique(), "strongest:", gb.groupby("dataset").strongest_etas.first().to_dict())
out = []
early = ["<1 h", "1 h-1 d"]
for n in NAMES:
    g = gb[gb.dataset == n]
    tb = g[g.breakdown == "days_since_M>=mc+2_within_20km"].set_index("bin")
    db = g[g.breakdown == "km_to_nearest_earlier_quake"].set_index("bin")
    tp = g[g.breakdown == "temporal_spatial_parts"].set_index("bin").gain_per_test_quake
    late = [b for b in tb.index if b not in early]
    out.append(dict(dataset=n, gain=tp["total"], tll=tp["tll"], sll=tp["sll"],
                    q1d=tb.loc[early].share_quakes.sum(), g1d=tb.loc[early].share_of_gain.sum(),
                    gpq_in1d=tb.loc[early].gain_nats.sum() / tb.loc[early].n_quakes.sum(),
                    gpq_after1d=tb.loc[late].gain_nats.sum() / tb.loc[late].n_quakes.sum(),
                    q1h=tb.loc["<1 h"].share_quakes, g1h=tb.loc["<1 h"].share_of_gain,
                    h1_obs=tb.loc["<1 h"].n_quakes, h1_etas=tb.loc["<1 h"].expected_etas, h1_v3=tb.loc["<1 h"].expected_v3,
                    d1_obs=tb.loc[early].n_quakes.sum(), d1_etas=tb.loc[early].expected_etas.sum(), d1_v3=tb.loc[early].expected_v3.sum(),
                    q05=db.loc["<0.5 km"].share_quakes, g05=db.loc["<0.5 km"].share_of_gain,
                    q_gt2=db.loc[["2-5 km", "5-10 km", ">10 km"]].share_quakes.sum(), g_gt2=db.loc[["2-5 km", "5-10 km", ">10 km"]].share_of_gain.sum(),
                    q_gt5=db.loc[["5-10 km", ">10 km"]].share_quakes.sum(), g_gt5=db.loc[["5-10 km", ">10 km"]].share_of_gain.sum(),
                    n_obs=tb.n_quakes.sum(), n_etas=tb.expected_etas.sum(), n_v3=tb.expected_v3.sum()))
t5 = pd.DataFrame(out).set_index("dataset")
print(t5.round(3).to_string())
print("\ntop-5 permutation importance (validation, drop in val gain):")
for n in NAMES:
    imp = gb[(gb.dataset == n) & (gb.breakdown == "permutation_importance_validation")]
    print(f"  {n}: " + ", ".join(f"{b.split(':', 1)[1]} {v:+.3f}" for b, v in zip(imp.bin, imp.gain_per_test_quake)))
print("\ntime bins, share of gain by catalog:")
print(gb[gb.breakdown == "days_since_M>=mc+2_within_20km"].pivot(index="bin", columns="dataset", values="share_of_gain")[NAMES].round(3).to_string())
print("\ndistance bins, share of gain / share of quakes:")
dd = gb[gb.breakdown == "km_to_nearest_earlier_quake"]
print(dd.pivot(index="bin", columns="dataset", values="share_of_gain")[NAMES].round(3).to_string())
print(dd.pivot(index="bin", columns="dataset", values="share_quakes")[NAMES].round(3).to_string())

# ---- Frozen files unchanged?
bad, nfiles = [], 0
for line in open("results/npp_frozen_hashes.txt"):
    m = re.match(r"^([0-9a-f]{64})\s+(\S.*)$", line.strip())
    if m:
        nfiles += 1
        if hashlib.sha256(open(m.group(2), "rb").read()).hexdigest() != m.group(1):
            bad.append(m.group(2))
print(f"\nfrozen files re-hashed after all runs: {nfiles}, changed: {bad}")

# ---- Hashes of the round-3 new (unfrozen) code, for the record
newf = ["rescore_frozen.py", "adapt.c", "libadapt.so", "adaptive.py", "run_adaptive.py", "breakdown.py"]
with open(f"{D}/round3_new_code_hashes.txt", "w") as f:
    f.write("# Round-3 new code (not frozen) behind steps 3-5 (results_frozen_*, summary_adaptive.csv, gain_breakdown.csv),\n"
            "# hashed after all three runs finished; none of these files was edited while the runs were going.\n# sha256  path\n")
    for x in newf:
        p = f"forecast_v4/npp/{x}"
        f.write(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {p}\n")
print(open(f"{D}/round3_new_code_hashes.txt").read())

# %% [388] 2026-12-12 00:16 UTC | Compute headline ranges for the reply from saved outputs
import os, json, glob
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
W = os.environ["QUAKE_WORKDIR"]
D = f"{W}/.cache/forecast_v4/npp_bench"
NAMES = ["ComCat_25", "SCEDC_20", "SCEDC_25", "SCEDC_30", "WHITE_06", "SanJac_10", "SaltonSea_10"]
for f in ["summary_adaptive.csv", "gain_breakdown.csv", "round3_new_code_hashes.txt"] + [f"results_frozen_{n}.csv" for n in NAMES]:
    assert os.path.exists(f"{D}/{f}"), f
print("all deliverables present")

gb = pd.read_csv(f"{D}/gain_breakdown.csv")
early = ["<1 h", "1 h-1 d"]
rows = []
for n in NAMES:
    tb = gb[(gb.dataset == n) & (gb.breakdown == "days_since_M>=mc+2_within_20km")].set_index("bin")
    tot = gb[(gb.dataset == n) & (gb.breakdown == "temporal_spatial_parts") & (gb.bin == "total")].gain_per_test_quake.iloc[0]
    tll = gb[(gb.dataset == n) & (gb.breakdown == "temporal_spatial_parts") & (gb.bin == "tll")].gain_per_test_quake.iloc[0]
    e = tb.loc[early]
    rows.append(dict(dataset=n, gain=tot, gain_outside_day1=tot * (1 - e.share_of_gain.sum()),
                     day1_obs_over_etas=e.n_quakes.sum() / e.expected_etas.sum(), day1_obs_over_v3=e.n_quakes.sum() / e.expected_v3.sum(),
                     etas_count_err=tb.expected_etas.sum() / tb.n_quakes.sum() - 1, v3_count_err=tb.expected_v3.sum() / tb.n_quakes.sum() - 1,
                     tll_share=tll / tot))
r = pd.DataFrame(rows).set_index("dataset")
print(r.round(4).to_string())
print("ranges: outside day 1 %.3f-%.3f | obs/ETAS day 1 %.2f-%.2f | tll share %.2f-%.2f" % (
    r.gain_outside_day1.min(), r.gain_outside_day1.max(), r.day1_obs_over_etas.min(), r.day1_obs_over_etas.max(), r.tll_share.min(), r.tll_share.max()))

sa = pd.read_csv(f"{D}/summary_adaptive.csv").set_index("dataset")
print("SaltonSea adaptive_vs_theirs CI hi exact:", repr(sa.loc["SaltonSea_10", "gain_adaptive_vs_theirs_hi"]),
      "| adaptive_vs_free:", sa.loc["SaltonSea_10", ["gain_adaptive_vs_free", "gain_adaptive_vs_free_lo", "gain_adaptive_vs_free_hi"]].round(4).tolist())

# validation gain from the 0.5 km floor extension where it was chosen
for n in ["SCEDC_20", "SCEDC_25", "SaltonSea_10"]:
    info = json.load(open(f"{D}/info_adaptive_{n}.json"))
    print(n, "info keys:", list(info)[:12])
    grid = info.get("grid") or info.get("val_grid") or info.get("validation")
    print("  grid:", grid)

# %% [389] 2026-12-12 00:16 UTC | Figure: v3's gain over three ETAS versions on the 7 benchmark catalogs, with the null test
# (helper-library setup for figure styling and paper lookups omitted)

import numpy as np, pandas as pd, matplotlib.pyplot as plt
from PIL import Image

apply_figure_style(sizes=(9, 8, 7))

B = "<workdir>/.cache/forecast_v4/npp_bench/"
s0 = pd.read_csv(B + "summary.csv").set_index("dataset")
s1 = pd.read_csv(B + "summary_freebg.csv").set_index("dataset")
s2 = pd.read_csv(B + "summary_adaptive.csv").set_index("dataset")
nul = pd.read_csv("audit/null/null_test.csv")

order = ["ComCat_25", "SCEDC_20", "SCEDC_25", "SCEDC_30", "WHITE_06", "SanJac_10", "SaltonSea_10"]
lab = {"ComCat_25": "ComCat, M2.5", "SCEDC_20": "SCEDC, M2.0", "SCEDC_25": "SCEDC, M2.5",
       "SCEDC_30": "SCEDC, M3.0", "WHITE_06": "White, M0.6", "SanJac_10": "San Jacinto, M1.0",
       "SaltonSea_10": "Salton Sea, M1.0"}
series = [
    ("vs benchmark ETAS (uniform background)", s0, "gain_vs_ETAS_region", "gain_lo", "gain_hi", plt.cm.Blues(0.45), -0.24),
    ("vs ETAS with a fixed-width background map", s1, "gain_v3frozen_vs_free", "gain_v3frozen_vs_free_lo", "gain_v3frozen_vs_free_hi", plt.cm.Blues(0.70), 0.0),
    ("vs ETAS with an adaptive background map", s2, "gain_v3frozen_vs_adaptive", "gain_v3frozen_vs_adaptive_lo", "gain_v3frozen_vs_adaptive_hi", plt.cm.Blues(0.97), 0.24),
]

# values that go on the figure
tab = pd.DataFrame({name.split("vs ")[1][:22]: df.loc[order, g].round(3) for name, df, g, *_ in series})
tab["lowest lower bound"] = np.min([df.loc[order, lo] for _, df, _, lo, *_ in series], axis=0).round(3)
tab["null runs"] = [", ".join(f"{v:.3f}" for v in nul.loc[nul.catalog == d, "gain_per_quake"]) for d in order]
tab["n test"] = s0.loc[order, "n_test"].astype(int)
print(tab.to_string())

fig, ax = plt.subplots(figsize=(3.5, 4.2))
ax.axvline(0, color="0.6", lw=0.8, zorder=0)
for name, df, g, lo, hi, col, dy in series:
    y = np.arange(len(order)) + dy
    x = df.loc[order, g].to_numpy(); l = df.loc[order, lo].to_numpy(); h = df.loc[order, hi].to_numpy()
    ax.errorbar(x, y, xerr=[x - l, h - x], fmt="o", ms=4, color=col, mec=col, ecolor=col,
                elinewidth=1.2, capsize=0, label=name, zorder=3)
for i, d in enumerate(order):
    v = nul.loc[nul.catalog == d, "gain_per_quake"].to_numpy()
    ax.plot(v, np.full(len(v), float(i)), "o", ms=4, mfc="none", mec="0.4", mew=0.9, zorder=2,
            label="null test: v3 on catalogs simulated from ETAS" if i == 0 else None)
ax.set_yticks(range(len(order)), [lab[d] for d in order])
ax.invert_yaxis()
ax.set_xlim(-0.06, 0.70)
ax.set_xlabel("Gain of v3 (log-likelihood per test quake)")
ax.set_title("v3 beats every ETAS version on all 7 catalogs", loc="left", pad=62)
ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), handletextpad=0.3, borderaxespad=0.2,
          labelspacing=0.35, handlelength=1.2)
goodness_arrow(ax, text="v3 better", loc="lower right", axis="x")

# Methods:
# 1. For each of the 7 EarthquakeNPP catalogs, the test-window log-likelihood per quake (temporal plus spatial, integrated over the benchmark region) was computed for the frozen v3 method and for three ETAS versions.
# 2. The three ETAS versions: the benchmark's own fitted ETAS (uniform background); ETAS refit with a fixed-width smoothed background map (width chosen on validation); ETAS refit with an adaptive background map (k-th-neighbour widths, k and floor chosen on validation).
# 3. Points are v3's gain over each ETAS version; bars are 95% intervals from a 30-day block bootstrap (2,000 resamples).
# 4. Grey open circles: the same frozen recipe run end to end on catalogs simulated from each fitted ETAS (15 runs), where the true gain is zero.
# 5. Every test window was scored once, from code frozen by checksum.
fig.savefig("npp_gains.png")

scratch = pathlib.Path(os.environ.get("QUAKE_WORKDIR", ".")).absolute() / ".cache"
scratch.mkdir(parents=True, exist_ok=True)
final_w, min_pt = 3.5, 7
found = render_check(fig, final_width_in=final_w, min_pt=min_pt)
findings = {k: v for k, v in found.items() if v}
saved_dpi = round(Image.open("npp_gains.png").info.get("dpi", (0,))[0], 1) or 400
saved_w = round(Image.open("npp_gains.png").size[0] / saved_dpi, 2)
print(f"layout check: {saved_w} in wide (target {final_w} in);",
      f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")):
    stale.unlink(missing_ok=True)
im = Image.open("npp_gains.png"); w = round(final_w * 100)
im.resize((w, round(im.height * w / im.width))).save(scratch / "whole.png")
for letter, box in panel_crops(fig, dpi=saved_dpi).items():
    Image.open("npp_gains.png").crop(box).save(scratch / f"crop_{letter}.png")
print(f"saved in {scratch}: whole.png", *sorted(p.name for p in scratch.glob("crop_*.png")))
plt.close(fig)

# %% [390] 2026-12-12 00:17 UTC | Redraw the gain figure so it fits one column at full type size
# (helper-library setup for figure styling and paper lookups omitted)

import numpy as np, pandas as pd, matplotlib.pyplot as plt
from PIL import Image

apply_figure_style(sizes=(9, 8, 7))

B = "<workdir>/.cache/forecast_v4/npp_bench/"
s0 = pd.read_csv(B + "summary.csv").set_index("dataset")
s1 = pd.read_csv(B + "summary_freebg.csv").set_index("dataset")
s2 = pd.read_csv(B + "summary_adaptive.csv").set_index("dataset")
nul = pd.read_csv("audit/null/null_test.csv")

order = ["ComCat_25", "SCEDC_20", "SCEDC_25", "SCEDC_30", "WHITE_06", "SanJac_10", "SaltonSea_10"]
lab = {"ComCat_25": "ComCat, M2.5", "SCEDC_20": "SCEDC, M2.0", "SCEDC_25": "SCEDC, M2.5",
       "SCEDC_30": "SCEDC, M3.0", "WHITE_06": "White, M0.6", "SanJac_10": "San Jacinto, M1.0",
       "SaltonSea_10": "Salton Sea, M1.0"}
series = [
    ("vs benchmark ETAS", s0, "gain_vs_ETAS_region", "gain_lo", "gain_hi", plt.cm.Blues(0.45), -0.24),
    ("vs ETAS + fixed-width map", s1, "gain_v3frozen_vs_free", "gain_v3frozen_vs_free_lo", "gain_v3frozen_vs_free_hi", plt.cm.Blues(0.70), 0.0),
    ("vs ETAS + adaptive map", s2, "gain_v3frozen_vs_adaptive", "gain_v3frozen_vs_adaptive_lo", "gain_v3frozen_vs_adaptive_hi", plt.cm.Blues(0.97), 0.24),
]

fig, ax = plt.subplots(figsize=(3.5, 4.3))
ax.axvline(0, color="0.6", lw=0.8, zorder=0)
for name, df, g, lo, hi, col, dy in series:
    y = np.arange(len(order)) + dy
    x = df.loc[order, g].to_numpy(); l = df.loc[order, lo].to_numpy(); h = df.loc[order, hi].to_numpy()
    ax.errorbar(x, y, xerr=[x - l, h - x], fmt="o", ms=4, color=col, mec=col, ecolor=col,
                elinewidth=1.2, capsize=0, label=name, zorder=3)
for i, d in enumerate(order):
    v = nul.loc[nul.catalog == d, "gain_per_quake"].to_numpy()
    ax.plot(v, np.full(len(v), float(i)), "o", ms=4, mfc="none", mec="0.4", mew=0.9, zorder=2,
            label="null test (ETAS-simulated catalogs)" if i == 0 else None)
ax.set_yticks(range(len(order)), [lab[d] for d in order])
ax.invert_yaxis()
ax.set_xlim(-0.06, 0.70)
ax.set_xlabel("Gain of v3 (log-likelihood per test quake)")
ax.set_title("v3 beats all three ETAS versions\non all 7 catalogs", loc="left", pad=60)
ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), handletextpad=0.3, borderaxespad=0.2,
          labelspacing=0.35, handlelength=1.2)
goodness_arrow(ax, text="v3 better", loc="lower right", axis="x")

# Methods:
# 1. For each of the 7 EarthquakeNPP catalogs, the test-window log-likelihood per quake (temporal plus spatial, integrated over the benchmark region) was computed for the frozen v3 method and for three ETAS versions.
# 2. The three ETAS versions: the benchmark's own fitted ETAS (uniform background); ETAS refit with a fixed-width smoothed background map (width chosen on validation); ETAS refit with an adaptive background map (k-th-neighbour widths, k and floor chosen on validation).
# 3. Points are v3's gain over each ETAS version; bars are 95% intervals from a 30-day block bootstrap (2,000 resamples).
# 4. Grey open circles: the same frozen recipe run end to end on catalogs simulated from each fitted ETAS (15 runs), where the true gain is zero.
# 5. Every test window was scored once, from code frozen by checksum.
fig.savefig("npp_gains.png")

scratch = pathlib.Path(os.environ.get("QUAKE_WORKDIR", ".")).absolute() / ".cache"
scratch.mkdir(parents=True, exist_ok=True)
final_w, min_pt = 3.5, 7
found = render_check(fig, final_width_in=final_w, min_pt=min_pt)
findings = {k: v for k, v in found.items() if v}
saved_dpi = round(Image.open("npp_gains.png").info.get("dpi", (0,))[0], 1) or 400
saved_w = round(Image.open("npp_gains.png").size[0] / saved_dpi, 2)
print(f"layout check: {saved_w} in wide (target {final_w} in);",
      f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")):
    stale.unlink(missing_ok=True)
im = Image.open("npp_gains.png"); w = round(final_w * 100)
im.resize((w, round(im.height * w / im.width))).save(scratch / "whole.png")
for letter, box in panel_crops(fig, dpi=saved_dpi).items():
    Image.open("npp_gains.png").crop(box).save(scratch / f"crop_{letter}.png")
print(f"saved in {scratch}: whole.png", *sorted(p.name for p in scratch.glob("crop_*.png")))
plt.close(fig)

# %% [391] 2026-12-12 00:17 UTC | Redraw the gain figure narrower so the saved file is one column wide
# (helper-library setup for figure styling and paper lookups omitted)

import numpy as np, pandas as pd, matplotlib.pyplot as plt
from PIL import Image

apply_figure_style(sizes=(9, 8, 7))

B = "<workdir>/.cache/forecast_v4/npp_bench/"
s0 = pd.read_csv(B + "summary.csv").set_index("dataset")
s1 = pd.read_csv(B + "summary_freebg.csv").set_index("dataset")
s2 = pd.read_csv(B + "summary_adaptive.csv").set_index("dataset")
nul = pd.read_csv("audit/null/null_test.csv")

order = ["ComCat_25", "SCEDC_20", "SCEDC_25", "SCEDC_30", "WHITE_06", "SanJac_10", "SaltonSea_10"]
lab = {"ComCat_25": "ComCat, M2.5", "SCEDC_20": "SCEDC, M2.0", "SCEDC_25": "SCEDC, M2.5",
       "SCEDC_30": "SCEDC, M3.0", "WHITE_06": "White, M0.6", "SanJac_10": "San Jacinto, M1.0",
       "SaltonSea_10": "Salton Sea, M1.0"}
series = [
    ("vs benchmark ETAS", s0, "gain_vs_ETAS_region", "gain_lo", "gain_hi", plt.cm.Blues(0.45), -0.24),
    ("vs ETAS + fixed-width map", s1, "gain_v3frozen_vs_free", "gain_v3frozen_vs_free_lo", "gain_v3frozen_vs_free_hi", plt.cm.Blues(0.70), 0.0),
    ("vs ETAS + adaptive map", s2, "gain_v3frozen_vs_adaptive", "gain_v3frozen_vs_adaptive_lo", "gain_v3frozen_vs_adaptive_hi", plt.cm.Blues(0.97), 0.24),
]

fig, ax = plt.subplots(figsize=(3.08, 4.3))
ax.axvline(0, color="0.6", lw=0.8, zorder=0)
for name, df, g, lo, hi, col, dy in series:
    y = np.arange(len(order)) + dy
    x = df.loc[order, g].to_numpy(); l = df.loc[order, lo].to_numpy(); h = df.loc[order, hi].to_numpy()
    ax.errorbar(x, y, xerr=[x - l, h - x], fmt="o", ms=4, color=col, mec=col, ecolor=col,
                elinewidth=1.2, capsize=0, label=name, zorder=3)
for i, d in enumerate(order):
    v = nul.loc[nul.catalog == d, "gain_per_quake"].to_numpy()
    ax.plot(v, np.full(len(v), float(i)), "o", ms=4, mfc="none", mec="0.4", mew=0.9, zorder=2,
            label="null test (ETAS-simulated catalogs)" if i == 0 else None)
ax.set_yticks(range(len(order)), [lab[d] for d in order])
ax.invert_yaxis()
ax.set_xlim(-0.06, 0.70)
ax.set_xticks([0, 0.2, 0.4, 0.6])
ax.set_xlabel("Gain of v3 (log-likelihood per test quake)")
ax.set_title("v3 beats all three ETAS versions\non all 7 catalogs", loc="left", pad=60)
ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), handletextpad=0.3, borderaxespad=0.2,
          labelspacing=0.35, handlelength=1.2)
goodness_arrow(ax, text="v3 better", loc="lower right", axis="x")

# Methods:
# 1. For each of the 7 EarthquakeNPP catalogs, the test-window log-likelihood per quake (temporal plus spatial, integrated over the benchmark region) was computed for the frozen v3 method and for three ETAS versions.
# 2. The three ETAS versions: the benchmark's own fitted ETAS (uniform background); ETAS refit with a fixed-width smoothed background map (width chosen on validation); ETAS refit with an adaptive background map (k-th-neighbour widths, k and floor chosen on validation).
# 3. Points are v3's gain over each ETAS version; bars are 95% intervals from a 30-day block bootstrap (2,000 resamples).
# 4. Grey open circles: the same frozen recipe run end to end on catalogs simulated from each fitted ETAS (15 runs), where the true gain is zero.
# 5. Every test window was scored once, from code frozen by checksum.
fig.savefig("npp_gains.png")

scratch = pathlib.Path(os.environ.get("QUAKE_WORKDIR", ".")).absolute() / ".cache"
scratch.mkdir(parents=True, exist_ok=True)
final_w, min_pt = 3.5, 7
found = render_check(fig, final_width_in=final_w, min_pt=min_pt)
findings = {k: v for k, v in found.items() if v}
saved_dpi = round(Image.open("npp_gains.png").info.get("dpi", (0,))[0], 1) or 400
saved_w = round(Image.open("npp_gains.png").size[0] / saved_dpi, 2)
print(f"layout check: {saved_w} in wide (target {final_w} in);",
      f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")):
    stale.unlink(missing_ok=True)
im = Image.open("npp_gains.png"); w = round(final_w * 100)
im.resize((w, round(im.height * w / im.width))).save(scratch / "whole.png")
for letter, box in panel_crops(fig, dpi=saved_dpi).items():
    Image.open("npp_gains.png").crop(box).save(scratch / f"crop_{letter}.png")
print(f"saved in {scratch}: whole.png", *sorted(p.name for p in scratch.glob("crop_*.png")))
plt.close(fig)

# %% [392] 2026-12-12 00:18 UTC | Format the two reply tables from the saved results
import os
import numpy as np, pandas as pd
W = os.environ["QUAKE_WORKDIR"]
D = f"{W}/.cache/forecast_v4/npp_bench"
NAMES = ["ComCat_25", "SCEDC_20", "SCEDC_25", "SCEDC_30", "WHITE_06", "SanJac_10", "SaltonSea_10"]
sa = pd.read_csv(f"{D}/summary_adaptive.csv").set_index("dataset").loc[NAMES]
gb = pd.read_csv(f"{D}/gain_breakdown.csv")

def ci(g, lo, hi, d=2):
    return f"{g:+.{d}f} [{lo:.{d}f},{hi:.{d}f}]"

lines4 = ["| | k/floor km | adaptive vs theirs | adaptive vs free | v3 vs adaptive | v3 tll/sll |", "|---|---|---|---|---|---|"]
for n, r in sa.iterrows():
    d2 = 3 if r.gain_adaptive_vs_free_lo < 0 else 2
    lines4.append(f"| {n} | {int(r.chosen_k)}/{r.chosen_floor_km:g} | "
                  f"{ci(r.gain_adaptive_vs_theirs, r.gain_adaptive_vs_theirs_lo, r.gain_adaptive_vs_theirs_hi)} | "
                  f"{ci(r.gain_adaptive_vs_free, r.gain_adaptive_vs_free_lo, r.gain_adaptive_vs_free_hi, d2)} | "
                  f"{ci(r.gain_v3frozen_vs_adaptive, r.gain_v3frozen_vs_adaptive_lo, r.gain_v3frozen_vs_adaptive_hi)} | "
                  f"{r.v3frozen_tll - r.adaptive_tll:.2f}/{r.v3frozen_sll - r.adaptive_sll:.2f} |")
print("\n".join(lines4))

early = ["<1 h", "1 h-1 d"]
lines5 = ["| | day 1 after M>=mc+2 within 20 km: quakes/gain | day-1 count obs/ETAS/v3 | gain left without day 1 | <0.5 km from prior quake: quakes/gain |", "|---|---|---|---|---|"]
outside = []
for n in NAMES:
    g = gb[gb.dataset == n]
    tb = g[g.breakdown == "days_since_M>=mc+2_within_20km"].set_index("bin")
    db = g[g.breakdown == "km_to_nearest_earlier_quake"].set_index("bin")
    tot = g[(g.breakdown == "temporal_spatial_parts") & (g.bin == "total")].gain_per_test_quake.iloc[0]
    e = tb.loc[early]
    g1d = e.share_of_gain.sum()
    outside.append(1 - g1d)
    lines5.append(f"| {n} | {e.share_quakes.sum():.0%}/{g1d:.0%} | {e.n_quakes.sum():.0f}/{e.expected_etas.sum():.0f}/{e.expected_v3.sum():.0f} | "
                  f"{tot * (1 - g1d):.2f} | {db.loc['<0.5 km'].share_quakes:.0%}/{db.loc['<0.5 km'].share_of_gain:.0%} |")
print("\n".join(lines5))
print("share of gain outside day 1: %.1f%% to %.1f%%" % (100 * min(outside), 100 * max(outside)))

# %% [393] 2026-12-12 00:18 UTC | Check the DOIs and arXiv records of the papers the report cites
# (helper-library setup for figure styling and paper lookups omitted)

res = verify_dois(["10.1029/2025EF007342", "10.1029/2025EF007318", "10.1785/gssrl.78.1.78"])
for d, r in res.items():
    print(d, r.get("ok"), "|", r.get("title"), "|", (r.get("authors") or [])[:3], r.get("year"), r.get("journal"), "| retracted:", r.get("retracted"), "| notices:", r.get("other_notices"), "| err:", r.get("error"))
ax = arxiv_papers(ids=["2410.08226", "2607.24109"])
for p in ax["papers"]:
    print(p["id"], "|", p["title"], "|", p["authors"][:3], p["published"][:10], "| ref:", p.get("journal_ref"), "| doi:", p.get("doi"), "| comment:", (p.get("comment") or "")[:120])

# %% [394] 2026-12-12 00:19 UTC | Write the updated EarthquakeNPP report from the result files
import pandas as pd, numpy as np
B = "<workdir>/.cache/forecast_v4/npp_bench/"
s0 = pd.read_csv(B + "summary.csv").set_index("dataset")
s2 = pd.read_csv(B + "summary_adaptive.csv").set_index("dataset")
order = ["ComCat_25", "SCEDC_20", "SCEDC_25", "SCEDC_30", "WHITE_06", "SanJac_10", "SaltonSea_10"]
name = {"ComCat_25": "ComCat, Mc 2.5", "SCEDC_20": "SCEDC, Mc 2.0", "SCEDC_25": "SCEDC, Mc 2.5",
        "SCEDC_30": "SCEDC, Mc 3.0", "WHITE_06": "White, Mc 0.6", "SanJac_10": "QTM San Jacinto, Mc 1.0",
        "SaltonSea_10": "QTM Salton Sea, Mc 1.0"}
f3 = lambda v: f"{v:.3f}".replace("-", "-")
g = lambda v, lo, hi: f"+{v:.3f} ({lo:.3f} to {hi:.3f})"
rows = []
for d in order:
    a, b = s0.loc[d], s2.loc[d]
    rows.append(f"| {name[d]} | {int(a.n_test):,} | {a.ETAS_theirs_total:.3f} | {b.adaptive_total:.3f} | {a.v3_total:.3f} | "
                f"{g(a.gain_vs_ETAS_region, a.gain_lo, a.gain_hi)} | "
                f"{g(b.gain_v3frozen_vs_adaptive, b.gain_v3frozen_vs_adaptive_lo, b.gain_v3frozen_vs_adaptive_hi)} |")
table = "\n".join(rows)
print(table)

report = f"""# v3's method on the EarthquakeNPP benchmark

EarthquakeNPP ([Stockman, Lawson and Werner 2026](https://arxiv.org/abs/2410.08226), TMLR) scores forecasts of every quake
above the magnitude cutoff on 7 California catalogs, with fixed train, validation and test windows. In the published results
the benchmark's ETAS beats all five neural point processes tested. We put v3's learned correction on top of the benchmark's
own fitted ETAS, made every choice on the validation windows, and scored each test window once with the benchmark's metric.
We then built two stronger ETAS baselines, had the pipeline audited independently, ran a null test and re-scored everything
from checksum-locked code.

## Result

Test log-likelihood per quake (temporal plus spatial; higher is better). Gains are v3 minus each ETAS, integrated over the
benchmark region, with 95% intervals from a 30-day block bootstrap (2,000 resamples). The strongest ETAS is ETAS refit with
an adaptive background map (below); it is the best ETAS on every catalog.

| Catalog | Test quakes | Benchmark ETAS | Strongest ETAS | v3 | Gain over benchmark ETAS | Gain over strongest ETAS |
|---|---|---|---|---|---|---|
{table}

v3 beats the benchmark's ETAS on all 7 catalogs by 0.25 to 0.60 per quake (1.29x to 1.81x), and the strongest ETAS we could
build by 0.11 to 0.50 per quake (1.11x to 1.66x), with every interval above zero.

![v3's gain over three ETAS versions on the 7 catalogs](npp_gains.png)

Figure. v3's gain in log-likelihood per test quake over three ETAS versions: the benchmark's fitted ETAS (uniform
background), ETAS with a fixed-width background map, and ETAS with an adaptive background map. Bars are 95% intervals
(30-day block bootstrap, 2,000 resamples). Grey circles are the same frozen recipe run on catalogs simulated from each
fitted ETAS (15 runs), where the true gain is zero. Test quakes per catalog: 2,063 to 24,080.

## Stronger ETAS baselines

- **Fixed-width map.** ETAS refit with a Gaussian-smoothed background map whose weights come from the fit. The map width
  was chosen on validation (5 km on ComCat and SCEDC; 0.5 km, the end of the grid, on White, San Jacinto and Salton Sea).
  It gains -0.001 to +0.142 per quake over the benchmark ETAS. v3 beats it by 0.16 to 0.56.
- **Adaptive map.** Each quake's kernel width is the distance to its k-th nearest neighbour, with a floor, after
  [Helmstetter et al. 2007](https://doi.org/10.1785/gssrl.78.1.78). k (2 to 20) and the floor (0.05 to 0.5 km) were chosen on
  validation. It gains +0.09 to +0.18 over the benchmark ETAS and beats the fixed-width map on all 7. v3 beats it by 0.11 to
  0.50.

The background map explains part of v3's margin over the benchmark ETAS (about a third to a half on most catalogs), but
not most of it.

## How it was checked

- **Reproduction.** Our scorer reproduces the benchmark's published ETAS scores on all 7 catalogs to 5 decimals.
- **Independent audit.** A separate agent re-read the pipeline from scratch and found no leak or scoring error that moves
  any total by 0.01 per quake or more:
  - every feature uses only earlier quakes, and the scored quake's own magnitude is never used;
  - every choice was made on validation, and each test window was scored once;
  - an independent loader gives the same test quakes, region, cutoffs and windows;
  - 4x more control points move the totals by about 0.001;
  - there is at most one exact duplicate per catalog;
  - v3 is ahead of the benchmark ETAS in 90% to 100% of 30-day blocks, and dropping each catalog's 3 best blocks still
    leaves +0.25 to +0.58.
- **Null test.** On catalogs simulated from each fitted ETAS (ETAS refit on the simulated data, frozen recipe run end to
  end, test scored once; 15 runs), v3 gains 0.000 to 0.010 per quake, against 0.25 to 0.60 on the real catalogs. It never
  beats the true model that generated the data (v3 minus truth: -0.003 to -0.023).
- **Locked code.** Checksums of every file the pipeline uses are in npp_frozen_hashes.txt. All 7 catalogs were re-scored
  from the locked code: every total matches to 1e-11, with the same validation choices.
- **Monte Carlo error** of the totals: 0.004 to 0.014 per quake.

## Where v3's edge over the strongest ETAS comes from

- **Both timing and location.** The temporal part improves by 0.025 to 0.174 per quake, the spatial part by 0.082 to
  0.397.
- **Not mainly missing small quakes after big ones.** Quakes within a day of a nearby large quake (2 magnitude units above
  the cutoff, within 20 km) carry 22% to 40% of the edge, while being 10% to 38% of the quakes. The edge is concentrated
  there only on San Jacinto and White. On 5 of 7 catalogs most of the edge comes from quakes more than a week from any such
  quake.
- **What the trees use most** (permutation importance on validation):
  - the share of ETAS's rate at that point that is background;
  - ETAS's own rate;
  - the count of nearby quakes in the last 30 days;
  - the 10-year rate within 1 to 2 km;
  - location.

  In words: ETAS splits activity between background and aftershocks imperfectly, and spots that have been active for years
  at the 1 to 2 km scale, or in the last month, stay more active than ETAS expects.

## What was set on validation only

- Feature scales (1 to 10 km radii, 1-hour and 6-hour windows for small California quakes) were fixed before looking at
  validation; validation confirmed them on all 7 catalogs (+0.04 to +0.08 per quake).
- Location features won on validation in all 7. Tree size: largest tried on ComCat and SCEDC Mc 2.0 and 2.5, medium
  elsewhere. The smoothed map got zero weight everywhere.

## Related work

- In the benchmark paper, none of the five neural point processes beat ETAS
  ([Stockman, Lawson and Werner 2026](https://arxiv.org/abs/2410.08226)).
- Later 2026 papers report partial results:
  - neural renewal-process models comparable to ETAS ([Zhan et al. 2026](https://doi.org/10.1029/2025EF007342) (not read
    in full));
  - DeepSTPP below ETAS overall, ahead only on timing at low cutoffs
    ([Tian et al. 2026](https://doi.org/10.1029/2025EF007318) (not read in full));
  - a diffusion model slightly ahead of tuned ETAS on San Jacinto and Salton Sea, in a different, horizon-based score
    ([Zhu 2026](https://arxiv.org/abs/2607.24109)).

  We found no earlier report of a method beating ETAS on the benchmark's own score on all 7 catalogs.

## Limits

- **No test on future data yet.** All results are on the benchmark's fixed test windows.
- **ETAS variants not tried:** fault-shaped (anisotropic) aftershock zones, ETAS that models short-term incompleteness,
  and ETAS with spatially varying parameters.
- **Rebuilding on the stronger base is weaker.** v3's correction rebuilt on the fixed-width-map ETAS scores 0.01 to 0.09
  below frozen v3, likely because the map is built from the same training quakes the correction learns from. The headline
  uses frozen v3, which never saw the stronger baselines.
- **What the null test does not cover.** It simulates uniform-background ETAS, with catalogs 0.5 to 0.79x real size, one
  replicate on the three large catalogs, and refits with our ETAS code rather than the ETH package. It rules out leaks and
  scoring bugs. It does not show that a still stronger ETAS could not close the gap.
- **Integration domain.** The benchmark's code integrates aftershock rates over the whole plane, while its definition uses
  the region; we used the region. This changes the gains by under 0.01.
- **Neural scores** are the published ones, not reruns.

Code: forecast_v4/npp/ (locked; checksums in npp_frozen_hashes.txt). Results:
.cache/forecast_v4/npp_bench/ (summary.csv, summary_freebg.csv, summary_adaptive.csv, results_frozen_<catalog>.csv,
gain_breakdown.csv). Audit and null test: audit/.
"""
assert "—" not in report
open("earthquakenpp_benchmark_report.md", "w").write(report)
print(len(report.split()), "words written")

# %% [395] 2026-12-12 00:19 UTC | Correct the report's sentence on how much the background map explains
import pandas as pd
B = "<workdir>/.cache/forecast_v4/npp_bench/"
s0 = pd.read_csv(B + "summary.csv").set_index("dataset"); s2 = pd.read_csv(B + "summary_adaptive.csv").set_index("dataset")
share = (s2["gain_adaptive_vs_theirs_region"] / s0["gain_vs_ETAS_region"]).round(2)
print(share.to_string())
p = "earthquakenpp_benchmark_report.md"
t = open(p).read()
old = """The background map explains part of v3's margin over the benchmark ETAS (about a third to a half on most catalogs), but
not most of it."""
new = f"""The best background map accounts for {share.min():.0%} to {share.max():.0%} of v3's margin over the benchmark ETAS. It is
more than half only on SCEDC Mc 3.0 and San Jacinto, the two smallest margins over the strongest ETAS."""
assert t.count(old) == 1
open(p, "w").write(t.replace(old, new))
print(new)

# %% [396] 2026-12-12 00:19 UTC | Remove an inaccurate clause from the report
p = "earthquakenpp_benchmark_report.md"
t = open(p).read()
old = "more than half only on SCEDC Mc 3.0 and San Jacinto, the two smallest margins over the strongest ETAS."
assert t.count(old) == 1
open(p, "w").write(t.replace(old, "more than half only on SCEDC Mc 3.0 and San Jacinto."))
print("fixed")

# %% [397] 2026-12-12 00:20 UTC | Add the first-day count check and the agent's caveats to the report
p = "earthquakenpp_benchmark_report.md"
t = open(p).read()
old1 = """- **Not mainly missing small quakes after big ones.** Quakes within a day of a nearby large quake (2 magnitude units above
  the cutoff, within 20 km) carry 22% to 40% of the edge, while being 10% to 38% of the quakes. The edge is concentrated
  there only on San Jacinto and White. On 5 of 7 catalogs most of the edge comes from quakes more than a week from any such
  quake."""
new1 = """- **Not mainly missing small quakes after big ones.**
  - Quakes within a day of a nearby large quake (2 magnitude units above the cutoff, within 20 km) carry 21% to 40% of the
    edge while being 10% to 38% of the quakes, so 60% to 79% of the edge lies outside that first day. The edge is most
    concentrated there on San Jacinto and White.
  - On 5 of 7 catalogs, most of the edge comes from quakes more than a week from any such quake.
  - Within the first day, real counts are 1.4 to 2.2 times what the strongest ETAS expects, and v3 raises its rates. Missed
    detections would push the other way."""
old2 = """- **ETAS variants not tried:** fault-shaped (anisotropic) aftershock zones, ETAS that models short-term incompleteness,
  and ETAS with spatially varying parameters."""
new2 = """- **ETAS variants not tried:**
  - fault-shaped (anisotropic) aftershock zones;
  - ETAS that models short-term incompleteness, which could take part of the first-day share;
  - ETAS with spatially varying parameters.
- **The adaptive map's grid.** Its floor sat at the top of the grid (0.5 km) on three catalogs, where the last step gained
  0.005 to 0.019 on validation. That is small next to v3's smallest margin (0.107).
- **Calibration.** Part of the temporal gain is getting total counts right: over the test windows the strongest ETAS misses
  the observed total by up to 18%, v3 by up to 12%.
- **Feature importance** uses one shuffle on the train-only model, and correlated features share credit."""
old3 = """Code: forecast_v4/npp/ (locked; checksums in npp_frozen_hashes.txt)."""
new3 = """Code: forecast_v4/npp/ (locked; checksums in npp_frozen_hashes.txt, still matching after all runs; code for
the adaptive map and the breakdown in round3_new_code_hashes.txt)."""
for o, n in [(old1, new1), (old2, new2), (old3, new3)]:
    assert t.count(o) == 1, o[:40]
    t = t.replace(o, n)
assert "—" not in t
open(p, "w").write(t)
print(len(t.split()), "words")

# %% [398] 2026-12-12 00:20 UTC | Make the report's plain-words feature summary state only what the ranking shows
p = "earthquakenpp_benchmark_report.md"
t = open(p).read()
old = """  In words: ETAS splits activity between background and aftershocks imperfectly, and spots that have been active for years
  at the 1 to 2 km scale, or in the last month, stay more active than ETAS expects."""
new = """  In words: v3 adjusts ETAS most according to how much of ETAS's rate at a spot is background, and how active that spot
  has been over the last month and, at the 1 to 2 km scale, over the last 10 years. The ranking shows what v3 uses, not in
  which direction."""
assert t.count(old) == 1
open(p, "w").write(t.replace(old, new))
print("ok")
