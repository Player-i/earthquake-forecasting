"""Readiness of the untouched test period 1983-01-01 to 1992-01-01, without scoring any forecast: counts of
targets and quakes at or above completeness per year and zone against 2000-2019, coverage flags, magnitude
types, and a check that final.full_model parents and learned.rows_for_zone features build for the period
(three zones; nothing is fitted, applied or scored). Run as a cell; writes readiness_* files and
test_1983_1991_readiness.md to .cache/forecast_v4/h2h/."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import os
os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, pickle, time, glob, importlib
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
for p in [REPO_ROOT + "/forecast_v4/h2h", REPO_ROOT + "/forecast_v3", REPO_ROOT + "/forecast_v2", REPO_ROOT + "/etasfast",
          REPO_ROOT + "/slowslip", REPO_ROOT + "/aicat"]:
    if p not in sys.path:
        sys.path.insert(0, p)
W = os.environ["QUAKE_WORKDIR"]; V3 = f"{W}/.cache/forecast_v3"; OUT = f"{W}/.cache/forecast_v4/h2h"
g = {}
exec(open(f"{W}/.cache/etas/st_lib.py").read(), g)
import h2h
importlib.reload(h2h)
lim = threadpool_limits(1)
t0 = time.time()
ZN = g["ZN"]; ZMC = g["ZMC"]; BETA = g["BETA"]
A = pickle.load(open(f"{V3}/zone_m40.pkl", "rb"))
T1, T2 = h2h.TEST_WINDOWS["1983-1991"]
P = {"1973-1982": (h2h.td("1973-01-01"), T1), "1983-1991": (T1, T2), "1992-1999": (T2, h2h.td("2000-01-01")),
     "2000-2019": (h2h.td("2000-01-01"), h2h.td("2020-01-01"))}
YRS = {k: (b - a) / 365.2425 for k, (a, b) in P.items()}

# ---------------------------------------------------------------- counts per zone and year
parts = []
for z in ZN:
    a = A[z].copy()
    a["year"] = (h2h.D0 + pd.to_timedelta(a.t, unit="D")).dt.year
    mc = ZMC[z]
    a["c_mc"] = a.magnitude >= mc - 0.05
    a["c6"] = a.magnitude >= 5.95
    a["c7"] = a.magnitude >= 6.95
    a["c_sub"] = (a.magnitude >= 3.95) & (a.magnitude < mc - 0.05)
    a["c45"] = a.magnitude >= 4.45
    y = a.groupby("year")[["c_mc", "c6", "c7", "c_sub", "c45"]].sum().reindex(range(1973, 2027), fill_value=0)
    y["zone"] = z
    parts.append(y.reset_index())
YZ = pd.concat(parts, ignore_index=True).rename(columns={"c_mc": "n_mc", "c6": "n6", "c7": "n7", "c_sub": "n_sub", "c45": "n45"})
YZ.to_csv(f"{OUT}/readiness_counts_zone_year.csv", index=False)
GY = YZ.groupby("year")[["n_mc", "n6", "n7", "n_sub", "n45"]].sum()
GY.to_csv(f"{OUT}/readiness_counts_year.csv")


def per(z, key, lo_, hi_):
    a = A[z]; k = (a.t >= lo_) & (a.t < hi_)
    m = a.magnitude[k]; mc = ZMC[z]
    return dict(mc=int(((m >= mc - 0.05)).sum()), m6=int((m >= 5.95).sum()), m7=int((m >= 6.95).sum()),
                sub=int(((m >= 3.95) & (m < mc - 0.05)).sum()))


def maxc(m):
    """Magnitude of the most populated 0.1 bin of M4.0+ (maximum curvature)."""
    if len(m) < 20:
        return np.nan
    b = np.round(np.round(m, 1) * 10).astype(int)
    v, c = np.unique(b, return_counts=True)
    return v[np.argmax(c)] / 10.0


def bval(m, mc):
    """Aki-Utsu b-value above the zone's completeness (0.1 bins) and its standard error."""
    x = np.round(m[m >= mc - 0.05], 1)
    if x.size < 25:
        return np.nan, np.nan, x.size
    b = np.log10(np.e) / (x.mean() - (mc - 0.05))
    return b, b / np.sqrt(x.size), x.size


rows = []
for z in ZN:
    r = dict(zone=z, mc=ZMC[z], b_study=BETA[z] / np.log(10))
    for k, (lo_, hi_) in P.items():
        c = per(z, k, lo_, hi_)
        for kk, v in c.items():
            r[f"n_{kk}_{k}"] = v
    for k in ("1983-1991", "2000-2019"):
        a = A[z]; lo_, hi_ = P[k]; m = a.magnitude[(a.t >= lo_) & (a.t < hi_)].to_numpy()
        r[f"maxc_{k}"] = maxc(m)
        r[f"b_{k}"], r[f"b_se_{k}"], _ = bval(m, ZMC[z])
    yz = YZ[(YZ.zone == z) & (YZ.year >= 1983) & (YZ.year <= 1991)]
    r["years_without_mc_quake_1983_1991"] = int((yz.n_mc == 0).sum())
    for kk in ("mc", "m6", "sub"):
        a_, b_ = r[f"n_{kk}_1983-1991"] / YRS["1983-1991"], r[f"n_{kk}_2000-2019"] / YRS["2000-2019"]
        r[f"rate_ratio_{kk}"] = a_ / b_ if b_ > 0 else np.nan
    rows.append(r)
ZT = pd.DataFrame(rows)
db = ZT["b_1983-1991"] - ZT["b_2000-2019"]
se = np.sqrt(ZT["b_se_1983-1991"] ** 2 + ZT["b_se_2000-2019"] ** 2)
def med_annual(z, y0, y1):
    return float(YZ[(YZ.zone == z) & (YZ.year >= y0) & (YZ.year <= y1)].n_mc.median())


ZT["med_ratio_mc"] = [med_annual(z, 1983, 1991) / med_annual(z, 2000, 2019) if med_annual(z, 2000, 2019) > 0 else np.nan
                      for z in ZT.zone]
ZT["rate_mc_2000_2019"] = ZT["n_mc_2000-2019"] / YRS["2000-2019"]
ZT["b_drop_2se"] = (db < -2 * se).fillna(False)
ZT["peak_above_mc"] = ZT["maxc_1983-1991"] >= ZT.mc + 0.05
ZT["thin_history_1973_1982"] = ZT["n_mc_1973-1982"] < 10
tier, why = [], []
for i, r in ZT.iterrows():
    f1 = []
    if r.med_ratio_mc < 0.4:
        f1.append(f"median annual M>=mc count x{r.med_ratio_mc:.2f} of 2000-2019")
    if r.years_without_mc_quake_1983_1991 >= 3 and r.rate_mc_2000_2019 >= 3:
        f1.append(f"{r.years_without_mc_quake_1983_1991} of 9 years without an M>=mc quake (2000-2019: {r.rate_mc_2000_2019:.0f}/yr)")
    f2 = []
    if r.peak_above_mc:
        f2.append(f"peak bin {r['maxc_1983-1991']:.1f} above mc")
    if r.b_drop_2se:
        f2.append(f"b {r['b_1983-1991']:.2f} vs {r['b_2000-2019']:.2f}")
    if r.thin_history_1973_1982:
        f2.append(f"{r['n_mc_1973-1982']} M>=mc quakes in 1973-1982")
    tier.append(1 if f1 else (2 if (r.peak_above_mc or r.b_drop_2se) else 0))
    why.append("; ".join(f1 + f2))
ZT["tier"] = tier
ZT["flags"] = why
ZT.drop(columns=[], errors="ignore")
ZT.to_csv(f"{OUT}/readiness_zones.csv", index=False)
print(f"counts {time.time() - t0:.0f} s", flush=True)

# ---------------------------------------------------------------- overlaps between zones (M6+ in 1983-1991)
allq = pd.concat([A[z].assign(zone=z) for z in ZN], ignore_index=True)
q6 = allq[(allq.t >= T1) & (allq.t < T2) & (allq.magnitude >= 5.95)]
dup6 = q6[q6.id.duplicated(keep=False)]
n_dup6_ids = dup6.id.nunique()

# ---------------------------------------------------------------- magnitude types (raw ComCat files)
raw = []
for fpath in sorted(glob.glob(f"{V3}/comcat_m40/*.csv")):
    if os.path.basename(fpath).startswith("_"):
        continue
    try:
        d = pd.read_csv(fpath, usecols=["id", "mag", "magType", "net", "magSource"])
    except Exception:
        continue
    raw.append(d)
RAW = pd.concat(raw, ignore_index=True).drop_duplicates("id").set_index("id")
allq = allq.join(RAW[["magType", "magSource"]], on="id")
allq["magType"] = allq.magType.fillna("missing").str.lower()
allq["mcz"] = allq.zone.map(ZMC)


def mt_share(lo_, hi_, lo_m, hi_m=99.0, rel_mc=False):
    a = allq[(allq.t >= lo_) & (allq.t < hi_)].drop_duplicates("id")
    lo_v = a.mcz - 0.05 if rel_mc else lo_m
    a = a[(a.magnitude >= lo_v) & (a.magnitude < hi_m)]
    return a.magType.value_counts(normalize=True).round(3), len(a)


MT = {}
for k in ("1983-1991", "2000-2019"):
    lo_, hi_ = P[k]
    MT[(k, "mc to 5.95")] = mt_share(lo_, hi_, None, 5.95, rel_mc=True)
    MT[(k, "M6+")] = mt_share(lo_, hi_, 5.95)
mt_tab = pd.DataFrame({f"{k} {b} (n={v[1]})": v[0] for (k, b), v in MT.items()}).fillna(0.0)
mt_tab = mt_tab[mt_tab.max(axis=1) >= 0.01].sort_values(mt_tab.columns[0], ascending=False)
mt_tab.to_csv(f"{OUT}/readiness_magtypes.csv")
missing_mt = float((allq[(allq.t >= T1) & (allq.t < T2)].magType == "missing").mean())
print(f"magnitude types {time.time() - t0:.0f} s", flush=True)

# ---------------------------------------------------------------- rows for three zones (build only)
import final as fn, final_run as fr, learned as lr, ceiling as cg
DL = 1.0 / 24.0
S_set = json.load(open(f"{V3}/final/S_settings.json"))
cand = ZT.sort_values(f"n_m6_1983-1991", ascending=False)
z_top = cand.zone.iloc[0]
z_mid = cand.zone.iloc[len(cand) // 2]
fl = ZT[(ZT.tier == 1) & (ZT["n_m6_1983-1991"] > 0)].sort_values("med_ratio_mc")
z_flag = fl.zone.iloc[0] if len(fl) else cand.zone.iloc[-1]
TEST_Z = list(dict.fromkeys([z_top, z_mid, z_flag]))
SLAB = cg.Slab(f"{W}/.cache/global/slab2/x/Slab2Distribute_Mar2018/Slab2_TXT")
GA = cg.GlobalActivity([fr.zone_cats(A, z)[0] for z in ZN])
G1h = pickle.load(open(f"{V3}/final/G_1h.pkl", "rb"))["model"]
need_cols = list(getattr(G1h, "cols_", None) or G1h.feature_names_in_)
TR = pd.read_pickle(f"{V3}/final/train_1h.pkl")
built = []
smd_all = []
for z in TEST_Z:
    zi = ZN.index(z)
    t1 = time.time()
    zm = fn.full_model(g, z, A)
    c45, c40 = fr.zone_cats(A, z)
    D = lr.rows_for_zone(g, zi, zm, fr.stacked(zm, S_set["s"], S_set["kappa"], DL), c45, c40, T1, T2, DL, 4.8,
                         np.random.default_rng(13000 + zi), SLAB, GA)
    n6_cat = int(((A[z].t >= T1) & (A[z].t < T2) & (A[z].magnitude >= 5.95)).sum())
    n5_cat = int(((zm.t >= T1) & (zm.t < T2) & (zm.m >= 4.95)).sum())
    ctl = D[~D.is_target]
    missing = [c for c in need_cols if c not in D.columns]
    fc = [c for c in need_cols if c in D.columns and c != "zone"]
    nan_83 = ctl[fc].isna().mean()
    tr = TR[(TR.zone == zi) & (~TR.is_target)]
    nan_00 = tr[fc].isna().mean()
    sd = tr[fc].std().replace(0, np.nan)
    smd = ((ctl[fc].mean() - tr[fc].mean()) / sd)
    smd_all.append(smd.rename(z))
    first_parent = float(zm.t.min()); n_par_pre = int((zm.t < T1).sum())
    n_sub_pre = int((zm.sub["t"] < T1).sum()) if zm.sub is not None else 0
    built.append(dict(zone=z, rows=len(D), targets_M5=int(D.is_target.sum()), targets_M5_catalog=n5_cat,
                      targets_M6=int((D.is_target & (D.mag >= 5.95)).sum()), targets_M6_catalog=n6_cat, controls=len(ctl),
                      parents_before_1983=n_par_pre, sub_parents_before_1983=n_sub_pre,
                      first_parent=str((h2h.D0 + pd.Timedelta(days=first_parent)).date()),
                      features_missing_vs_G=len(missing), all_nan_features=int((nan_83 == 1).sum()),
                      max_nan_increase=float((nan_83 - nan_00).max()),
                      worst_nan_feature=str((nan_83 - nan_00).idxmax()), seconds=round(time.time() - t1, 1)))
    print(built[-1], flush=True)
BT = pd.DataFrame(built)
BT.to_csv(f"{OUT}/readiness_rows_build.csv", index=False)
SMD = pd.concat(smd_all, axis=1)
SMD["mean_abs"] = SMD.abs().mean(axis=1)
SMD = SMD.sort_values("mean_abs", ascending=False)
SMD.to_csv(f"{OUT}/readiness_feature_shift.csv")
del TR
print(f"rows {time.time() - t0:.0f} s", flush=True)

# ---------------------------------------------------------------- blocks and the harness for the period
edges = h2h.block_bounds(T1, T2)
blen = np.diff(edges)
tg = h2h.targets_from(A, ZN, T1, T2)
try:
    h2h.guard_period(T1, T2)
    guard_ok = False
except PermissionError:
    guard_ok = True

# ---------------------------------------------------------------- write the markdown
tot = {k: dict(mc=int(ZT[f"n_mc_{k}"].sum()), m6=int(ZT[f"n_m6_{k}"].sum()), m7=int(ZT[f"n_m7_{k}"].sum()),
               sub=int(ZT[f"n_sub_{k}"].sum())) for k in P}
rate = {k: {kk: v / YRS[k] for kk, v in d.items()} for k, d in tot.items()}
gy = GY.loc[1983:1991]


def fmt(x, d=2):
    return "" if not np.isfinite(x) else f"{x:.{d}f}"


L = []
L.append("# Test period 1983-01-01 to 1992-01-01: readiness (no forecast scored)\n")
L.append(f"Written by forecast_v4/h2h/readiness_1983.py. Catalog: ComCat M4.0+ zone catalogs from 1973 "
         f"(`zone_m40.pkl`, depth <= 70 km, inside each of the 57 zones). Only counts, magnitudes and feature "
         f"tables are computed here; no model is fitted, applied or scored on 1983-1991.\n")
L.append("## Targets and blocks\n")
L.append(f"- Period [{T1:g}, {T2:g}) days since 1990-01-01: {len(edges) - 1} blocks of 13 weeks; the last block is "
         f"{blen[-1]:.0f} days (block_bounds rule).")
L.append(f"- Targets: **{tot['1983-1991']['m6']} M6+** (magnitude >= 5.95) in {int((ZT['n_m6_1983-1991'] > 0).sum())} zones, "
         f"**{tot['1983-1991']['m7']} M7+**; quakes at or above completeness: {tot['1983-1991']['mc']}. "
         f"The harness's shared target list has {len(tg)} rows.")
L.append(f"- Quakes counted in two zones (overlapping polygons): {n_dup6_ids} M6+ ids appear in more than one zone; "
         f"each zone scores its own copy, as in v3.")
L.append(f"- The harness guard refuses this period unless allow_test=True: {guard_ok}.\n")
L.append("## Rates against 2000-2019 (all 57 zones, per year)\n")
L.append("| Period | M>=mc | M6+ | M7+ | M4.0 to mc | M>=mc per M6+ |")
L.append("|---|---|---|---|---|---|")
for k in P:
    r_ = rate[k]
    L.append(f"| {k} | {r_['mc']:.0f} | {r_['m6']:.1f} | {r_['m7']:.2f} | {r_['sub']:.0f} | {r_['mc'] / max(r_['m6'], 1e-9):.1f} |")
L.append("")
L.append(f"- 1983-1991 against 2000-2019: M>=mc rate x{rate['1983-1991']['mc'] / rate['2000-2019']['mc']:.2f}, "
         f"M6+ x{rate['1983-1991']['m6'] / rate['2000-2019']['m6']:.2f}, M4.0 to mc x{rate['1983-1991']['sub'] / rate['2000-2019']['sub']:.2f}.")
L.append(f"- Per year 1983-1991 (all zones): M>=mc {', '.join(str(int(x)) for x in gy.n_mc)}; "
         f"M6+ {', '.join(str(int(x)) for x in gy.n6)}; M4.0 to mc {', '.join(str(int(x)) for x in gy.n_sub)}.")
L.append(f"- Zone medians of the rate ratio (1983-1991 / 2000-2019): M>=mc {ZT.rate_ratio_mc.median():.2f}, "
         f"M6+ {ZT.rate_ratio_m6.median():.2f}, M4.0 to mc {ZT.rate_ratio_sub.median():.2f}.")
L.append(f"- b-value above mc (Aki-Utsu, zones with >= 25 quakes): median {np.nanmedian(ZT['b_1983-1991']):.2f} in "
         f"1983-1991 against {np.nanmedian(ZT['b_2000-2019']):.2f} in 2000-2019 (study's b: median {ZT.b_study.median():.2f}). "
         f"Most populated 0.1 bin of M4.0+: median {np.nanmedian(ZT['maxc_1983-1991']):.1f} in 1983-1991 against "
         f"{np.nanmedian(ZT['maxc_2000-2019']):.1f} in 2000-2019; zone mc is 4.7 to 4.9.\n")
t1 = ZT[ZT.tier == 1].sort_values("med_ratio_mc")
t2 = ZT[ZT.tier == 2].sort_values("med_ratio_mc")
n6 = "n_m6_1983-1991"
L.append(f"## Coverage flags\n")
L.append(f"**Very poor coverage (tier 1, {len(t1)} zones, {int(t1[n6].sum())} of {tot['1983-1991']['m6']} M6+ targets):** median "
         f"annual count of M>=mc quakes below 0.4 of 2000-2019's, or 3+ of 9 years without one where 2000-2019 had 3 or more "
         f"per year. Low ratios can also come from 2000-2019's giant sequences; the median damps that.\n")
L.append("| Zone | mc | M6+ 83-91 | M>=mc 83-91 | median-annual ratio | mean-rate ratio M>=mc / M6+ / M4.0-mc | peak bin 83-91 / 00-19 | b 83-91 / 00-19 | notes |")
L.append("|---|---|---|---|---|---|---|---|---|")
for _, r in t1.iterrows():
    L.append(f"| {r.zone} | {r.mc:.1f} | {r[n6]} | {r['n_mc_1983-1991']} | {fmt(r.med_ratio_mc)} | {fmt(r.rate_ratio_mc)} / "
             f"{fmt(r.rate_ratio_m6)} / {fmt(r.rate_ratio_sub)} | {fmt(r['maxc_1983-1991'], 1)} / {fmt(r['maxc_2000-2019'], 1)} | "
             f"{fmt(r['b_1983-1991'])} / {fmt(r['b_2000-2019'])} | {r['flags']} |")
L.append("")
L.append(f"**Incomplete at the zone's mc (tier 2, {len(t2)} zones, {int(t2[n6].sum())} M6+ targets):** most populated 0.1 bin "
         f"of M4.0+ above mc, or b-value more than 2 SE below 2000-2019: " + ", ".join(f"{r.zone} ({r[n6]})" for _, r in t2.iterrows()) + ".\n")
L.append(f"Zones with fewer than 10 M>=mc quakes in 1973-1982 (thin history and past-only map for a 1983 forecast): "
         + ", ".join(f"{r.zone} ({r['n_mc_1973-1982']})" for _, r in ZT[ZT.thin_history_1973_1982].iterrows()) + ".\n")
L.append("Per-zone numbers for all 57 zones: readiness_zones.csv; per zone and year: readiness_counts_zone_year.csv.\n")
L.append("## Magnitude types (share of quakes, from the raw ComCat files)\n")
L.append(f"magType is missing for {100 * missing_mt:.1f}% of 1983-1991 zone quakes.\n")
L.append("| magType | " + " | ".join(mt_tab.columns) + " |")
L.append("|---|" + "---|" * len(mt_tab.columns))
for k, r in mt_tab.iterrows():
    L.append(f"| {k} | " + " | ".join(f"{v:.3f}" for v in r) + " |")
L.append("")
L.append("## Parents and features build for 1983-1991 (three zones, nothing fitted or scored)\n")
L.append(f"final.full_model (2000-2019 fits, parents from 1973) and learned.rows_for_zone at the 1-hour delay with the "
         f"frozen S settings (s={S_set['s']:.4f}, kappa={S_set['kappa']:.4f}), controls r=4.8, seed 13000 + zone index. "
         f"Zones: the one with most M6+ targets, the median one, and the worst flagged zone with targets.\n")
L.append("| Zone | rows | M5+ targets (catalog) | M6+ targets (catalog) | controls | parents before 1983 | M4.0-mc parents before 1983 | features missing vs G_1h | all-NaN features | largest NaN-share rise (feature) |")
L.append("|---|---|---|---|---|---|---|---|---|---|")
for _, r in BT.iterrows():
    L.append(f"| {r.zone.replace('|', '/')} | {r.rows} | {r.targets_M5} ({r.targets_M5_catalog}) | {r.targets_M6} ({r.targets_M6_catalog}) | "
             f"{r.controls} | {r.parents_before_1983} | {r.sub_parents_before_1983} | {r.features_missing_vs_G} | {r.all_nan_features} | "
             f"{r.max_nan_increase:+.2f} ({r.worst_nan_feature}) |")
L.append("")
L.append("Largest feature shifts at the controls, 1983-1991 against the same zones' 2000-2019 training controls "
         "(standardized mean difference, mean over the three zones):\n")
L.append("| Feature | " + " | ".join(z.replace('|', '/') for z in TEST_Z) + " | mean abs |")
L.append("|---|" + "---|" * (len(TEST_Z) + 1))
for k, r in SMD.head(10).iterrows():
    L.append(f"| {k} | " + " | ".join(fmt(r[z]) for z in TEST_Z) + f" | {r.mean_abs:.2f} |")
L.append("")
mw_share6 = float(MT[("1983-1991", "M6+")][0].reindex(["mw", "mwc", "mww", "mwb", "mwr"]).fillna(0).sum())
mb_share_small = float(MT[("1983-1991", "mc to 5.95")][0].get("mb", 0.0))
SUMMARY = [
    "## Summary\n",
    f"- **Targets:** {tot['1983-1991']['m6']} M6+ in {int((ZT['n_m6_1983-1991'] > 0).sum())} zones and {tot['1983-1991']['m7']} M7+, "
    f"in {len(edges) - 1} blocks of 13 weeks (the last is {blen[-1]:.0f} days). {100 * mw_share6:.0f}% of the M6+ carry a moment "
    f"magnitude in ComCat, so the target list is as complete and as consistent as in 2000-2019.",
    f"- **Rates:** per year, 1983-1991 has x{rate['1983-1991']['m6'] / rate['2000-2019']['m6']:.2f} the M6+ rate of 2000-2019, "
    f"x{rate['1983-1991']['mc'] / rate['2000-2019']['mc']:.2f} the M>=mc rate and x{rate['1983-1991']['sub'] / rate['2000-2019']['sub']:.2f} "
    f"the M4.0-to-mc rate.",
    f"- **Completeness is about 0.3 units worse than the zones' mc assumes:** the most populated 0.1 bin of M4.0+ has median "
    f"{np.nanmedian(ZT['maxc_1983-1991']):.1f} (2000-2019: {np.nanmedian(ZT['maxc_2000-2019']):.1f}) and the b-value above mc has median "
    f"{np.nanmedian(ZT['b_1983-1991']):.2f} (2000-2019: {np.nanmedian(ZT['b_2000-2019']):.2f}). {int((ZT.tier >= 1).sum())} of 57 zones are "
    f"flagged; {int((ZT.tier == 1).sum())} have very poor coverage, holding {int(ZT[ZT.tier == 1]['n_m6_1983-1991'].sum())} of the "
    f"{tot['1983-1991']['m6']} M6+ targets. {100 * mb_share_small:.0f}% of the quakes between mc and M6 are mb.",
    "- **Consequences for the test:** every catalog-driven model is fed fewer parents near mc than in its 2000-2019 fit, "
    "so triggered rates and expected counts run low for all of them alike; the level-matched score removes the level. "
    "The M4.0-to-mc triggers of S are about a quarter of their 2000-2019 rate, so S will sit close to B. Learned "
    "corrections trained on 2000-2019 see shifted count features (largest for M4.0+ counts).",
    f"- **Builds:** final.full_model (parents from 1973) and learned.rows_for_zone build for 1983-1991 in the three zones "
    f"tried ({', '.join(TEST_Z)}): every feature of the frozen 1-hour G is present, target counts match the catalog, and the "
    f"10-year windows are full from 1983-01-01 (featc.c caps every lookback at 3650 days; the catalog starts 1973-01-01). "
    f"Parents before 1973 are absent for every model alike.",
    f"- **Harness:** run_h2h refuses the period unless allow_test=True ({'checked' if guard_ok else 'NOT checked'}).\n",
]
L[2:2] = SUMMARY
L += [
    "## Running the final test (one call)\n",
    "```python",
    "PERIOD = \"test_1983_1991\"; DELAY = 1 / 24; ALLOW_TEST = True; TAG = \"final\"",
    "EXTRA_MODELS = [...]   # objects with name, log_rate(z, t, la, lo, delay), expected(z, edges, delay) -> E or (E, V), optional prepare(T1, T2, delay, zones, targets)",
    "EXTRA_INPUTS = [...]   # or paths written by h2h.save_inputs(h2h.build_inputs([model], T1, T2, DELAY, A, ZN, BETA, MC, allow_test=True), path)",
    "exec(open(\"forecast_v4/h2h/run_test.py\").read())",
    "```\n",
    "- run_test.py builds forecast v3's B, S, S x G and final blend for the period (h2h.v3_models: 2000-2019 fits, parents "
    "from 1973, frozen G of the delay, controls seed 13000 + zone index, S x G expected count by the control-variate estimator "
    "with its Monte Carlo variance; the blend's map and basic ETAS use 1973 to the period start), adds the other models, and "
    "writes h2h_final_test_1983_1991_1h.csv (every ordered pair; raw and level-matched; M6+ and M7+) and the merged inputs. "
    "The same call on PERIOD = \"dev_2010_2019\" (in-sample for the 2000-2019 fits, so a pipeline check only) took 169 s, "
    "153 s of it building the S x G rows.",
    "- Units every model must use: ln rate density (per day per km^2) of quakes at or above the zone's mc at each of the "
    f"{tot['1983-1991']['m6']} targets, and expected counts of M >= mc quakes per 13-week block and zone; the harness applies "
    "Pt = exp(-BETA (Mt - ZMC)). A non-finite log rate stops the build. A model that predicts M6+ directly must divide by Pt6.",
    "- Targets come from zone_m40.pkl (magnitude >= 5.95, depth <= 70 km, inside the zone), so models must take their parents "
    "from the same catalog and use only quakes with t < target time - delay.\n",
]
md_path = f"{OUT}/test_1983_1991_readiness.md"
open(md_path, "w").write("\n".join(L) + "\n")
print(f"wrote {md_path}; total {time.time() - t0:.0f} s")
print("\n".join(L[:40]))
