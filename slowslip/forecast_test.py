"""Does slow slip add forecast power beyond strong ETAS? The alarm test of results/slow_slip_preregistration.md.

A detection (day d, source j) raises an alarm in the disk of R_ALARM km around the source over the weekly
forecast periods starting in (d, d + ALARM_DAYS]. An alarm starting within MERGE_KM of a running alarm extends
that alarm instead, so alarms running in the same week have disjoint disks. The study's strong-ETAS forecast
(fits in FITS, weekly engine of bench/score_fast.py) gives the expected number of target quakes in each alarm
disk and week; the combined forecast multiplies it by a gain G inside alarms, fitted on 2010-2019 and scored
on 2020-2026. Significance from cyclic shifts of all detection dates.

Expected counts per (source disk j, week w), in each zone z the disk meets:
    E = Pt * CF[w] * (7 * BG_j + sum_i F_ij * KT_iw)
with F_ij the share of parent i's spatial kernel inside the disk and the zone (equal-mass quadrature points,
offsets as st_lib.fin_kernel), KT_iw = k0 e^{a m'} pi D^-rho / rho * (time kernel integral over the week) for
parents before the week, BG_j the background (Gaussian kernels, bw_sq) likewise, CF the week's cascade factor
and Pt = exp(-beta (Mt - mc)).
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

R_ALARM = 150.0
ALARM_DAYS = 28
MERGE_KM = 300.0
NQ, NA = 16, 16                      # radial quantiles x angles: 256 equal-mass points per kernel
R_E = 6371.0


def xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


def chord(km):
    return 2 * np.sin(km / (2 * R_E))


def dist_km(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * R_E * np.arcsin(np.sqrt(np.minimum(h, 1.0)))


def quad_points(lat, lon, radii):
    """Points at the given radii (n x NQ, km) and NA angles around each centre, offsets as fin_kernel."""
    th = 2 * np.pi * (np.arange(NA) + 0.5) / NA
    dla = radii[:, :, None] * np.cos(th)[None, None, :] / 111.195
    dlo = radii[:, :, None] * np.sin(th)[None, None, :] / (111.195 * np.cos(np.radians(lat))[:, None, None])
    n = len(lat)
    return (lat[:, None, None] + dla).reshape(n, -1), (lon[:, None, None] + dlo).reshape(n, -1)


def share_in_disks(plat, plon, poly, src_tree, n_src):
    """Sparse (rows x sources): share of each row's points inside the zone polygon and within R_ALARM of
    each source."""
    n, P = plat.shape
    fl, fo = plat.ravel(), plon.ravel()
    ok = np.isfinite(fl) & np.isfinite(fo) & (np.abs(fl) < 90)
    idx = np.nonzero(ok)[0]
    if idx.size:
        idx = idx[shapely.contains_xy(poly, fl[idx], fo[idx])]
    if idx.size == 0:
        return sp.csr_matrix((n, n_src))
    pts = xyz(fl[idx], fo[idx])
    dmin, _ = src_tree.query(pts, k=1, distance_upper_bound=chord(R_ALARM))
    near = np.isfinite(dmin)
    idx, pts = idx[near], pts[near]
    if idx.size == 0:
        return sp.csr_matrix((n, n_src))
    M = cKDTree(pts).sparse_distance_matrix(src_tree, chord(R_ALARM), output_type="coo_matrix")
    return sp.coo_matrix((np.full(M.nnz, 1.0 / P), (idx[M.row] // P, M.col)), shape=(n, n_src)).tocsr()


def zone_tables(z, pj, g, src, Mts, Strong, efc, time_integral):
    """Expected counts E[Mt] (n_active x weeks) and observed counts N[Mt] (n_active x weeks) for the sources
    whose disk meets zone z, plus the zone-frame target table. Strong, efc, time_integral: the study's zone
    model (score_fast._Strong), etasfast.forecast and etasfast.core.time_integral."""
    szn = Strong(z, pj, g["FITS"], g)
    k0, a_, c_, om, tau, d_, gm, rh = g["P"](szn.par)
    L0 = g["zones"][z]["L0"]
    slat = src.lat.to_numpy()
    slon = ((src.lon.to_numpy() - L0 + 180) % 360) - 180               # zone frame
    tree = cKDTree(xyz(slat, slon))
    poly = Polygon(g["zones"][z]["coords"])
    shapely.prepare(poly)
    u = (np.arange(NQ) + 0.5) / NQ
    D = d_ * np.exp(gm * szn.mp)
    radii = np.sqrt(D[:, None] * ((1 - u[None, :]) ** (-1.0 / rh) - 1))
    F = share_in_disks(*quad_points(szn.la, szn.lo, radii), poly, tree, len(src))
    bm = szn.bm
    if bm["kind"] == "free":
        rb = np.sqrt(bm["bw_sq"]) * np.sqrt(-2 * np.log(1 - u))
        Fb = share_in_disks(*quad_points(bm["la"], bm["lo"], np.tile(rb, (len(bm["la"]), 1))), poly, tree, len(src))
        BG = np.asarray(Fb.T @ bm["w"]).ravel()
    else:
        raise ValueError("constant background not expected in the study fits")
    active = np.unique(np.concatenate([F.indices, np.nonzero(BG > 0)[0]]))
    sw = g["sw"]
    Wn = len(sw)
    prodfull = k0 * np.exp(a_ * szn.mp) * np.pi * D ** (-rh) / rh
    # weekly time integrals for every parent before each week (the triggered part of the weekly forecast)
    KT = np.zeros((len(szn.tj), Wn))
    for i in range(len(szn.tj)):
        wk = np.nonzero(sw > szn.tj[i])[0]
        if wk.size:
            st0 = sw[wk] - szn.tj[i]
            KT[i, wk] = prodfull[i] * time_integral(c_, om, tau, st0, st0 + 7.0)
    Fa = F[:, active]
    direct = 7.0 * BG[active][:, None] + np.asarray(Fa.T @ KT)
    Ds = efc.strong_weeks(sw, szn.tj, szn.prod, c_, om, tau, szn.bg_day, NB=g["NB"])
    CF, Cs = efc.cascade(szn.IA, Ds)
    # check: the whole zone (in-zone share of every kernel, same quadrature) against the engine's direct counts
    def inzone(plat, plon):
        ok = shapely.contains_xy(poly, plat.ravel(), plon.ravel()).reshape(plat.shape)
        return ok.mean(1)
    zin = inzone(*quad_points(szn.la, szn.lo, radii))
    bin_ = inzone(*quad_points(bm["la"], bm["lo"], np.tile(rb, (len(bm["la"]), 1))))
    zone_direct = 7.0 * float(bm["w"] @ bin_) + zin @ KT
    ev = g["zone_events"](z)
    out_E, out_N = {}, {}
    pos = {j: k for k, j in enumerate(active)}
    ttree_src = cKDTree(xyz(slat[active], slon[active]))
    for Mt in Mts:
        Pt = np.exp(-g["BETA"][z] * (Mt - g["ZMC"][z]))
        out_E[Mt] = Pt * CF[None, :] * direct
        tg = ev[(ev.magnitude >= Mt - 1e-9) & (ev.t >= sw[0]) & (ev.t < sw[-1] + 7)]
        Nm = np.zeros((len(active), Wn))
        if len(tg):
            wk = ((tg.t.to_numpy() - sw[0]) // 7).astype(int)
            hits = ttree_src.query_ball_point(xyz(tg.latitude.to_numpy(), tg.longitude.to_numpy()), chord(R_ALARM))
            for k, h in enumerate(hits):
                for j in h:
                    Nm[j, wk[k]] += 1
        out_N[Mt] = Nm
    tg6 = ev[(ev.magnitude >= min(Mts) - 1e-9) & (ev.t >= sw[0]) & (ev.t < sw[-1] + 7)].copy()
    near = ttree_src.query_ball_point(xyz(tg6.latitude.to_numpy(), tg6.longitude.to_numpy()), chord(R_ALARM))
    tg6["near_src"] = [list(active[h]) for h in near]
    return dict(active=active, E=out_E, N=out_N, targets=tg6, CF=CF, Ds_sum=Ds.sum(1), zone_direct=zone_direct, pos=pos)


def make_alarms(days, srcs, src_lat, src_lon):
    """Alarms (source, start day, end day) after merging: a detection within MERGE_KM of an alarm still
    running on its next day extends that alarm to d + ALARM_DAYS; otherwise it opens a new one."""
    order = np.argsort(days, kind="stable")
    alarms = []
    live = []
    for i in order:
        d, j = int(days[i]), int(srcs[i])
        live = [a for a in live if alarms[a][2] >= d + 1]
        hit = None
        for a in live:
            ja = alarms[a][0]
            if dist_km(src_lat[j], src_lon[j], src_lat[ja], src_lon[ja]) <= MERGE_KM:
                hit = a
                break
        if hit is None:
            alarms.append([j, d, d + ALARM_DAYS])
            live.append(len(alarms) - 1)
        else:
            alarms[hit][2] = max(alarms[hit][2], d + ALARM_DAYS)
    return alarms


def alarm_cells(alarms, n_weeks):
    """(source, week) cells: weeks k of the 7-day grid from 2010-01-01 with 7k in (start, end]."""
    js, ks = [], []
    for j, s, e in alarms:
        k0, k1 = s // 7 + 1, e // 7
        for k in range(k0, min(k1, n_weeks - 1) + 1):
            js.append(j); ks.append(k)
    return np.array(js, int), np.array(ks, int)
