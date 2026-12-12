"""How much information would newer earthquakes (2021-2026) add?

The same point-source model is used for the paper's 90 earthquakes and the new ones:
Okada point dislocation at the hypocenter (1 km^2 patch, the paper's hypothesis), the
catalog mechanism (SCARDEC for the old earthquakes, USGS W-phase for the new), NGL
stations within 500 km, and the same noise level at every station. Information after
removing a uniform common mode: D = (sum |g|^2 - |sum g|^2 / n) / s^2.

Stage "potential": all NGL stations within 500 km, as if all had data.
Stage "available": NGL 5-minute archives that exist for the earthquake's year, for the
stations that carry 99% of each earthquake's potential information (HEAD requests).

Usage: python -I newdata.py potential | available
"""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, REPO_ROOT + "/fastprecursor")
sys.path.insert(0, REPO_ROOT + "/fastprecursor/realdata")
from fastprecursor.greens import okada_point                       # noqa: E402
from realpipe import load_events, CATALOG, G_SCALE                 # noqa: E402

NEW = REPO_ROOT + "/data/new"
S_NOISE = 6e-3                      # same noise for every station (m), cancels in ratios
R_EARTH = 6371.0


def gc_km(lat0, lon0, lat, lon):
    p1, p2 = np.radians(lat0), np.radians(lat)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon - lon0) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(np.minimum(a, 1.0)))


def local_en(lat0, lon0, lat, lon):
    dlon = (lon - lon0 + 180) % 360 - 180
    return R_EARTH * np.radians(dlon) * np.cos(np.radians(lat0)), R_EARTH * np.radians(lat - lat0)


def templates(lat0, lon0, depth, mech, lat, lon):
    e, n = local_en(lat0, lon0, lat, lon)
    ue, un, _ = okada_point(e, n, max(depth, 1.0), *mech)
    return np.stack([ue, un], axis=1)                     # m per m of slip on 1 km^2


def info(g, s=S_NOISE):
    n = len(g)
    if n < 2:
        return 0.0
    return float(((g ** 2).sum() - (g.sum(0) ** 2).sum() / n) / s ** 2)


def stations():
    st = []
    for line in open(f"{NEW}/llh.out"):
        p = line.split()
        if len(p) >= 3:
            st.append((p[0], float(p[1]), (float(p[2]) + 180) % 360 - 180))
    codes = np.array([s[0] for s in st])
    return codes, np.array([s[1] for s in st]), np.array([s[2] for s in st])


def old_events():
    cat = np.genfromtxt(CATALOG)
    out = []
    for ev in load_events():
        t = ev["time"]
        row = next(r for r in cat if (int(r[1]), int(r[2]), int(r[3]), int(r[4]), int(r[5]), int(r[6])) ==
                   (t.year, t.month, t.day, t.hour, t.minute, t.second))
        mech = (row[10], row[11], row[12])
        lon, lat = ev["lonlat"][:, 0], ev["lonlat"][:, 1]
        g = templates(ev["lat"], ev["lon"], ev["depth"], mech, lat, lon)
        out.append({"name": ev["name"], "D": info(g), "D_paper_g": info(ev["g"]), "n": len(g),
                    "corr_abs": float(np.corrcoef(np.linalg.norm(g, axis=1),
                                                  np.linalg.norm(ev["g"], axis=1))[0, 1]) if len(g) > 2 else None,
                    "norm_ratio": float(np.linalg.norm(g) / np.linalg.norm(ev["g"]))})
    return out


def new_events():
    out = []
    for r in csv.DictReader(open(f"{NEW}/usgs_m7_2021_2026.csv")):
        d = json.load(open(f"{NEW}/detail/{r['id']}.json"))
        mt = d["properties"]["products"]["moment-tensor"][0]["properties"]
        mech = tuple(float(mt[f"nodal-plane-1-{k}"]) for k in ("strike", "dip", "rake"))
        out.append({"id": r["id"], "time": r["time"], "place": r["place"], "mag": float(r["mag"]),
                    "lat": float(r["latitude"]), "lon": float(r["longitude"]),
                    "depth": float(r["depth"]), "mech": mech})
    return out


def stage_potential():
    old = old_events()
    D_old = sum(o["D"] for o in old)
    r = np.array([o["norm_ratio"] for o in old if o["n"] > 1])
    c = np.array([o["corr_abs"] for o in old if o["corr_abs"] is not None])
    print(f"old earthquakes: point-source info total {D_old:.3e}; vs the paper's templates: "
          f"median norm ratio {np.median(r):.2f}, median |g| correlation {np.median(c):.2f}")
    print(f"  info from the paper's own templates: {sum(o['D_paper_g'] for o in old):.3e}")
    codes, slat, slon = stations()
    res = []
    for ev in new_events():
        dist = gc_km(ev["lat"], ev["lon"], slat, slon)
        near = np.flatnonzero(dist < 500)
        g = templates(ev["lat"], ev["lon"], ev["depth"], ev["mech"], slat[near], slon[near])
        contrib = (g ** 2).sum(1)
        order = np.argsort(-contrib)
        cum = np.cumsum(contrib[order]) / max(contrib.sum(), 1e-300)
        top = order[:max(1, int(np.searchsorted(cum, 0.99)) + 1)][:40]
        ev.update({"n_within_500km": int(len(near)), "D_potential": info(g),
                   "nearest_km": float(dist[near].min()) if len(near) else None,
                   "top_stations": codes[near][top].tolist(),
                   "top_dist_km": np.round(dist[near][top], 1).tolist()})
        res.append(ev)
    res.sort(key=lambda e: -e["D_potential"])
    json.dump({"D_old": D_old, "old": old, "new": res}, open(f"{NEW}/potential.json", "w"), indent=1)
    tot = sum(e["D_potential"] for e in res)
    print(f"new earthquakes (all stations assumed available): info total {tot:.3e} = "
          f"{tot / D_old:.1f}x the old total")
    for e in res[:15]:
        print(f"  {e['time'][:10]} M{e['mag']:.1f} {e['place'][:38]:38s} depth {e['depth']:5.1f} "
              f"st<500km {e['n_within_500km']:4d} nearest {e['nearest_km'] or float('nan'):6.1f} km  "
              f"info {e['D_potential'] / D_old:8.2f}x old total")


def head(url):
    r = subprocess.run(["curl", "-s", "-I", "-o", "/dev/null", "-w", "%{http_code} %{size_download}",
                        "--max-time", "30", url], capture_output=True, text=True)
    return r.stdout.strip()


def head_len(url):
    r = subprocess.run(["curl", "-s", "-I", "--max-time", "30", url], capture_output=True, text=True)
    code, size = None, None
    for line in r.stdout.splitlines():
        if line.startswith("HTTP/"):
            code = line.split()[1]
        if line.lower().startswith("content-length:"):
            size = int(line.split(":")[1])
    return code, size


def stage_available(n_events=20):
    pot = json.load(open(f"{NEW}/potential.json"))
    D_old = pot["D_old"]
    codes, slat, slon = stations()
    pos = {c: (la, lo) for c, la, lo in zip(codes, slat, slon)}
    jobs = []
    for ev in pot["new"][:n_events]:
        y = ev["time"][:4]
        for c in ev["top_stations"]:
            for frame in ("IGS20", "IGS14"):
                jobs.append((ev["id"], c, frame, f"https://geodesy.unr.edu/gps_timeseries/{frame}/kenv/{c}/{c}.{y}.kenv.zip"))
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(lambda j: (j, head_len(j[3])), jobs))
    avail = {}
    for (eid, c, frame, url), (code, size) in res:
        if code == "200" and (size or 0) > 0:
            k = (eid, c)
            avail[k] = max(avail.get(k, 0), size)
    out = []
    for ev in pot["new"][:n_events]:
        have = [c for c in ev["top_stations"] if (ev["id"], c) in avail and avail[(ev["id"], c)] > 2e6]
        lat = np.array([pos[c][0] for c in have]); lon = np.array([pos[c][1] for c in have])
        g = templates(ev["lat"], ev["lon"], ev["depth"], ev["mech"], lat, lon) if have else np.zeros((0, 2))
        ev["available_top"] = have
        ev["available_sizes_MB"] = [round(avail[(ev["id"], c)] / 1e6, 1) for c in have]
        ev["D_available"] = info(g)
        out.append(ev)
        print(f"  {ev['time'][:10]} M{ev['mag']:.1f} {ev['place'][:34]:34s} top stations {len(ev['top_stations']):2d}, "
              f"with a 5-min archive {len(have):2d}; info {ev['D_available'] / D_old:7.2f}x old total "
              f"(potential {ev['D_potential'] / D_old:7.2f}x)", flush=True)
    tot = sum(e["D_available"] for e in out)
    print(f"available info from the top {n_events} new earthquakes: {tot / D_old:.2f}x the old total; "
          f"stack information x{1 + tot / D_old:.2f}, precursor moment needed / {np.sqrt(1 + tot / D_old):.2f}")
    json.dump({"D_old": D_old, "new": out}, open(f"{NEW}/available.json", "w"), indent=1)


if __name__ == "__main__":
    {"potential": stage_potential, "available": stage_available}[sys.argv[1]]()
