"""Describe possible historical input exposure. Reads metadata only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

DAY = 86400000


def unit(lat, lon):
    a, b = np.radians([lat, lon])
    return np.array([np.cos(a)*np.cos(b), np.cos(a)*np.sin(b), np.sin(a)])


def intersects(r, z):
    delta = unit(r.reg_lat, r.reg_lon) - unit(z.reg_lat, z.reg_lon)
    angle = np.arcsin(min(1, np.linalg.norm(delta)/2))
    return 2*111.12*np.degrees(angle) <= z.reg_radius+r.reg_radius


def run(data):
    path = data / "versions_qc.csv.gz"
    if sha256(path.read_bytes()).hexdigest() != "af28c492ab520c9f43a7a98c9cf2d65ef67b8a149c4bf20dcd47991fb83e4b65":
        raise ValueError("Wrong release archive")
    v = pd.read_csv(path, usecols=["vid","ms_time","cat_end","reg_lat","reg_lon","reg_radius"],
                    low_memory=False, float_precision="round_trip").set_index("vid")
    prior = []
    for n in range(23, 67):
        path = Path(f"results/v5.{n}/manifest.csv")
        if path.exists():
            p = pd.read_csv(path, usecols=lambda k: k in {"event","vid","status"})
            if {"event","vid","status"} <= set(p):
                prior.append(p[p.status.eq("ok")].join(v,on="vid"))
    old = pd.concat(prior).dropna(subset=["cat_end", "reg_lat", "reg_lon", "reg_radius"])
    ids = []
    for n in (67,68):
        m = pd.read_csv(f"results/v5.{n}/manifest.csv")
        m = m[m.status.eq("ok")].join(v[["ms_time","cat_end"]],on="vid")
        ids.append(set(m.event))
        later = 0
        for r in m.itertuples():
            known = json.loads(r.mainshock_aliases)
            p = old[old.event.isin(known) & (old.cat_end >= r.t1)]
            later += any(intersects(r,z) for z in p.itertuples())
        print(f"V5.{n} later overlapping issue histories possible for {later}/{len(m)}")
        print("Exposure days", ((m.cat_end-m.ms_time)/DAY).value_counts().to_dict())
        print("Years", pd.to_datetime(m.t0, unit="ms").dt.year.value_counts().to_dict())
        print("Minimum index lead (s)", (m.t0-m.index_time).min()/1000)
    print("Shared event IDs", len(ids[0] & ids[1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    run(parser.parse_args().data)
