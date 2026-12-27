"""Select by mainshock coordinates without access to outcomes."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import shapefile
from shapely.geometry import Point, shape

from forecast_v523.labels import checked
from forecast_v526.analyze import pinned

ROOT = Path(__file__).resolve().parents[1]/"results"
DEST = ROOT/"v5.35"
BOUNDARY = "3e81cbb6cf5f60d9b01ef3e730afa14d61ce5f784252a0b33a696135e71447bc"


def state_shape(path):
    if sha256(path.read_bytes()).hexdigest()!=BOUNDARY:
        raise ValueError("Changed state geometry")
    with shapefile.Reader(str(path)) as data:
        record, = [r for r in data.iterShapeRecords() if r.record.STUSPS=="CA"]
        polygon = shape(record.shape.__geo_interface__)
    if not polygon.is_valid:
        raise ValueError("Invalid California shape")
    return polygon


def scopes(lat,lon,polygon):
    if not np.isfinite([lat,lon]).all():
        raise ValueError("Missing coordinates")
    return polygon.covers(Point(lon,lat)),32<=lat<=37 and -122<=lon<=-114


def select(data,states):
    poly = state_shape(states)
    m = pinned(ROOT/"v5.23/manifest.csv","9e7349cb882d7b24610ccffb59c59c136ceb107ace7a1495975864c97b4c0d60")
    dates = pd.to_datetime(m.t0,unit="ms",utc=True)
    m["panel"] = np.select([(dates>="2024-12-01")&(dates<"2025-12-01"),
                            (dates>="2026-01-01")&(dates<"2026-10-01")],["early","test"],"exclude")
    m = m[m.panel!="exclude"].copy()
    versions = pd.read_csv(checked(data,"versions_qc.csv.gz"),usecols=["vid","ms_lat","ms_lon"],
                           float_precision="round_trip")
    points = m.merge(versions,on="vid",validate="one_to_one")
    if len(points)!=152 or not m.status.eq("ok").all() or not (m.index_time<m.t0).all():
        raise ValueError("Archive membership or timing changed")
    points["state"],points["box"] = zip(*(scopes(r.ms_lat,r.ms_lon,poly) for r in points.itertuples()))
    return points[points.state|points.box].drop(columns=["ms_lat","ms_lon"]).reset_index(drop=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("states",type=Path)
    parser.add_argument("--lock",action="store_true")
    args = parser.parse_args()
    frame = select(args.data,args.states)
    print(frame.groupby("panel")[["state","box"]].sum())
    path = DEST/"manifest.csv"
    if args.lock:
        frame.to_csv(path,index=False,mode="x")
    pd.testing.assert_frame_equal(frame,pd.read_csv(path))
