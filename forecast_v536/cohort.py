"""Day-ten releases selected by timing and geometry before scoring."""
import sys
from pathlib import Path

import pandas as pd

from forecast_v523.cohort import DAY
from forecast_v523.labels import checked, angle
from forecast_v526.analyze import pinned

ROOT = Path(__file__).resolve().parents[1] / "results"
DEST = ROOT / "v5.36"


def prior():
    old = pinned(ROOT/"v5.23/manifest.csv",
                 "9e7349cb882d7b24610ccffb59c59c136ceb107ace7a1495975864c97b4c0d60")
    month = pd.to_datetime(old.t0, unit="ms").dt.strftime("%Y-%m")
    return old[month != "2025-12"].reset_index(drop=True)


def screen(data):
    old = prior()
    later = pinned(ROOT/"v5.31/manifest.csv",
                   "93fe03b06ec6ce155293ac36449efd4104d3754115481ece2e51060f2c744f88")
    versions = pd.read_csv(checked(data, "versions_qc.csv.gz"), low_memory=False,
                           float_precision="round_trip")
    windows = pd.read_csv(checked(data, "scored.csv.gz"), usecols=[
        "vid", "kind", "label", "mag", "above_main", "t0", "t1"])
    weekly = windows[(windows.kind == "issued") & (windows.label == "1 Week")
                     & ~windows.above_main & (windows.mag == 3)]
    d = versions.merge(weekly, on="vid", validate="one_to_one")
    start = pd.to_datetime(d.t0, unit="ms")
    eligible = ((d.creation_time - d.ms_time == 10*DAY) & d.event.isin(old.event)
                & (d.source == "us") & d.has_fd & ~d.region_filled
                & (d.region_class == "['SphRegionCircle']") & (d.t1-d.t0 == 7*DAY)
                & (d.ms_time < d.cat_end) & (d.cat_end <= d.creation_time)
                & (d.creation_time <= d.update_time) & (d.update_time < d.t0)
                & ((start < "2025-11-24") | (start >= "2026-01-01"))
                & (start < "2026-09-24"))
    picks = d[eligible].sort_values(["update_time","vid"]).drop_duplicates("event")
    known = pd.concat([old, later]).merge(versions[["vid","reg_lat","reg_lon","reg_radius"]],
                                         on="vid", validate="one_to_one")
    if len(known) != 178:
        raise ValueError("Missing previous geography")
    chosen = []
    for r in picks.itertuples():
        concurrent = known[abs(known.t0-r.t0) < 7*DAY]
        dist = angle(r.reg_lat, r.reg_lon, concurrent.reg_lat, concurrent.reg_lon)*111.12
        if not (dist <= r.reg_radius + concurrent.reg_radius).any():
            chosen.append(r.vid)
    return picks.loc[picks.vid.isin(chosen),
                     ["event","vid","source","code","update_time","t0"]].reset_index(drop=True)


if __name__ == "__main__":
    screen(Path(sys.argv[1])).to_csv(sys.argv[2], index=False, mode="x")
