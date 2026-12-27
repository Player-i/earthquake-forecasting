"""Select one six-hour issue per sequence before the prior observed windows."""
from pathlib import Path
import sys
import pandas as pd

from forecast_v523.cohort import DAY
from forecast_v523.labels import angle, checked
from forecast_v526.analyze import pinned
from forecast_v536.cohort import prior, ROOT

DEST = ROOT/"v5.37"


def screen(data):
    old = prior()
    later = pinned(ROOT/"v5.31/manifest.csv",
                   "93fe03b06ec6ce155293ac36449efd4104d3754115481ece2e51060f2c744f88")
    day10 = pinned(ROOT/"v5.36/manifest.csv",
                   "8a70ad3621ab1d99f30c7e971f709b25fb1cfc96d5b262d64af391d6a82e6aa6")
    v = pd.read_csv(checked(data, "versions_qc.csv.gz"), low_memory=False,
                    float_precision="round_trip")
    w = pd.read_csv(checked(data, "scored.csv.gz"),
                    usecols=["vid","kind","label","mag","above_main","t0","t1"])
    a = w[(w.kind=="issued") & ~w.above_main & (w.mag==3)]
    d = v.merge(a[a.label=="1 Week"], on="vid", validate="one_to_one")
    d = d.merge(a[a.label=="1 Day"][["vid","t0","t1"]].rename(columns={"t1":"end_day"}),
                on=["vid","t0"], validate="one_to_one")
    start = pd.to_datetime(d.t0, unit="ms")
    keep = ((d.creation_time-d.ms_time==DAY//4) & d.event.isin(old.event)
            & (d.source=="us") & d.has_fd & ~d.region_filled
            & (d.region_class=="['SphRegionCircle']") & (d.t1-d.t0==7*DAY)
            & (d.end_day-d.t0==DAY) & (d.ms_time<d.cat_end)
            & (d.cat_end<=d.creation_time) & (d.creation_time<=d.update_time)
            & (d.update_time<d.t0) & (start>="2024-12-01")
            & ((start<"2025-11-24") | (start>="2026-01-01")) & (start<"2026-09-24"))
    picks = d[keep].sort_values(["update_time","vid"]).drop_duplicates("event")
    known = pd.concat([old, later, day10]).merge(v[["vid","reg_lat","reg_lon","reg_radius"]],
                                                 on="vid", validate="one_to_one")
    if len(known)!=316:
        raise ValueError("Incomplete prior releases")
    ids = []
    for r in picks.itertuples():
        overlap = known[(known.t0 < r.end_day) & (known.t0+7*DAY > r.t0)]
        dist = angle(r.reg_lat, r.reg_lon, overlap.reg_lat, overlap.reg_lon)*111.12
        if not (dist <= r.reg_radius+overlap.reg_radius).any():
            ids.append(r.vid)
    return picks.loc[picks.vid.isin(ids),
                     ["event","vid","source","code","update_time","t0"]].reset_index(drop=True)


if __name__ == "__main__":
    screen(Path(sys.argv[1])).to_csv(sys.argv[2], index=False, mode="x")
