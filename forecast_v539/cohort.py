"""Preselect sequential disjoint forecast weeks using product metadata only."""
import sys
from pathlib import Path

import pandas as pd

from forecast_v523.cohort import DAY
from forecast_v523.labels import angle, checked
from forecast_v526.analyze import pinned
from forecast_v536.cohort import ROOT, prior

PINS = {
    31: "93fe03b06ec6ce155293ac36449efd4104d3754115481ece2e51060f2c744f88",
    36: "8a70ad3621ab1d99f30c7e971f709b25fb1cfc96d5b262d64af391d6a82e6aa6",
    38: "8a224c690eca0a4e54d90a12872cedfef0c32461aeeec0d26798b8ff574a003a",
}
AGES = (28, 42, 56)
FIELDS = ["event", "vid", "source", "code", "update_time", "t0"]


def separate(row, known):
    simultaneous = known[(known.t0 < row.t1) & (known.t0+7*DAY > row.t0)]
    dist = angle(row.reg_lat, row.reg_lon, simultaneous.reg_lat, simultaneous.reg_lon)*111.12
    return not (dist <= row.reg_radius+simultaneous.reg_radius).any()


def screen(data, age):
    if age not in AGES:
        raise ValueError("Unregistered age")
    old = prior()
    history = [old] + [pinned(ROOT/f"v5.{number}/manifest.csv", pin)
                       for number, pin in PINS.items()]
    versions = pd.read_csv(checked(data, "versions_qc.csv.gz"), low_memory=False,
                           float_precision="round_trip")
    windows = pd.read_csv(checked(data, "scored.csv.gz"),
                          usecols=["vid","kind","label","mag","above_main","t0","t1"])
    w = windows[(windows.kind=="issued") & ~windows.above_main &
                (windows.label=="1 Week") & (windows.mag==3)]
    d = versions.merge(w, on="vid", validate="one_to_one")
    start = pd.to_datetime(d.t0, unit="ms")
    keep = (d.event.isin(old.event) & (d.source=="us") & d.has_fd & ~d.region_filled
            & (d.region_class=="['SphRegionCircle']") & (d.t1-d.t0==7*DAY)
            & (d.ms_time<d.cat_end) & (d.cat_end<=d.creation_time)
            & (d.creation_time<=d.update_time) & (d.update_time<d.t0)
            & (start>="2024-12-01") & ((start<"2025-11-24") | (start>="2026-01-01"))
            & (start<"2026-09-24"))
    geo = ["t0", "reg_lat", "reg_lon", "reg_radius"]
    known = pd.concat(history).merge(versions[["vid"]+geo[1:]], on="vid", validate="one_to_one")
    if len(known)!=451 or known[geo].isna().any().any():
        raise ValueError("Incomplete prior geography")
    known = known[geo]
    for days in AGES:
        take = d[keep & (d.creation_time-d.ms_time==days*DAY)]
        picks = take.sort_values(["update_time","vid"]).drop_duplicates("event")
        if picks[geo].isna().any().any():
            raise ValueError("Missing forecast circle")
        ids = [r.vid for r in picks.itertuples() if separate(r, known)]
        chosen = picks[picks.vid.isin(ids)]
        if days == age:
            # Withhold cross-year histories as well as embargoed target weeks.
            origin = pd.to_datetime(chosen.ms_time, unit="ms")
            eligible = (origin >= "2026-01-01") | (start.loc[chosen.index] < "2025-12-01")
            return chosen.loc[eligible, FIELDS].reset_index(drop=True)
        # Reserve even late or unavailable products without examining outcomes.
        known = pd.concat([known, chosen[geo]], ignore_index=True)


if __name__ == "__main__":
    screen(Path(sys.argv[1]), int(sys.argv[2])).to_csv(sys.argv[3], index=False, mode="x")
