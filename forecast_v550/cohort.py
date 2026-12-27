"""Ridgecrest metadata only. Never open outcome or forecast probability columns."""
import sys
from pathlib import Path

import pandas as pd

from forecast_v523.cohort import DAY
from forecast_v523.labels import checked
from forecast_v539.cohort import FIELDS

EVENT = "ci38457511"


def paired(w):
    rows = w[(w.kind=="issued") & (w.label=="1 Month") &
             ~w.above_main & w.mag.isin([3,4])]
    if rows.duplicated(["vid","mag"]).any():
        raise ValueError("Repeated issued bin")
    keys = ["vid","t0","t1"]
    return rows[rows.mag==3][keys].merge(rows[rows.mag==4][keys],
                                         on=keys,validate="one_to_one")


def screen(data):
    v = pd.read_csv(checked(data,"versions_qc.csv.gz"),low_memory=False)
    w = pd.read_csv(checked(data,"scored.csv.gz"),
                    usecols=["vid","kind","label","mag","above_main","t0","t1"])
    d = v[v.event==EVENT].merge(paired(w),on="vid",validate="one_to_one")
    age = (d.creation_time-d.ms_time)/DAY
    keep = ((d.source=="us") & d.has_fd & ~d.region_filled &
            (d.region_class=="['SphRegionCircle']") & (d.cat_end-d.ms_time>=60*DAY) &
            (d.cat_end<=d.creation_time) & (d.creation_time<=d.update_time) &
            (d.update_time<d.t0) & (d.t1-d.t0==30*DAY) & (age%1==0) &
            (pd.to_datetime(d.t1,unit="ms")<="2024-12-01"))
    rows = d[keep].copy()
    rows["age"] = age[keep].astype(int)
    indices = []
    end = 0
    for r in rows.sort_values(["t0","update_time","vid"]).itertuples():
        if r.t0>=end:
            indices.append(r.Index)
            end = r.t1
    return rows.loc[indices,FIELDS+["t1","age"]].reset_index(drop=True)


if __name__=="__main__":
    print(screen(Path(sys.argv[1])).to_csv(index=False),end="")
