"""Check all clocks before attempting a paired release lock. No assessment code."""
import sys
from hashlib import sha256
from pathlib import Path

import pandas as pd

from forecast_v523.replay import check
from forecast_v536.replay import source
from forecast_v547.panel import validate
from forecast_v549.replay import deadline
from .cohort import FIELDS, screen, EVENT

PIN = "8647a34a1c7a313f80b9fd38d9fb527857edd1200484ea0d6bcc2e9e6a26c75a"


def clocks(picks,index):
    pd.testing.assert_frame_equal(index[FIELDS],picks[FIELDS])
    check(index.status.eq("ok").all(),"missing historical product metadata")
    rows = index.drop(columns=["forecast_url","data_url"]).copy()
    rows[["t1","age"]] = picks[["t1","age"]]
    for col in ["forecast_sha256","data_sha256"]:
        check(rows[col].str.fullmatch("[a-f0-9]{64}",na=False).all(),"missing content hash")
    for r in rows.itertuples():
        check(r.event==EVENT and type(r.index_time) is int and 0<r.index_time,
              "unverified indexing time")
        rows.loc[r.Index,"status"] = deadline(r.update_time,r.index_time,r.t0)
    return rows


def run(data,work):
    picks = screen(data)
    check(sha256(picks.to_csv(index=False).encode()).hexdigest()==PIN,"screen changed")
    rows = clocks(picks,pd.read_csv(work/"idx50.csv",keep_default_na=False))
    versions = source(data)
    for r in rows[rows.status=="ok"].itertuples():
        validate(r,versions.loc[r.vid],work/"raw")
    check(rows.status.eq("ok").sum()>=6,"insufficient eligible products")
    rows.to_csv(work/"verified50.csv",index=False,mode="x")


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
