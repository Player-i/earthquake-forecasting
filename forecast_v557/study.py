"""Original 30-day replication, with pre-scoring metadata and file lock."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v523.cohort import DAY
from forecast_v523.replay import check
from forecast_v536.replay import source
from forecast_v539.replay import attach, decision
from forecast_v544.replay import options
from forecast_v547.replay import summarize
from forecast_v551.verify import prepare, issue, verify
from .cohort import screen
from .model import forecast

DEST = Path(__file__).resolve().parents[1]/"results/v5.57"
PIN = "48078f9a45c0b354a516d7b58532ca758b0a194e7baa070878a45192de7c378c"
REFERENCES = ("usgs", "nested")


def lock(data, work):
    picks = screen(data)
    check(sha256(picks.to_csv(index=False).encode()).hexdigest()==
          sha256((DEST/"screen.csv").read_bytes()).hexdigest()==PIN, "changed screen")
    check(len(picks)==12 and picks.event.is_unique and
          (picks.t1-picks.t0==30*DAY).all(), "changed assessment panel")
    m = prepare(picks, pd.read_csv(work/"idx57.csv", keep_default_na=False), work/"raw", data)
    m["age"] = picks.age
    v = source(data)
    for r in m.itertuples():
        if r.status != "late_index":
            z = v.loc[r.vid]
            check(z.creation_time-z.ms_time==r.age*DAY, "age mismatch")
    return m


def estimate(row, raw):
    base, estimates = issue(row, raw, forecast)
    # 'mixture' is the independent helper's copy of the V5.47 predictor.
    np.testing.assert_allclose(estimates.pop("mixture"), estimates["candidate"],
                               rtol=0, atol=1e-12)
    return base, estimates


def summarize_cases(frame, statuses, keys):
    primary = frame[statuses=="ok"].reset_index(drop=True)
    check(len(primary)>0, "empty assessment panel")
    rows = list(summarize(primary, keys))
    for row in summarize(frame, keys):
        row["panel"] = "prestart"
        rows.append(row)
    return pd.DataFrame(rows)


def run():
    data, work, action = options()
    m = lock(data, work)
    path = DEST/"manifest.csv"
    if action=="lock":
        m.to_csv(path, mode="x", index=False)
        print(m.status.value_counts())
        return
    pd.testing.assert_frame_equal(m, pd.read_csv(path,keep_default_na=False))
    good = m[m.status!="late_index"].reset_index(drop=True)
    cases = [estimate(r, work/"raw") for r in good.itertuples()]
    frame = attach(pd.DataFrame([a for a,b in cases]), [b for a,b in cases])
    check(frame.vid.equals(good.vid), "issue order")
    verify(data,good,frame)
    table = summarize_cases(frame, good.status, cases[0][1])
    dst = DEST/"summary.csv"
    if action=="write":
        table.to_csv(dst,index=False,mode="x")
    pd.testing.assert_frame_equal(table,pd.read_csv(dst),atol=1e-10,rtol=1e-10)
    passed,_ = decision(table,REFERENCES)
    primary = table.query("panel=='all' and target=='joint' and model=='candidate' and reference=='usgs'").iloc[0]
    print("pass, 1.3-point, 1.3-confident",passed,primary.gain>=1.3,bool(passed and primary.adjusted_low>=1.3))
    print(table.query("panel=='all' and target=='joint' and ((model=='candidate' and reference in ['usgs','nested','v556']) or (model=='v556' and reference=='usgs'))")[
        ["model","reference","decisions","groups","m3_hits","m4_hits","gain","low","high","adjusted_low","active_nats","quiet_nats","ceiling"]
    ].to_string(index=False))


if __name__=="__main__":
    run()
