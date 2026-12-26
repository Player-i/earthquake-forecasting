"""Transfer the unchanged weekly V5.43 gate without opening its sealed panel."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v523.cohort import DAY
from forecast_v523.replay import check, read_file
from forecast_v531.replay import features
from forecast_v536.replay import source
from forecast_v538.replay import inputs
from forecast_v539.cohort import FIELDS
from forecast_v539.replay import paired, summarize, decision
from forecast_v543.model import forecast
from .audit import independent
from .cohort import screen, SLOTS, ROOT

DEST = ROOT/"v5.44"
PINS = {
    35:"8cba7ad6c55d1d9cce792143580d64b2b94f7a0897f4fa0bc20e33217cdaf105",
    70:"d456e0b210d2d7a0af96bbf1f92d0436daf0dede48456982eb5e20e67e806c1a",
    112:"52b9ef275af487d5b59f22f0a9fea741d206b62f578d16ff61d70955ae598c97",
}


def window(row, raw, label):
    f = read_file(raw/str(row.update_time)/"forecast.json", row.forecast_sha256)
    block, = [w for w in f["forecast"] if w["label"]==label]
    check(block["timeStart"]==row.t0 and block["timeEnd"]==row.t1, "product window")
    probabilities = []
    for level in (3,4):
        p, = [x["probability"] for x in block["bins"] if x["magnitude"]==level]
        probabilities.append(p)
    check(0<=probabilities[1]<=probabilities[0]<=1, "unordered probabilities")
    return probabilities


def lock(data, work, age):
    chosen = screen(data, age)
    check(sha256(chosen.to_csv(index=False).encode()).hexdigest()==PINS[age], "screen changed")
    meta = pd.read_csv(work/f"idx{age}.csv", keep_default_na=False)
    pd.testing.assert_frame_equal(meta[FIELDS], chosen[FIELDS])
    check(meta.status.eq("ok").all(), "incomplete metadata, retry")
    meta = meta.drop(columns=["forecast_url","data_url"])
    meta["t1"] = chosen.t1
    v = source(data)
    for row in meta.itertuples():
        if not row.update_time<=row.index_time<row.t0:
            meta.loc[row.Index,"status"]="late_index"
            continue
        # Reuse the clock, geometry, observation and product integrity checks.
        # The selected horizon and probabilities are checked separately.
        a, b = features(row, v.loc[row.vid], work/"raw")
        check(a["lag"]==age, "wrong issue age")
        window(row, work/"raw", SLOTS[age])
    return meta


def release(data, work, age, dest, action):
    meta = lock(data, work, age)
    path = dest/"manifest.csv"
    if action=="lock":
        meta.to_csv(path, index=False, mode="x")
        print(meta.status.value_counts())
        return None
    pd.testing.assert_frame_equal(meta, pd.read_csv(path,keep_default_na=False))
    covered = meta[meta.status=="ok"]
    check(len(covered)>0, "no eligible cases")
    print("Minimum lead seconds", ((covered.t0-covered.index_time)/1000).min())
    return covered


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("work",type=Path)
    parser.add_argument("action",choices=["lock","write","verify"])
    p = parser.parse_args()
    return p.data, p.work, p.action


def save(table, dest, action):
    path = dest/"summary.csv"
    if action=="write":
        table.to_csv(path,index=False,mode="x")
    pd.testing.assert_frame_equal(table,pd.read_csv(path),atol=1e-10,rtol=1e-10)
    print("Promising and above target",decision(table))
    print(table.query("panel=='all' and model=='candidate' and target=='joint'")[
        ["reference","sequences","groups","m3_hits","m4_hits","gain","low","high",
         "adjusted_low","active_nats","quiet_nats","ceiling"]].to_string(index=False))


def run():
    data, work, action = options()
    meta = release(data,work,35,DEST,action)
    if meta is None:
        return
    errors = []
    for row in meta.itertuples():
        args = inputs(row, work/"raw")
        errors.extend(abs(forecast(*args)["candidate"]-independent(*args)))
    np.testing.assert_allclose(errors,0,rtol=0,atol=1e-9)
    print("Quadrature error", max(errors))
    frame = paired(data, work, meta, forecast)
    active = abs(frame.candidate3-frame.nested3)>1e-12
    print("Changed M3 predictions",active.sum())
    rows = list(summarize(frame,"all",("previous",)))
    for key in ("early","2026"):
        rows.extend(summarize(frame[frame.period==key],key,("previous",)))
    save(pd.DataFrame(rows),DEST,action)


if __name__=="__main__":
    run()
