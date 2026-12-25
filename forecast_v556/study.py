"""Lock first, then replay a fixed candidate and paired controls."""
from pathlib import Path
from hashlib import sha256

import pandas as pd
import numpy as np

from forecast_v523.replay import check
from forecast_v539.replay import attach, decision
from forecast_v544.replay import options
from forecast_v547.replay import summarize
from forecast_v551.verify import prepare, issue, verify
from .model import forecast
from forecast_v553.cohort import screen

DEST=Path(__file__).resolve().parents[1]/"results/v5.56"
REFERENCES=("usgs","nested","mixture")


def run():
    data,work,action=options()
    picks=screen(data)
    picks=picks[picks.t0<pd.Timestamp("2026-01-01").value//10**6].reset_index(drop=True)
    locked=DEST/"screen.csv"
    check(sha256(picks.to_csv(index=False).encode()).hexdigest()==sha256(locked.read_bytes()).hexdigest()=="b47a4f972ade9f6b17d69b635a7c11c8064fca9a925f7000793453a64141b707","screen changed")
    m=prepare(picks,pd.read_csv(work/"idx56.csv",keep_default_na=False),work/"raw",data)
    path=DEST/"manifest.csv"
    if action=="lock":
        m.to_csv(path,mode="x",index=False)
        print(m.status.value_counts())
        return
    pd.testing.assert_frame_equal(m,pd.read_csv(path,keep_default_na=False))
    good=m[m.status!="late_index"].reset_index(drop=True)
    cases=[issue(r,work/"raw",forecast) for r in good.itertuples()]
    frame=attach(pd.DataFrame([a for a,b in cases]),[b for a,b in cases])
    check(frame.vid.equals(good.vid),"issue order")
    verify(data,good,frame)
    rows=list(summarize(frame[good.status=="ok"].reset_index(drop=True),cases[0][1]))
    for row in summarize(frame,cases[0][1]):
        row["panel"]="prestart"
        rows.append(row)
    table=pd.DataFrame(rows)
    dst=DEST/"summary.csv"
    if action=="write":
        table.to_csv(dst,index=False,mode="x")
    pd.testing.assert_frame_equal(table,pd.read_csv(dst),atol=1e-10,rtol=1e-10)
    passed,_=decision(table,REFERENCES)
    primary=table.query("panel=='all' and target=='joint' and model=='candidate' and reference=='usgs'").iloc[0]
    print("pass, 1.3-point, 1.3-confident",passed,primary.gain>=1.3,bool(passed and primary.adjusted_low>=1.3))
    print(table.query("panel=='all' and target=='joint' and model=='candidate'")[
        ["reference","decisions","groups","gain","low","high","adjusted_low","active_nats","quiet_nats","ceiling"]
    ].to_string(index=False))


if __name__=="__main__":
    run()
