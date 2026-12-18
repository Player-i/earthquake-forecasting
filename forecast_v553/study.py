"""Replay the pre-2026 calibration on held-out day-63 released weeks."""
import json
from pathlib import Path
from hashlib import sha256

import pandas as pd

from forecast_v523.replay import check
from forecast_v539.replay import attach, decision
from forecast_v544.replay import options
from forecast_v547.model import forecast
from forecast_v547.replay import summarize
from forecast_v551.verify import prepare, issue, verify
from .calibrate import ASSESS_START, fit, apply
from .cohort import screen

DEST=Path(__file__).resolve().parents[1]/"results/v5.53"
PIN="d3839c7efcc9f4c02369b4fa010835f58c30ba25bd41cc8873239def654edc15"
REFS=("usgs","nested","mixture","cal_usgs")


def run():
    data,work,action=options()
    reserved=screen(data)
    check(sha256(reserved.to_csv(index=False).encode()).hexdigest()==PIN and
          sha256((DEST/"screen.csv").read_bytes()).hexdigest()==PIN,"changed day63 reserve")
    picks=reserved[reserved.t0>=ASSESS_START].reset_index(drop=True)
    m=prepare(picks,pd.read_csv(work/"idx53.csv",keep_default_na=False),work/"raw",data)
    path=DEST/"manifest.csv"
    if action=="lock":
        m.to_csv(path,mode="x",index=False)
        print(m.status.value_counts())
        return
    pd.testing.assert_frame_equal(m,pd.read_csv(path,keep_default_na=False))
    good=m[m.status!="late_index"].reset_index(drop=True)
    cases=[issue(r,work/"raw",forecast) for r in good.itertuples()]
    f=attach(pd.DataFrame([row for row,_ in cases]),[p for _,p in cases])
    check(f.vid.equals(good.vid),"issue order")
    learned=fit(data,work/"raw")
    f=apply(f,learned,data)
    summary=learned.diagnostics
    if action=="write":
        (DEST/"calibration.json").write_text(json.dumps(summary,indent=2)+"\n")
    check(summary==json.loads((DEST/"calibration.json").read_text()),"training changed")
    verify(data,good,f)
    keys=list(cases[0][1])+["active_only","mark_only","cal_usgs"]
    rows=list(summarize(f[good.status=="ok"].reset_index(drop=True),keys))
    for row in summarize(f,keys):
        row["panel"]="prestart"
        rows.append(row)
    table=pd.DataFrame(rows)
    dst=DEST/"summary.csv"
    if action=="write":
        table.to_csv(dst,index=False,mode="x")
    pd.testing.assert_frame_equal(table,pd.read_csv(dst),atol=1e-10,rtol=1e-10)
    passed,_=decision(table,REFS)
    main=table.query("panel=='all' and model=='candidate' and target=='joint'")
    us=main.loc[main.reference=="usgs"].iloc[0]
    print("pass, 1.3-point, 1.3-confident",passed,us.gain>=1.3,bool(passed and us.adjusted_low>=1.3))
    print(summary)
    print(main[["reference","decisions","groups","gain","low","high","adjusted_low","active_nats","quiet_nats","ceiling"]].to_string(index=False))


if __name__=="__main__":
    run()
