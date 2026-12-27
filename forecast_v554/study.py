"""Assess small-event timing without future labels."""
from pathlib import Path
from hashlib import sha256

import pandas as pd

from forecast_v523.cohort import DAY
from forecast_v523.decoder import read
from forecast_v523.replay import check,read_file
from forecast_v539.replay import attach,decision
from forecast_v544.replay import options
from forecast_v547.replay import summarize
from forecast_v551.verify import prepare,issue,verify
from forecast_v553.cohort import late_screen
from .model import forecast

DEST=Path(__file__).resolve().parents[1]/"results/v5.54"
PIN="9419440623e2918728eace9b179a74b621414e08381a3beb04100de78b5c48f5"
REFS=("usgs","nested","mixture")


def predict(row,raw):
    folder=raw/str(row.update_time)
    f=read_file(folder/"forecast.json",row.forecast_sha256)
    fd=read_file(folder/"forecast_data.json",row.data_sha256)
    origin=fd["mainshock"]["mainshock_time"]
    small=[(x.time-origin)/DAY for x in read(fd,f,row.update_time)
           if x.time>=origin+3 and 2.45<=x.mag<2.95]
    return issue(row,raw,lambda *args:forecast(*args,small))


def run():
    data,work,action=options()
    picks=late_screen(data)
    check(sha256(picks.to_csv(index=False).encode()).hexdigest()==PIN and
          sha256((DEST/"screen.csv").read_bytes()).hexdigest()==PIN,"changed cohort")
    m=prepare(picks,pd.read_csv(work/"idx54.csv",keep_default_na=False),work/"raw",data)
    path=DEST/"manifest.csv"
    if action=="lock":
        m.to_csv(path,mode="x",index=False)
        print(m.status.value_counts())
        return
    pd.testing.assert_frame_equal(m,pd.read_csv(path,keep_default_na=False))
    good=m[m.status!="late_index"].reset_index(drop=True)
    cases=[predict(row,work/"raw") for row in good.itertuples()]
    f=attach(pd.DataFrame([row for row,_ in cases]),[p for _,p in cases])
    check(f.vid.equals(good.vid),"issue order")
    print("changed primary forecasts",int(((abs(f.candidate3-f.mixture3)>1e-12)&(good.status=="ok")).sum()))
    verify(data,good,f)
    rows=list(summarize(f[good.status=="ok"].reset_index(drop=True),cases[0][1]))
    for row in summarize(f,cases[0][1]):
        row["panel"]="prestart"
        rows.append(row)
    table=pd.DataFrame(rows)
    dest=DEST/"summary.csv"
    if action=="write":
        table.to_csv(dest,index=False,mode="x")
    pd.testing.assert_frame_equal(table,pd.read_csv(dest),atol=1e-10,rtol=1e-10)
    passed,_=decision(table,REFS)
    main=table.query("panel=='all' and model=='candidate' and target=='joint'")
    us=main.loc[main.reference=="usgs"].iloc[0]
    print("pass, 1.3-point, 1.3-confident",passed,us.gain>=1.3,bool(passed and us.adjusted_low>=1.3))
    print(main[["reference","decisions","groups","gain","low","high","adjusted_low","active_nats","quiet_nats","ceiling"]].to_string(index=False))


if __name__=="__main__":
    run()
