"""Rebuild December issue predictions only. No target requests."""
import argparse
import json
from pathlib import Path

import pandas as pd

from forecast_v523.replay import check
from forecast_v525.checkpoint import FINAL as PRIOR_SEAL
from forecast_v547.replay import summarize
from forecast_v555.cohort import overlap
from forecast_v563.study import predict
from forecast_v564.audit import release
from .cohort import DAY, ROOT, screen

DEST = ROOT/"results/v5.66"


def inputs(data, work):
    ledger, m = screen(data, work)
    check(ledger.to_csv(index=False).encode()==(DEST/"screen.csv").read_bytes(),
          "changed preselection")
    frame,keys = predict(m,work/"raw")
    for r in m.astype(str).to_dict("records"):
        release(r, work)  # independent integration, clocks and input hashes
    # The hashed vector follows the V5.63 naming convention. Relabel only
    # for future contrasts. Prediction values never change.
    rename = {"nested":"candidate","candidate":"mixture"}
    frame = frame.rename(columns={k+str(i):v+str(i)
                                   for k,v in rename.items() for i in (3,4)})
    return m,frame,[rename.get(k,k) for k in keys]


def preflight(m, prior, now):
    """Require the complete, separately authenticated V5.25 reservations.

    The caller must first verify their completeness and commit the prior
    inventory hash. No API or outcome access is provided here.
    """
    check(now.utcoffset() is not None and now>=PRIOR_SEAL,"prior seal")
    check(int(now.timestamp()*1000)>=m.t1.max()+28*DAY,"immature month")
    check(not prior.empty and prior.vid.is_unique,"missing or repeated reservations")
    for df in (m,prior):
        check(df[["t0","t1","reg_lat","reg_lon","reg_radius","mainshock_aliases"]]
              .notna().all().all() and (df.reg_radius>0).all(),"missing geometry")
    for p in prior.itertuples():
        check(p.t1-p.t0==7*DAY,"invalid reserved week")
        ids=set(json.loads(p.mainshock_aliases))
        check(p.event in ids,"incomplete prior aliases")
        for r in m.itertuples():
            check(not ids.intersection(json.loads(r.mainshock_aliases)),"common mainshock")
            # Include the full planned FDSN query footprint conservatively.
            check(not overlap((r.t0,r.t1+1,r.reg_lat,r.reg_lon,1.02*r.reg_radius+2.01),
                              (p.t0,p.t1,p.reg_lat,p.reg_lon,p.reg_radius)),
                  "protected week intersects retrieval")


def future_table(frame, keys):
    """Scoring algebra for later authenticated labels or synthetic tests."""
    check(frame.y3.isin([0,1]).all() and frame.y4.isin([0,1]).all(),"invalid outcome")
    return pd.DataFrame(summarize(frame,keys))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("work",type=Path)
    p.add_argument("action",choices=["lock","verify"])
    a=p.parse_args()
    m,_,_=inputs(a.data,a.work)
    path=DEST/"manifest.csv"
    if a.action=="lock":
        m.to_csv(path,index=False,mode="x")
    check(path.read_bytes()==m.to_csv(index=False).encode(),"changed predictions")
    print("Verified three predictions. No targets retrieved.")
