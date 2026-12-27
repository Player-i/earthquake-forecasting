"""Offline, synthetic inputs. Use real trained checkpoints and history collision checks."""
import tempfile
from pathlib import Path
import pandas as pd
import sys
from unittest.mock import patch
from crossfield import prospective as p
from m4binary.test_external import synthetic, START, DAY

if __name__=="__main__":
    with tempfile.TemporaryDirectory() as temp, patch.object(p.ext,"now_ms"):
        d=Path(temp)
        directory=d/"forecasts"
        directory.mkdir()
        data=Path(sys.argv[1])
        x=pd.DataFrame([synthetic(i) for i in range(3)])
        v=x[["id","update","index_time","t0"]].copy()
        v["vid"]=v.id+"/"+v["update"].astype(str)
        v["code"],v["aliases"]=v.id,v.id+" alt"+v.id
        v["source"],v["first_verified"]="us",1
        v["forecast_sha256"],v["data_sha256"]="a"*64,"b"*64
        x.to_csv(d/"issues",index=False)
        v.to_csv(d/"releases",index=False)
        p.ext.now_ms=lambda:START-2*DAY
        h=p.begin(START-DAY,START+20*DAY,d/"plan")
        receipts=[]
        for i,row in x.iloc[:2].iterrows():
            x.iloc[[i]].to_csv(d/"one_issue",index=False)
            v.iloc[[i]].to_csv(d/"one_release",index=False)
            p.ext.now_ms=lambda:row.t0-60000
            s=p.issue(d/"plan",h,data,d/"one_issue",d/"one_release",directory)
            receipts.append(dict(id=row.id,sha256=s,attested_ms=row.t0-500))
        pd.DataFrame(receipts).to_csv(d/"receipts",index=False)
        p.ext.now_ms=lambda:START+60*DAY
        u=x.merge(v)
        u[p.ext.KEY+["forecast_sha256"]].assign(kind="issued",label="1 Week",p3=.7,p4=.2).to_csv(d/"controls",index=False)
        u[p.ext.KEY].assign(y4=[1,0,1], comcat_sha256="f"*64,complete=1,verified=1,aliases_excluded=1,cutoff=3.95,extract_ms=u.t1+28*DAY).to_csv(d/"labels",index=False)
        r=p.close(d/"plan",h,data,d/"issues",d/"releases",directory,d/"receipts",d/"controls",d/"labels",d/"report")
        assert r["n_active"]==r["active_frozen_before_start"]==2
        assert r["target_ratio"]==1.3 and r["crossfield"]["gain"]>0
        print("Synthetic full workflow passed with trained SCEDC models.")
