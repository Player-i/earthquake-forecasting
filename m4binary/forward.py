"""Development sensitivity to the timing and coverage of step-weight fitting."""
import numpy as np
import pandas as pd
from m4 import freeze, model
from oaf import score
from oaf.uncertainty import components
from . import search,lock
from .evaluate import row


def check():
    n=lock.verify()["rounds"]
    old=freeze.verify()["weights"]
    data=search.history()
    x,early,y,u,p=data
    groups=components(x)
    f=x[["id","cat_end","t1"]].copy()
    f["prior_count"]=0
    f["y4"],f["usgs4"],f["original4"]=y,u,p
    forward=p.copy()
    excluded=p.copy()
    dates=x.t1.to_numpy()+28*model.DAY
    for j,r in enumerate(x.itertuples()):
        allowed=dates<=r.cat_end
        f.loc[j,"prior_count"]=allowed.sum()
        if allowed.any():
            forward[j]=search.run(data,n,allowed)[1][j]
    for g in np.unique(groups):
        keep=groups!=g
        # Also exclude this outcome from all later calibration coefficients.
        path=model.prior_path(x[keep],y[keep])
        start=freeze.search.predict(x,path,old)[:,1]
        np.testing.assert_allclose(start[~keep],p[~keep],atol=1e-13,rtol=0)
        excluded[~keep]=search.run((x,early,y,u,start),n,keep)[1][~keep]
    f["forward4"],f["excluded4"]=forward,excluded
    f.to_csv(search.OUT/"forward_cases.csv",index=False)
    out=[]
    for sub,m in [("all_active",np.ones(len(x),bool)),("early",early),("recent",~early)]:
        for key,q in [("forward",forward),("refit_excluded",excluded)]:
            out.append(row(key,q[m],y[m],u[m],groups[m],sub))
    table=pd.DataFrame(out)
    table.to_csv(search.OUT/"forward.csv",index=False)
    print(table[["subset","model","n","hits","gain","lo","hi","expected","brier"]].round(5).to_string(index=False))

if __name__=="__main__":
    check()
