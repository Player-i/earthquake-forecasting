"""Sensitivity of historical weight selection at each round. No model changes."""
import numpy as np
import pandas as pd
from oaf.uncertainty import components
from . import search,lock
from .search import OUT,logscore


def study():
    n=lock.verify()["rounds"]
    data=search.history()
    x,early,y,u,p0=data
    g=components(x)
    rows=[]
    for j in range(n+1):
        trained=search.run(data,j)[1]
        deleted=np.empty(len(x))
        for group in np.unique(g):
            idx=g==group
            deleted[idx]=search.run(data,j,~idx)[1][idx]
        row={"round":j}
        for name,v in [("development",trained),("exclude_one",deleted)]:
            row[name]=np.exp((logscore(v,y)-logscore(u,y)).mean())-1
        rows.append(row)
    table=pd.DataFrame(rows)
    np.testing.assert_allclose(table.development.iloc[1:],pd.read_csv(OUT/"rounds.csv").gain-1,atol=1e-12)
    res=pd.read_csv(OUT/"scores.csv")
    risk=res.query("subset=='all_active' and model=='delete_group_weights'").gain.iat[0]
    np.testing.assert_allclose(table.exclude_one.iat[-1],risk-1,atol=1e-12)
    table.to_csv(OUT/"trajectory.csv",index=False)
    print(table.round(4).to_string(index=False))

if __name__=="__main__":
    study()
