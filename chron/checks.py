"""Descriptive reliability and numerical checks on the single locked run."""
import numpy as np
import pandas as pd
from scipy.special import logit,expit
from scipy.optimize import minimize
from .engine import baseline, OUT, verify, logs, propose, rolling
from oaf import score, uncertainty


def inspect():
    verify()
    x=baseline()
    c=pd.read_csv(OUT/"cases.csv",float_precision="round_trip")
    pd.testing.assert_series_equal(c.id,x.id)
    y=c.y4.to_numpy()
    groups=uncertainty.components(x)
    refined=score.read("issues").merge(score.read("refined"),on="id",validate="one_to_one")
    refined=refined[refined.n3>=1].reset_index(drop=True)
    pd.testing.assert_series_equal(x.id,refined.id)
    paths,_,_,_=rolling(x,propose(refined),y)
    c["refined"]=paths[:,-1]
    models=["USGS","SCEDC30","prior29","prior25","rolling","refined"]
    calibration=[]
    bins=[]
    pairs=[]
    for key in models:
        p=c[key].to_numpy()
        # Conventional logistic calibration. A coefficient below one means
        # the log odds should be compressed, conditional on an intercept.
        design=np.column_stack((np.ones(len(p)),logit(np.clip(p,1e-6,1-1e-6))))
        def objective(beta):
            a=design@beta
            return (np.logaddexp(0,a)-y*a).sum(),design.T@(expit(a)-y)
        result=minimize(objective,np.array([0.,1.]),jac=True,method="BFGS")
        if not result.success or np.max(np.abs(result.x))>40:
            raise ValueError("Unstable calibration slope")
        calibration.append(dict(model=key,intercept=result.x[0],slope=result.x[1],
                                mean_risk=p.mean(),prevalence=y.mean(),
                                avg_m4=p[y==1].mean(),avg_other=p[y==0].mean()))
        for lo,hi in [(0,.05),(.05,.2),(.2,.5),(.5,1.)]:
            b=(lo<=p)&((p<hi)|(hi==1))
            bins.append(dict(model=key,lower=lo,upper=hi,n=b.sum(),observed=y[b].sum(),
                             expected=p[b].sum(),rate=y[b].mean() if b.any() else None))
        for ref in ["USGS","SCEDC30","prior25"]:
            if ref==key:
                continue
            delta=logs(y,p)-logs(y,c[ref].to_numpy())
            l,h=uncertainty.ci(delta,groups)
            pairs.append(dict(model=key,reference=ref,gain=np.exp(delta.mean()),lo=l,hi=h))
    for name,rows in [("calibration",calibration),("bins",bins),("contrasts",pairs)]:
        pd.DataFrame(rows).to_csv(OUT/(name+".csv"),index=False)
    print(pd.DataFrame(calibration).round(5).to_string(index=False))
    print(pd.DataFrame(pairs).query("model=='rolling' or model=='refined'").round(5).to_string(index=False))


if __name__=="__main__":
    inspect()
