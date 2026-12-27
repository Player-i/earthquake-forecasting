"""One chronological assessment of the precommitted proposal library."""
from .engine import (OUT,DAY,FIRST_2026,verify,baseline,logs,rolling,at,digest,propose)
from . import prior
from oaf import score
from oaf.uncertainty import ci,components
import numpy as np
import pandas as pd
import json


def compare(panel,name,p,u,y,groups):
    loss=logs(y,p)
    ref=logs(y,u)
    delta=loss-ref
    lo,hi=ci(delta,groups)
    correct=np.exp(loss)
    removed=[np.exp(delta[groups!=g].mean()) for g in np.unique(groups)]
    return dict(panel=panel,model=name,n=len(y),hits=y.sum(),expected=p.sum(),groups=len(removed),
        mean_log=loss.mean(),gain=np.exp(delta.mean()),lo=lo,hi=hi,delete_low=min(removed),
        delete_high=max(removed),brier=np.mean((p-y)**2),worst_nll=-loss.min(),
        under_01=(p<.01).sum(),over_99=(p>.99).sum(),under_05_observed=(correct<.05).sum(),
        hits_nats=delta[y==1].sum(),neg_nats=delta[y==0].sum(),ceiling=np.exp(-ref.mean()))


def assess():
    verify()
    x=baseline()
    mat=pd.read_csv(OUT/"issue_only.csv",float_precision="round_trip")
    pd.testing.assert_series_equal(mat.id,x.id)
    z=mat.drop(columns="id").to_numpy()
    np.testing.assert_array_equal(z,propose(x))
    y2=score.outcomes(x)
    y=y2[:,1]
    paths,actions,w,info=rolling(x,z,y)
    use,jan,steps=at(x,z,y,FIRST_2026)
    recent=x.split.eq("test").to_numpy()
    if (recent&use).any() or (x.cat_end.to_numpy()[recent]<FIRST_2026).any():
        raise ValueError("Invalid chronological separation")
    # Only historical decisions. Do not open any external labels.
    cutoff=int(x.t1.max()+28*DAY)
    full,final,endsteps=at(x,z,y,cutoff)
    assert full.all()
    wlabels=["start"]+[f"r{i:02}" for i in range(1,z.shape[1])]
    info[wlabels]=w
    info.to_csv(OUT/"weights.csv",index=False)
    frozen=dict(plan_sha256=digest(OUT/"plan.json"),earliest_cutoff_ms=cutoff,
        feature_order=wlabels,active_issues=len(y),weights=final[-1].tolist(),
        jan_training_count=int(use.sum()),jan_weights=jan[-1].tolist())
    target=OUT/"weights.json"
    text=json.dumps(frozen,indent=2)+"\n"
    if target.exists() and target.read_text()!=text:
        raise ValueError("Refuse to change recipe")
    target.write_text(text)

    # References are not used by the candidate generation or weight selection.
    u2=score.reference(x)
    u=u2[:,1]
    old=prior.replay(x,y2,u2)
    pd.testing.assert_series_equal(x.id,old.id)
    g=components(x)
    new=paths[:,-1]
    jan_p=z@jan[-1]
    models=dict(USGS=u,SCEDC30=z[:,0],prior29=old.prior29.to_numpy(),
                prior25=old.prior25.to_numpy(),rolling=new)
    cases=x[["id","split","cat_end","t0","t1","n3","n4"]].copy()
    cases["y4"]=y
    for key,p in models.items():
        cases[key]=p
    cases["jan_fixed"]=np.where(recent,jan_p,np.nan)
    cases["rolling_minus_usgs"]=logs(y,new)-logs(y,u)
    cases["rolling_minus_SCEDC30"]=logs(y,new)-logs(y,z[:,0])
    cases.to_csv(OUT/"cases.csv",index=False)
    rows=[]
    for name,idx in [("all",np.ones(len(x),bool)),("earlier",~recent),("later",recent)]:
        for key,p in models.items():
            rows.append(compare(name,key,p[idx],u[idx],y[idx],g[idx]))
        if name=="later":
            rows.append(compare(name,"jan_fixed",jan_p[idx],u[idx],y[idx],g[idx]))
        # Fictitious, omniscient per-case choice. A bound, never a model.
        best=np.where(y==1,z.max(1),z.min(1))
        rows.append(compare(name,"oracle_bound",best[idx],u[idx],y[idx],g[idx]))
    stats=pd.DataFrame(rows)
    stats.to_csv(OUT/"scores.csv",index=False)

    # Historical score path is for auditing only. Do not choose any intermediate step.
    ledger=pd.read_csv(OUT/"proposals.csv")
    ledger["used_at_issues"]=(actions>0).sum(0)
    ledger["step_at_jan"]=steps[:,1]
    ledger["step_at_end"]=endsteps[:,1]
    ledger["final_weight"]=final[-1,1:]
    ledger["gain"]=[np.exp((logs(y,p)-logs(y,u)).mean()) for p in paths[:,1:].T]
    ledger["brier"]=np.mean((paths[:,1:]-y[:,None])**2,axis=0)
    ledger.to_csv(OUT/"rounds.csv",index=False)
    print(stats[["panel","model","n","hits","expected","gain","lo","hi","brier","worst_nll",
                 "under_01","over_99","under_05_observed","ceiling"]].round(5).to_string(index=False))
    print("January training",use.sum(),"nonzero weights",[(k,v) for k,v in zip(wlabels,final[-1]) if v>0])
    print("Weight digest",digest(target))


if __name__=="__main__":
    assess()
