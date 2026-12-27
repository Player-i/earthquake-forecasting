"""Historical sensitivity analyses. Never use additional outcomes."""
import numpy as np
import pandas as pd
from oaf.uncertainty import ci,components
from oaf import score
from m4 import freeze
from . import search,lock
from .search import OUT,logscore


def row(name,p,y,u,g,subset):
    p=np.clip(p,score.EPS,1-score.EPS)
    delta=logscore(p,y)-logscore(u,y)
    ci_lo,ci_hi=ci(delta,g)
    deletion=[np.exp(delta[g!=i].mean()) for i in np.unique(g)]
    return dict(subset=subset,model=name,n=len(p),hits=int(y.sum()),groups=len(set(g)),
                mean_log=logscore(p,y).mean(),nats=delta.sum(),gain=np.exp(delta.mean()),
                lo=ci_lo,hi=ci_hi,ceiling=np.exp(-logscore(u,y).mean()),expected=p.sum(),
                brier=np.mean((p-y)**2),min_delete=min(deletion),max_delete=max(deletion),
                hit_nats=delta[y==1].sum(),nonhit_nats=delta[y==0].sum(),
                hit_gain=np.exp(delta[y==1].mean()),nonhit_gain=np.exp(delta[y==0].mean()),
                under1=int((p<.01).sum()),over99=int((p>.99).sum()),minimum=p.min(),maximum=p.max())


def assess():
    obj=lock.verify()
    n=obj['rounds']
    ds=search.history()
    x,early,y,u,p0=ds
    log,p=search.run(ds,n)
    check=pd.read_csv(OUT/"history_predictions.csv",float_precision="round_trip")
    np.testing.assert_array_equal(check.loc[check.active,"binary4"].to_numpy(),p)
    groups=components(x)
    # Step selection is repeated without the excluded label(s). The library
    # and the old recipe remain development-informed. No claim of blind CV.
    deleted=np.empty_like(p)
    for g in np.unique(groups):
        m=groups==g
        deleted[m]=search.run(ds,n,~m)[1][m]
    prior=search.run(ds,n,early)[1]
    refined=score.read("issues").merge(score.read("refined"),on="id",validate="one_to_one")
    refined=refined[refined.n3>=1].reset_index(drop=True)
    pd.testing.assert_series_equal(refined.id,x.id)
    base=freeze.search.predict(refined,freeze.read("parameters"),freeze.verify()["weights"])
    finer=search.predict(refined,base,obj["weights"])[:,1]
    a=x[['id','t0','n3','n4']].copy()
    a["period"]=np.where(early,"early","recent")
    a["y4"]=y
    a["usgs4"],a["original4"],a["binary4"]=u,p0,p
    a["step_selection_excluded"]=deleted
    a["early_weights_recent"]=np.where(early,np.nan,prior)
    a["refined4"]=finer
    a["delta_nats"]=d=logscore(p,y)-logscore(u,y)
    # Counterfactual sensitivity for each originally negative week.
    a["gain_if_M4_instead"]=np.where(y==0,
        np.exp((d.sum()-d+logscore(p,1-y)-logscore(u,1-y))/len(d)),np.nan)
    a.to_csv(OUT/"active_cases.csv",index=False)
    cases={"all_active":np.ones(len(x),bool),"early":early,"recent":~early,
           "age48":x.age.eq(2).to_numpy(),"public_lead_300":(x.t0-x.index_time>=300000).to_numpy()}
    rows=[]
    for sub,mask in cases.items():
        models=dict(USGS=u,round29=p0,binary=p,delete_group_weights=deleted,refined=finer)
        if sub=="recent":
            models["early_weights"]=prior
        for key,risk in models.items():
            rows.append(row(key,risk[mask],y[mask],u[mask],groups[mask],sub))
    d=pd.DataFrame(rows)
    d.to_csv(OUT/"scores.csv",index=False)
    print(d.loc[(d.subset=="all_active")|(d.model.isin(["binary","early_weights"]))].round(5).to_string(index=False))
    print("counterfactual",a.gain_if_M4_instead.describe())
    print("accepted",(log.weight>0).sum(),"out of",len(log))


if __name__=="__main__":
    assess()
