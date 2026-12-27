"""Paired network-quarter and joint calendar-quarter uncertainty without model tuning."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from .evaluate import verify,FREEZE,VERIFY
from .search import verify_model
from .data import EV,NEW as REGIONS,LEVELS,eligibility,load,save,loss,check
MODELS=('model','anchor','previous','regional','temporal','calibrated','context_etas','full_etas','full_parent','spatial','local_marks','generic_rj')
DRAWS=20000
def intervals(L,group):
    counts,idx=np.unique(group,return_inverse=True)
    b=len(counts)
    rng=np.random.default_rng(2493)
    mass=np.vstack([np.bincount(idx,weights=p) for p in L.T]).T
    draws=rng.multinomial(b,np.full(b,1./b),size=DRAWS)
    z=draws@mass
    pct=100*(1-z[:,:1]/z)
    lo,hi=np.percentile(pct,[2.5,97.5],axis=0)
    # Worst gain remaining when the most favorable block by total log score is removed.
    diffs=mass-mass[:,:1]
    best=diffs.argmax(axis=0)
    n=len(L)-np.bincount(idx)[best]
    rest=(diffs.sum(axis=0)-diffs.max(axis=0))/np.maximum(n,1)
    return lo,hi,rest,b
def run():
    verify_model()
    verify(FREEZE);verify(VERIFY)
    f=load(EV/'issues.csv')
    y=load(EV/'outcomes.csv')
    p=load(EV/'forecasts.csv')
    check(f.id.equals(p.id) and f.id.equals(y.id),'File order')
    below=eligibility(f)
    dt=pd.to_datetime(f.ms_time,unit='ms',utc=True)
    time=(dt.dt.year*4+dt.dt.quarter).to_numpy()
    nets=pd.factorize(f.region)[0]
    blocks=nets*100000+time
    sets=dict(pooled=np.ones(len(f),bool),disjoint=f.disjoint.values)
    sets.update({k:f.region.eq(k).values for k in REGIONS})
    sets['Indonesia2021']=(f.region.eq('Indonesia') & (f.year>=2021)).values
    scores=[]; pairs=[]; macro=[]
    for j,k in enumerate(LEVELS):
        tasks={'cross':below[:,j],'any':np.ones(len(f),bool)}
        if k==5: tasks['four_to_five']=below[:,1]&~below[:,0]
        for task,risk in tasks.items():
            for subset,mask in sets.items():
                keep=mask&risk
                obs=y['y'+str(k)].values[keep]
                pp=p[[name+str(k) for name in MODELS]].values[keep]
                n=len(obs)
                meta=dict(subset=subset,task=task,k=k,n=n,hits=obs.sum())
                if not n:
                    scores.append(dict(**meta,model='unavailable'))
                    continue
                L=loss(obs[:,None],pp)
                lo,hi,trim,groups=intervals(L,blocks[keep])
                if subset in REGIONS: l2,h2=lo,hi
                else: l2,h2,_,_=intervals(L,time[keep])
                ll=L.mean(axis=0)
                pos=0<obs.sum()<n
                if subset=='pooled':
                    balanced=np.mean([L[nets[keep]==i].mean(axis=0) for i in np.unique(nets[keep])],axis=0)
                    for idx,name in enumerate(MODELS):
                        macro.append(dict(task=task,k=k,networks=len(np.unique(nets[keep])),model=name,
                          loss=balanced[idx],reduction_pct=100*(1-balanced[0]/balanced[idx])))
                for idx,name in enumerate(MODELS):
                    q=pp[:,idx]
                    scores.append(dict(**meta,model=name,loss=ll[idx],brier=np.mean((q-obs)**2),
                        expected=q.sum(),mean_p=q.mean(),rate=obs.mean(),
                        ap=average_precision_score(obs,q) if pos else None,
                        auroc=roc_auc_score(obs,q) if pos else None))
                    if idx:
                        diff=L[:,idx]-L[:,0]
                        pairs.append(dict(**meta,reference=name,our_loss=ll[0],ref_loss=ll[idx],
                            factor=ll[idx]/ll[0],reduction_pct=100*(1-ll[0]/ll[idx]),
                            gain=diff.mean(),hit_gain=diff[obs==1].sum()/n,quiet_gain=diff[obs==0].sum()/n,
                            blocks=groups,pct_low=lo[idx],pct_high=hi[idx],
                            calendar_low=l2[idx],calendar_high=h2[idx],without_best_block=trim[idx],
                            two_classes=pos,achieved=pos and ll[idx]>=50*ll[0]))
    for name,rows in [('scores',scores),('comparisons',pairs),('equal_networks',macro)]:
        save(EV/(name+'.csv'),pd.DataFrame(rows))
if __name__=='__main__': run()
