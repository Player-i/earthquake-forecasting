"""Locked paired log-loss contrasts and ranking diagnostics. No model selection."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
from .evaluate import unlock,verify
from .panel import EV,LEVELS,save,load,check
from .features import eligibility,loss
DRAWS=20_000
def bootstrap(block,ours,ref):
    _,ix=np.unique(block,return_inverse=True)
    size=np.bincount(ix)
    rng=np.random.default_rng(370129)
    draws=rng.multinomial(len(size),np.full(len(size),1./len(size)),size=DRAWS)
    s=draws@np.column_stack([size,np.bincount(ix,weights=ours),np.bincount(ix,weights=ref)])
    dg=(s[:,2]-s[:,1])/s[:,0]
    pct=100*(1-s[:,1]/s[:,2])
    low,high=np.percentile(dg,[2.5,97.5])
    a,b=np.percentile(pct,[2.5,97.5])
    return dict(blocks=len(size),gain_low=low,gain_high=high,pct_low=a,pct_high=b)
def compare(target,f,models,blocks,sets):
    scores=[]; contrasts=[]; years=[]
    times=pd.to_datetime(f.ms_time,unit='ms',utc=True)
    for subset,subset_mask in sets.items():
        for j,k in enumerate(LEVELS):
            for task,mask in [('cross',eligibility(f)[:,j]),('any',np.ones(len(f),bool))]:
                include=mask & subset_mask
                y=f.loc[include,f'y{k}'].to_numpy()
                n=len(y); hits=int(y.sum())
                meta=dict(panel=target,subset=subset,task=task,k=k,n=n,hits=hits)
                if not n:
                    scores.append(dict(**meta,model='unavailable'))
                    continue
                possible=0<hits<n
                candidate=loss(y,f.loc[include,'model'+str(k)].to_numpy())
                for name in models:
                    p=f.loc[include,name+str(k)].to_numpy()
                    ell=loss(y,p)
                    scores.append(dict(**meta,model=name,expected=p.sum(),mean_p=p.mean(),observed=y.mean(),
                        loss=ell.mean(),brier=((p-y)**2).mean(),
                        auroc=roc_auc_score(y,p) if possible else None,
                        ap=average_precision_score(y,p) if possible else None,
                        hit_loss=ell[y==1].sum()/n,quiet_loss=ell[y==0].sum()/n))
                    if name=='model': continue
                    diff=ell-candidate
                    removed=(diff.sum()-diff.max())/(n-1) if n>1 else None
                    contrasts.append(dict(**meta,reference=name,our_loss=candidate.mean(),ref_loss=ell.mean(),
                        factor=ell.mean()/candidate.mean(),reduction_pct=100*diff.sum()/ell.sum(),
                        gain_nats=diff.mean(),gain_without_best=removed,hit_gain=diff[y==1].sum()/n,
                        quiet_gain=diff[y==0].sum()/n,two_classes=possible,
                        target_reached=possible and ell.mean()>=50*candidate.mean(),
                        **bootstrap(blocks[include],candidate,ell)))
                    for year in np.unique(times.dt.year.values[include]):
                        use=times.dt.year.values[include]==year
                        years.append(dict(**{**meta,'n':int(use.sum()),'hits':int(y[use].sum())},
                            reference=name,year=year,ours=candidate[use].mean(),reference_loss=ell[use].mean(),
                            gain=diff[use].mean()))
    return scores,contrasts,years
def run():
    unlock()
    verify(EV/'verification.json')
    tables=[[],[],[]]
    for panel in ('global','issued'):
        f=load(EV/f'{panel}.csv')
        pred=load(EV/f'{panel}_forecasts.csv')
        y=load(EV/f'{panel}_outcomes.csv')
        check(f.id.equals(y.id) and f.id.equals(pred.id),'Order')
        f=f.join(pred.drop(columns='id')).join(y.drop(columns='id'))
        sets={'main':np.ones(len(f),bool)}
        if panel=='global':
            models=['model','temporal','spatial','calibrated','omori']
            dt=pd.to_datetime(f.ms_time,unit='ms',utc=True)
            blocks=(dt.dt.year*4+dt.dt.quarter).to_numpy()
            sets.update(disjoint=f.disjoint.values,early=f.segment.eq('early').values,late=f.segment.eq('late').values)
        else:
            models=['model','usgs','spatial','omori']
            blocks=f.id.values
        for result,rows in zip(tables,compare(panel,f,models,blocks,sets)):
            result.extend(rows)
    for name,rows in zip(['scores','comparisons','years'],tables):
        save(EV/(name+'.csv'),pd.DataFrame(rows))
if __name__=='__main__': run()
