"""Secondary consistency check. Never fit a model or select a reference by its results."""
import numpy as np
import pandas as pd
from pathlib import Path
from .bayes import predict
from .data import ROOT,EV,load,save,LEVELS,eligibility,check,loss
from .score import intervals
from .rank import pair_matrix
from escalation.climb import verify
E=EV/'archive_check'
STUDIES=('regional','adaptive','frontier','ranking')
def create():
    tables=[]
    for n,study in enumerate(STUDIES):
        folder=ROOT/'results'/study/'evaluation'
        verify(folder/'prediction_lock.json')
        f,h,p=[load(folder/(file+'.csv')) for file in ['issues','histories','forecasts']]
        check(f.id.equals(p.id) and f.n3.min()>=1 and (f.age==2).all(),'Alignment')
        r=predict(f,h)
        d=f[['region','disjoint']].copy()
        d['study']=study
        d['quarter']=pd.to_datetime(f.ms_time,unit='ms').dt.to_period('Q').astype(str)
        d[['below4','below5','below6']]=eligibility(f)
        for j,k in enumerate(LEVELS):
            d['frozen'+str(k)]=p['model'+str(k)]
            d['bayes'+str(k)]=r[:,j]
            if study=='ranking':
                check(np.allclose(r[:,j],p['bayes_rj'+str(k)],rtol=1e-11),'New test mismatch')
        verify(folder/'label_lock.json')
        labels=load(folder/'outcomes.csv')
        check(f.id.equals(labels.id),'Targets')
        d=d.join(labels[['y4','y5','y6']])
        tables.append(d)
    out=pd.concat(tables,ignore_index=True)
    out=out.iloc[np.random.default_rng(7261).permutation(len(out))].reset_index(drop=True)
    out.insert(0,'case',1+np.arange(len(out)))
    save(E/'paired.csv',out)
def assess():
    d=load(E/'paired.csv')
    regions=d.region.values
    units=sorted(d.region.unique())
    rows=[]
    for subset in ['all_records','disjoint',*STUDIES,*units]:
        mask=d.study.eq(subset)|d.region.eq(subset)
        if subset=='all_records':mask=np.ones(len(d),bool)
        if subset=='disjoint':mask=d.disjoint.values
        for k in LEVELS:
            active=d[mask&d['below'+str(k)]]
            if active.empty:continue
            y=active['y'+str(k)].values
            p=active[['frozen'+str(k),'bayes'+str(k)]].values
            L=loss(y[:,None],p)
            blocks=pd.factorize(active.region+active.quarter)[0]
            lo,hi,_,_=intervals(L,blocks)
            totals,num=pair_matrix(y==1,active.region.values,blocks,p)
            auc=num.sum((1,2))/totals.sum() if totals.sum() else [None,None]
            raw=L.mean(0)
            rows.append(dict(subset=subset,k=k,n=len(y),hits=y.sum(),frozen_loss=raw[0],bayes_loss=raw[1],
                frozen_expected=p[:,0].sum(),bayes_expected=p[:,1].sum(),
                reduction_pct=100*(1-raw[0]/raw[1]),low=lo[1],high=hi[1],
                frozen_within_auc=auc[0],bayes_within_auc=auc[1],pairs=int(totals.sum())))
    save(E/'comparisons.csv',pd.DataFrame(rows))
if __name__=='__main__':create();assess()
