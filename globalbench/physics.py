"""Fit ETAS only to development event histories and outcomes."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from . import etas
from .catalog import OUT,DAY,epoch,save,load,check

CUTS={'A':2.95,'B':1.95,'C':.95}
FOLDS=[2009,2011,2013,2015]
FINAL=2017

def fold(x,year):
    u=(x.year<year)&(x.t1+28*DAY<=epoch(year))
    v=(x.year>=year)&(x.year<year+2)
    check(not (u&v).any() and u.any() and x.t1.max()+28*DAY<=epoch(FINAL),'Wrong fit calendar')
    if year!=FINAL:
        check(x.loc[u,'t1'].max()+28*DAY<=x.loc[v,'ms_time'].min(),'Immature training outcomes')
    else:
        check(u.all(),'Incomplete final training set')
    return np.flatnonzero(u),np.flatnonzero(v)

def events(name,cut):
    a=load(name)
    a=a[a.mag>=cut].copy()
    a['day']=a.ms/DAY
    return {key:part[['day','mag']].values for key,part in a.groupby('id',sort=False)}

def records(mode,cut):
    x=load(mode+'.csv')
    obs=events(mode+'_history.csv',cut)
    check(set(obs)==set(x.id),'Missing active histories')
    ans=[dict(mag=r.mag,start=r.start,obs=obs[r.id]) for r in x.itertuples()]
    if mode=='train':
        a=events('after.csv',cut)
        check(set(a)<=set(obs),'Unknown sequence')
        for i,r in enumerate(x.itertuples()):
            arr=a.get(r.id,np.empty((0,2)))
            check(((arr[:,0]>=r.start)&(arr[:,1]>=3.95)).any()==r.y,'Wrong train target')
            ans[i]['after']=arr
    return x,ans

def fit(key):
    cut=CUTS[key]
    x,seq=records('train',cut)
    out={}
    for yr in FOLDS+[FINAL]:
        u,v=fold(x,yr)
        info=etas._fit([seq[j] for j in u],cut)
        check(info['converged'],'Nonconverged ETAS')
        # No held-year event stream or labels in prediction.
        use=np.sort(np.r_[u,v])
        pred=etas._predict([{n:seq[j][n] for n in ('mag','start','obs')} for j in use],cut,info)
        out[str(yr)]=dict(info=info,cut=cut,nfit=len(u),nval=len(v),
                         last_training_end=int(x.t1.iloc[u].max()))
        import pandas as pd
        save(f'fit_{key}_{yr}.csv',pd.DataFrame({'id':x.id.iloc[use],'base':pred}))
        print(key,yr,len(u),len(v),info['converged'],info['pairs_used'],flush=True)
    save('fit_'+key+'.json',out)

def apply(key):
    cut=CUTS[key]
    x,seq=records('test',cut)
    doc=json.loads((OUT/f'fit_{key}.json').read_text())[str(FINAL)]
    check(doc['last_training_end']+28*DAY<=x.ms_time.min() and doc['cut']==cut,'Unsafe forecast')
    return etas._predict(seq,cut,doc['info'])

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool: list(pool.map(fit,CUTS))
