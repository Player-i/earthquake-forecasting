"""Eight-network development set and separate, unseen local-network issues."""
import os,json
import numpy as np
import pandas as pd
from regional import panel as old
from regional.panel import (ROOT,DAY,R,PS,YS,LEVELS,check,save,load,sha,valid,loss,labels,
                            binary,eligibility,epoch,FOLDS,verify_separation)
from escalation.panel import sequences
from globalbench.catalog import xyz
BASE=old.BASE.parent/'adaptive'
HERE=ROOT/'adaptive'
DEV=ROOT/'results/adaptive/dev'
EV=DEV.parent/'evaluation'
NEW={
    'Chile':('chile',(-56,-17,-77,-65),2024),
    'NewZealand':('nz',(-48,-33,165,180),2025),
    'Turkey':('turkey',(35,42,29,45),2025)
}
NETS=tuple(old.REGIONS)+tuple(NEW)
def path(net,test):
    return BASE/NEW[net][0]/('test.parquet' if test else 'train.parquet')
def raw(net,test=False):
    if net not in NEW:
        check(not test,'Earlier tests may never be read')
        return old.catalog(net)
    p=path(net,test)
    check(sha(p)==json.loads((DEV/'sources.json').read_text())[net][int(test)],'Source '+net)
    f=pd.read_parquet(p)
    _,(s,n,w,e),end=NEW[net]
    lo,hi=(2017,end) if test else (2000,2017)
    f=f.loc[f.lat.between(s,n)&f.lon.between(w,e)&f.depth.between(-5,700)&f.mag.ge(2.95)].copy()
    f['id']=net+'/'+f.id.astype(str)
    check(f.id.is_unique and f.notna().all().all() and f.mag.lt(10).all() and
          f.t.between(epoch(lo),epoch(hi)-1).all(),'Catalog '+net)
    f['time']=pd.to_datetime(f.t,unit='ms',utc=True)
    return f.sort_values(['t','id'],ignore_index=True)
def screen(net,test=False):
    c=raw(net,test)
    _,(s,n,w,e),end=NEW[net]
    stop=epoch(end) if test else epoch(2017)-28*DAY
    f,h=sequences(c[c.t.lt(stop)].reset_index(drop=True),stop)
    lat=np.radians(f.lat.values)
    tolat=np.radians(np.minimum(f.lat.values-s,n-f.lat.values))
    tolon=np.radians(np.minimum(f.lon.values-w,e-f.lon.values))
    ok=np.minimum(tolat,np.arcsin(np.sin(tolon)*np.cos(lat)))*R>f.radius.values
    # Gaps at Chilean year boundaries in the training source. Exclude any crossing window.
    if net=='Chile':
        dates=pd.to_datetime(f.t1-1,unit='ms',utc=True).dt
        ok &= (f.year>=2002)&(f.year==dates.year)&~((dates.month==12)&(dates.day==31))
    f=f[ok].reset_index(drop=True)
    f['region']=net
    return f,h[h.id.isin(f.id)].copy()
def context(c,f):
    """All counts use [seed-730d, seed), even if the raw catalog extends further."""
    t=c.t.values
    check(np.all(np.diff(t)>=0),'Catalog unsorted')
    coords=xyz(c.lat,c.lon)
    m=c.mag.values
    pos=xyz(f.lat,f.lon)
    ms=f.ms_time.values
    starts,ends,short=np.searchsorted(t,[ms-730*DAY,ms,ms-30*DAY])
    cutoffs=(2*R*np.sin(np.asarray([100.,300.])/(2*R)))**2
    thresholds=np.array([2.95,3.45,3.95,4.45,4.95,5.95])
    sums=np.cumsum(np.vstack([np.zeros(7),np.column_stack([m[:,None]>=thresholds,m])]),axis=0)
    data=[]
    for a,b,u,point in zip(starts,ends,short,pos):
        diff=R*(coords[a:b]-point)
        dist=np.einsum('ij,ij->i',diff,diff)
        r=[]
        for limit in cutoffs:
            keep=dist<=limit
            subset=m[a:b][keep]
            r.extend((subset[:,None]>=thresholds).sum(0))
            r.extend([subset.mean() if subset.size else 3.,keep[u-a:].sum()])
        total=sums[b]-sums[a]
        r.extend(total[:6])
        r.extend([total[6]/total[0] if total[0] else 3., b-u])
        data.append(r)
    return pd.DataFrame(data,columns=[s+k for s in ('local','wide','netall') for k in ('3','35','4','45','5','6','avg','30d')])
def inputs(f,h,test):
    # Old encoder requires a known name. Replace the index immediately below.
    x=old.inputs(f.assign(region='Japan'),h)
    x['net']=f.region.map(dict(zip(NETS,range(8)))).values
    v=[]
    for net,part in f.groupby('region',sort=False):
        c=raw(net)
        if test:
            check(net in NEW,'Contaminated evaluation')
            c=pd.concat([c,raw(net,True)],ignore_index=True)
        q=context(c,part)
        q.index=part.index
        v.append(q)
    x=x.join(pd.concat(v).loc[f.index].reset_index(drop=True))
    check(np.isfinite(x.values).all(),'Missing input')
    return x
def train():
    save(DEV/'sources.json',{n:[sha(path(n,b)) for b in [False,True]] for n in NEW})
    tr,hi,af,_,_=old.get()
    terms=[[tr],[hi],[af],[load(old.DEV/'outcomes.csv')]]
    for net in NEW:
        f,h=screen(net)
        a,y=labels(raw(net),f)
        q=a.merge(f[['id','ms_time','t0']],on='id',validate='m:1')
        y['maximum']=q[q.ms+q.ms_time>=q.t0].groupby('id').mag.max().reindex(f.id).fillna(0.).values
        print(net,len(f),y[YS].sum().values,(y[YS].values*eligibility(f)).sum(axis=0),flush=True)
        for part,row in zip(terms,[f,h,a,y]): part.append(row)
    f,h,a,y=[pd.concat(part,ignore_index=True) for part in terms]
    check(f.id.is_unique and f.id.equals(y.id) and f.t1.max()<=epoch(2017)-28*DAY,'Training alignment')
    verify_separation(f.sort_values('ms_time',ignore_index=True))
    for name,item in [('train',f),('history',h),('after',a),('outcomes',y)]: save(DEV/(name+'.csv'),item)
    save(DEV/'features.csv',inputs(f,h,False))
def get():
    f,h,a,y,x=[load(DEV/(s+'.csv')) for s in ('train','history','after','outcomes','features')]
    check(f.id.equals(y.id) and len(x)==len(f) and np.array_equal(binary(y.maximum.values),y[YS].values),'Development rows')
    return f,h,a,x,y.maximum.values
if __name__=='__main__': train()
