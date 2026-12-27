"""Forward development inputs and independent scoring sources."""
import numpy as np
import pandas as pd
import os,json
from pathlib import Path
from switch import data as source
from switch.data import (DAY,R,ROOT,PS,YS,RS,LEVELS,valid,save,load,check,labels,old,epoch,sha,
        loss,binary,eligibility,verify_separation,xyz,context,sequences,extras,dynamic,summary,NETS,
        verify_prior,prev,temporal)
from .features import attach
BASE=Path(os.environ.get('QUAKE_WORKDIR','/workspace/quake-work'))/'limits'
HERE=ROOT/'limits'
DEV=ROOT/'results/limits/dev'
EV=DEV.parent/'evaluation'
def development():
    verify_prior()
    f,x,y=source.cases()
    z=attach({n:prev.raw(n) for n in NETS},f)
    check(f.t1.max()<=epoch(2017)-28*DAY and len(f)==len(z),'training')
    save(DEV/'availability.csv',f[['id']].join(z))
    print(len(f),'training issues',len(list(z)),'new features')
def cases():
    f,x,y=source.cases()
    z=load(DEV/'availability.csv')
    check(z.id.equals(f.id),'Development alignment')
    return f,x.join(z.drop(columns='id')),y

# Six predeclared disjoint scoring populations. Ranges end at Jan 1 UTC, exclusive.
NEW={'Argentina':('latin',(-36,-21,-70,-62),2011,2024,2026),
     'Australia':('other',(-45,-12,110,155),2000,2017,2023),
     'Canada':('archive/nrcan',(47,70,-141,-112),2000,2017,2023),
     'NorthCalifornia':('archive/ncedc',(39,43,-129,-118),2000,2021,2023),
     'WestAtlantic':('archive/emsc',(26,46,-33,5.9),2000,2017,2023),
     'Balkans':('archive/emsc',(42,49,19,30),2000,2017,2023)}

def path(net,test=False):
    return BASE/NEW[net][0]/('test.parquet' if test else 'train.parquet')
def raw(net,test=False):
    p=path(net,test)
    check(sha(p)==json.loads((DEV/'sources.json').read_text())[net][int(test)],'Changed source')
    _,(s,n,w,e),lo,start,end=NEW[net]
    x=pd.read_parquet(p)
    x=x[x.lat.between(s,n)&x.lon.between(w,e)&x.depth.between(-5,700)&x.mag.ge(2.95)].copy()
    x['id']=net+'/'+x.id.astype(str)
    x['time']=pd.to_datetime(x.t,unit='ms',utc=True)
    check(x.id.is_unique and x.notna().all().all() and x.mag.lt(10).all() and
        x.t.between(epoch(2017 if test else lo),epoch(end if test else 2017)-1).all(),'Source times')
    return x.sort_values(['t','id'],ignore_index=True)
def screen(net,test=False):
    c=raw(net,test)
    _,(s,n,w,e),lo,start,end=NEW[net]
    stop=epoch(end) if test else epoch(2017)-28*DAY
    f,h=sequences(c[c.t.between(epoch(start if test else lo),stop-1)].reset_index(drop=True),stop)
    delta=np.radians(np.minimum(f.lat-s,n-f.lat))
    dx=np.radians(np.minimum(f.lon-w,e-f.lon))
    keep=np.minimum(delta,np.arcsin(np.sin(dx)*np.cos(np.radians(f.lat))))*R>f.radius
    f=f[keep].reset_index(drop=True)
    f['region']=net
    return f,h[h.id.isin(f.id)].reset_index(drop=True)
def local():
    save(DEV/'sources.json',{n:[sha(path(n,t)) for t in (False,True)] for n in NEW})
    matrix=np.stack([summary(prev.raw(n)) for n in NETS])
    for net in NEW:
        c=raw(net)
        f,h=screen(net)
        a,_=labels(c,f)
        info=temporal.fit(temporal.records(f,h,a))
        score=np.sqrt((((matrix-summary(c))/np.maximum(.03,matrix.std(0)))**2).mean(1))
        select=np.argsort(score)[:3]
        weights=np.exp(-score[select]); weights/=weights.sum()
        proxies={NETS[k]:float(w) for k,w in zip(select,weights)}
        save(DEV/(net+'.json'),dict(proxies=proxies,params=info,n=len(f)))
        print(net,'Local fit',len(f),info['events'],info['n'],flush=True)
if __name__=='__main__':development();local()
