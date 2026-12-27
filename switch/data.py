"""Out-of-time development table and site catalog inputs."""
from ranking.data import (DAY,R,ROOT,PS,YS,RS,LEVELS,valid,save,load,check,labels,old,epoch,sha,
        loss,binary,eligibility,verify_separation,xyz,context,sequences,extras,dynamic,summary,NETS,
        verify_prior,prev,temporal)
from ranking import data as base
from .features import attach
from pathlib import Path
import numpy as np
import pandas as pd
import json,os
BASE=Path(os.environ['QUAKE_WORKDIR'])/'switch'
HERE=ROOT/'switch'
DEV=ROOT/'results/switch/dev'
EV=DEV.parent/'evaluation'
def development():
    verify_prior()
    f,x,y=base.cases()
    z=attach({n:prev.raw(n) for n in NETS},f)
    check(f.t1.max()<=epoch(2017)-28*DAY and np.array_equal(z[['tBin'+str(i) for i in range(8)]].sum(1),f.n3),'time')
    save(DEV/'evidence.csv',f[['id']].join(z))
    print('Training rows',len(z),len(list(z)),flush=True)
def cases():
    f,x,y=base.cases()
    z=load(DEV/'evidence.csv')
    check(z.id.equals(f.id),'Development alignment')
    return f,x.join(z.drop(columns='id')),y

# Monday or other weekday boundaries are irrelevant. Only complete UTC days count.
JMA=BASE.parent/'regional/japan'
NEW={'Iceland':('iceland',(62,68,-26,-12),2000,2017,'2023-01-01'),
     'Daily':('daily',(25,47,123,150),2000,2024,'2026-11-30'),
     'Ryukyu':('south',(21,25,123,130),2000,2017,'2023-12-31')}
def raw(net,test=False):
    _,(s,n,w,e),lo,start,end=NEW[net]
    inputs=[JMA/('test.parquet' if test else 'train.parquet')]
    if net=='Daily' and test:inputs.append(BASE/'daily/provisional.parquet')
    if net=='Iceland': inputs=[BASE/'iceland'/('test.parquet' if test else 'train.parquet')]
    checks=json.loads((DEV/'sources.json').read_text())
    if net=='Iceland':checks=json.loads((DEV/'iceland_sources.json').read_text())
    tables=[]
    for path in inputs:
        check(sha(path)==checks[str(path.relative_to(BASE.parent))],'Data checksum')
        tables.append(pd.read_parquet(path))
    x=pd.concat(tables,ignore_index=True)
    x=x[x.lat.between(s,n)&x.lon.between(w,e)&x.depth.between(-5,700)&x.mag.ge(2.95)].copy()
    if net=='Iceland':x=x[(x.lat<n)&(x.lon<e)]
    # The two JMA extracts meet at 2023-12-31 15:00 UTC.
    x=x[x.t.between(epoch(2017 if test else lo),(int(pd.Timestamp(end,tz='UTC').value//1000000)
                    if test else epoch(2017))-1)].copy()
    x['time']=pd.to_datetime(x.t,unit='ms',utc=True)
    x['id']=net+'/'+x.id.astype(str)
    check(x.id.is_unique and x.notna().all().all() and x.mag.lt(10).all(),'Catalog fields')
    return x.sort_values(['t','id'],ignore_index=True)
def screen(net,test=False):
    c=raw(net,test)
    _,(s,n,w,e),lo,start,end=NEW[net]
    stop=int(pd.Timestamp(end,tz='UTC').value//1000000) if test else epoch(2017)-28*DAY
    f,h=sequences(c[c.t.between(epoch(start if test else lo),stop-1)].reset_index(drop=True),stop)
    a=np.radians(f.lat.values)
    dy=np.radians(np.minimum(f.lat.values-s,n-f.lat.values))
    dx=np.radians(np.minimum(f.lon.values-w,e-f.lon.values))
    f=f.loc[np.minimum(dy,np.arcsin(np.sin(dx)*np.cos(a)))*R>f.radius.values].reset_index(drop=True)
    f['region']=net
    return f,h[h.id.isin(f.id)].reset_index(drop=True)
def local():
    files=[JMA/'train.parquet',JMA/'test.parquet',BASE/'daily/provisional.parquet']
    save(DEV/'sources.json',{str(p.relative_to(BASE.parent)):sha(p) for p in files})
    save(DEV/'iceland_sources.json',{'switch/iceland/'+n:sha(BASE/'iceland'/n) for n in ['train.parquet','test.parquet']})
    for net in NEW:
        proxies={'Japan':1.}
        if net=='Daily':
            info=json.loads((old.DEV/'Japan.json').read_text())['2017']
            count=int((load(old.DEV/'train.csv').region=='Japan').sum())
        else:
            f,h=screen(net)
            a,_=labels(raw(net),f)
            info=temporal.fit(temporal.records(f,h,a))
            count=len(f)
            if net=='Iceland':
                matrix=np.stack([summary(prev.raw(n)) for n in NETS])
                score=np.sqrt((((matrix-summary(raw(net)))/np.maximum(.03,matrix.std(0)))**2).mean(1))
                select=np.argsort(score)[:3]
                weights=np.exp(-score[select])
                proxies={NETS[k]:float(w) for k,w in zip(select,weights/weights.sum())}
        save(DEV/(net+'.json'),dict(proxies=proxies,params=info,n=count))
        print(net,count,info['events'],info['n'],flush=True)
if __name__=='__main__':
    development()
    local()
