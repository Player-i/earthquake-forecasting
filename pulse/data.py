"""Forward development inputs and independent scoring sources."""
import numpy as np
import pandas as pd
import os,json
from pathlib import Path
from switch import data as source
from switch.data import (DAY,R,ROOT,PS,YS,RS,LEVELS,valid,save,load,check,labels,old,epoch,sha,
        loss,binary,eligibility,verify_separation,xyz,context,sequences,extras,dynamic,summary,NETS,
        verify_prior,prev,temporal)
from limits import data as previous
from limits.data import cases,BASE
HERE=ROOT/'pulse'
DEV=ROOT/'results/pulse/dev'
EV=DEV.parent/'evaluation'

# All boundaries determined from development coverage only.
BOXES={'Caribbean':(10,23,-80,-57),'Caucasus':(35,46,45.1,58),
       'Iran':(22,34.9,45,65),'Pamir':(27,45,65.1,74.9),
       'RedSea':(0,21.9,30,45),'Levant':(26,34.9,29.1,44),
       'Alaska':(47,72,-179.98,-141.01),'CentralUS':(33.1,47,-108,-83)}
NEW={name:('archive/emsc',box,2000,2017,2023) for name,box in BOXES.items()}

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
    window=c[c.t.between(epoch(start if test else lo),stop-1)].reset_index(drop=True)
    try:
        f,h=sequences(window,stop)
    except AttributeError as err:
        # The inherited empty output has no columns. Only accept that exact case.
        if not test or err.name!='ms_time' or not isinstance(err.obj,pd.DataFrame) or err.obj.shape!=(0,0):
            raise
        return pd.DataFrame(),pd.DataFrame()
    delta=np.radians(np.minimum(f.lat-s,n-f.lat))
    dx=np.radians(np.minimum(f.lon-w,e-f.lon))
    keep=np.minimum(delta,np.arcsin(np.sin(dx)*np.cos(np.radians(f.lat))))*R>f.radius
    f=f[keep].reset_index(drop=True)
    f['region']=net
    return f,h[h.id.isin(f.id)].reset_index(drop=True)
def local():
    assert_disjoint()
    known=json.loads((previous.DEV/'sources.json').read_text())['WestAtlantic']
    save(DEV/'sources.json',{n:known for n in NEW})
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
def assert_disjoint():
    from ranking import data as ranked
    prior=[previous.NEW,source.NEW,ranked.NEW,prev.NEW,prev.earlier.NEW,old.REGIONS]
    footprints=[(n,r[1]) for layer in prior for n,r in layer.items()]
    for key,first in BOXES.items():
        a,b,w,e=first
        for net,second in list(BOXES.items())+footprints:
            if key==net:continue
            i,j,u,v=second
            check(a>j or i>b or w>v or u>e,'Overlapping region '+key+' '+net)
if __name__=='__main__':local()
