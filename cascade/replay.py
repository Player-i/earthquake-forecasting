"""Make and verify forecast files before deriving weekly labels. Never train on this data."""
import sys
import pandas as pd
import numpy as np
from escalation.evaluate import disjoint
from .data import (HERE,DEV,EVAL,WINDOWS,save,load,hashes,verify,check,screen,catalogs,labels,
                   eligibility,verify_separation,DAY,pulse)
from . import frozen
def paths(tag):
    check(tag in ('replication','transfer'),'Tag')
    r=EVAL/tag
    return r,r/'predictions.json',r/'labels.json'
def build(tag,cats):
    earlier=EVAL/'overlap_geometry.csv'
    if not earlier.exists():save(earlier,load(pulse.old.EV/'overlap_geometry.csv'))
    previous=load(earlier)
    ff=[];hh=[]
    for site,c in cats.items():
        for lo,hi in WINDOWS.get(site,WINDOWS['emsc']):
            f,h=screen(site,c,lo,hi)
            if not len(f):continue
            f=f[eligibility(f)[:,1]].reset_index(drop=True)
            if not len(f): continue
            f['disjoint']=disjoint(f,previous)
            ff.append(f)
            hh.append(h[h.id.isin(f.id)])
    f=pd.concat(ff,ignore_index=True)
    h=pd.concat(hh,ignore_index=True)
    check(f.id.is_unique and (f.cat_end==f.ms_time+2*DAY).all() and (f.t0>f.cat_end).all() and
          (f.t1==f.t0+7*DAY).all() and eligibility(f)[:,1].all(),'Forecast clock or sample')
    verify_separation(f.sort_values('ms_time',ignore_index=True))
    return f,h
def predict(tag,f,h,c):
    x=frozen.forecast(f,h,c)
    out=f[['id','region','disjoint']].copy()
    out['quarter']=pd.to_datetime(f.ms_time,unit='ms').dt.to_period('Q').astype(str)
    out['single']=f.n3.eq(1)
    out['base']=x.base5
    out['chain']=x.chain5
    if tag=='transfer':
        from .search import issue
        out['candidate']=issue(x)
    return out
def run(tag):
    root,pin,release=paths(tag)
    check(not release.exists() and not pin.exists(),'Already evaluated')
    files=[DEV/(tag+'_sources.json'),frozen.FIX,HERE/'data.py',HERE/'replay.py',HERE/'frozen.py',
           HERE/'PROTOCOL.md',HERE/'score.py']
    if tag=='transfer':
        from .search import LOCK,verify_model
        verify_model()
        files.append(LOCK)
    cats=catalogs(tag)
    f,h=build(tag,cats)
    forecast=predict(tag,f,h,cats)
    save(root/'issues.csv',f)
    save(root/'history.csv',h)
    save(root/'probs.csv',forecast)
    files+=[root/(name+'.csv') for name in ['issues','history','probs']]+[EVAL/'overlap_geometry.csv']
    save(pin,dict(hashes=hashes(files)))
    print(tag,len(f),'eligible cases',int(f.disjoint.sum()),'outside earlier geometry',flush=True)
def replay(tag):
    root,pin,_=paths(tag)
    verify(pin)
    cats=catalogs(tag)
    f,h=build(tag,cats)
    for table,name in [(f,'issues'),(h,'history'),(predict(tag,f,h,cats),'probs')]:
        pd.testing.assert_frame_equal(table,load(root/(name+'.csv')),check_exact=True)
    # Physically remove all post-cutoff events on the first case per population.
    one=f.groupby('region',sort=False).head(1).iloc[::-1].reset_index(drop=True)
    stop=dict(zip(one.region,one.cat_end))
    c={k:v[v.t<=stop[k]].reset_index(drop=True) for k,v in cats.items() if k in stop}
    q=predict(tag,one,h[h.id.isin(one.id)].reset_index(drop=True),c)
    ref=load(root/'probs.csv').set_index('id').loc[one.id].reset_index()
    pd.testing.assert_frame_equal(q,ref,atol=1e-10,rtol=1e-8)
    print(tag,'reproduced',len(f),'forecasts and',len(q),'truncated histories',flush=True)
def outcomes(tag):
    root,pin,release=paths(tag)
    check(not release.exists(),'Labels already computed')
    verify(pin)
    f=load(root/'issues.csv')
    p=load(root/'probs.csv')
    c=catalogs(tag)
    y=pd.concat([labels(c[n],g)[1] for n,g in f.groupby('region',sort=False)],ignore_index=True)
    check(y.id.equals(f.id) and y.id.equals(p.id),'Label alignment')
    p['y']=y.y5
    p=p.drop(columns='id').iloc[np.random.default_rng(75311).permutation(len(p))].reset_index(drop=True)
    p.insert(0,'case',np.arange(1,len(p)+1))
    save(root/'anonymous.csv',p)
    save(release,dict(hashes=hashes([pin,root/'anonymous.csv'])))
if __name__=='__main__':
    tag=sys.argv[1]
    run(tag);replay(tag);outcomes(tag)
