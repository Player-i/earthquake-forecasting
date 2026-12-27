"""Regional catalog screen on disjoint 48-hour histories and seven-day windows."""
from pathlib import Path
import os,json
import numpy as np
import pandas as pd
from escalation import panel as old
from escalation.panel import (ROOT,DAY,HOUR,R,epoch,sha,save,load,check,LEVELS,PS,YS,
                               verify_separation,labels)
from escalation.features import features,eligibility,valid,loss
from renewal.data import binary
from escalation.temporal import FOLDS
BASE=Path(os.environ.get('QUAKE_WORKDIR','.'))/'regional'
HERE=ROOT/'regional'
DEV=ROOT/'results/regional/dev'
EV=DEV.parent/'evaluation'
REGIONS={
  'Japan': ('japan',(25,47,123,150),'2023-12-31'),
  'Taiwan': ('pacific',(21,26,119,123),'2026-01-01'),
  'Greece': ('italy/greece',(33,42,19,29),'2026-01-01'),
  'Italy': ('italy',(36,47,6,19),'2026-01-01'),
  'Mexico': ('mx',(12,33,-119,-86),'2025-09-01')}
def source(region,test):
    return BASE/REGIONS[region][0]/('test.parquet' if test else 'train.parquet')
def end(region,test):
    return int(pd.Timestamp(REGIONS[region][2],tz='UTC').value//10**6) if test else epoch(2017)-28*DAY
def inventory():
    return {r:{s:sha(source(r,s=='test')) for s in ['train','test']} for r in REGIONS}
def catalog(region,test=False):
    p=source(region,test)
    hashes=json.loads((DEV/'sources.json').read_text())[region]
    check(sha(p)==hashes['test' if test else 'train'],'Source '+region)
    x=pd.read_parquet(p)
    x['id']=region+'/'+x.id.astype(str)
    s,n,w,e=REGIONS[region][1]
    x=x[x.t.between(epoch(2017 if test else 2000),end(region,test)-1)&x.lat.between(s,n)&x.lon.between(w,e)
          &x.depth.between(-5,700)&x.mag.ge(2.95)].sort_values(['t','id'],ignore_index=True)
    check(x.id.is_unique and x.notna().all().all() and x.mag.lt(10).all(),'Invalid source')
    x['time']=pd.to_datetime(x.t,unit='ms',utc=True)
    return x
def contained(f,region):
    s,n,w,e=REGIONS[region][1]
    a=np.radians(f.lat.values)
    delta_lat=np.radians(np.minimum(f.lat.values-s,n-f.lat.values))
    delta_lon=np.radians(np.minimum(f.lon.values-w,e-f.lon.values))
    return np.minimum(delta_lat,np.arcsin(np.sin(delta_lon)*np.cos(a)))*R>f.radius.values
def sequences(x,region,test):
    f,h=old.sequences(x,end(region,test))
    f=f[contained(f,region)].reset_index(drop=True)
    f['region']=region
    return f,h[h.id.isin(f.id)].copy()
def inputs(f,h):
    z=features(f,h)
    z['net']=f.region.map({r:i for i,r in enumerate(REGIONS)}).values
    h=h.reset_index(drop=True).copy()
    h['day']=h.ms/DAY
    h['tbin']=np.minimum(7,h.ms//(DAY//4))
    h['n35']=h.mag.ge(3.45)
    h['n45']=h.mag.ge(4.45)
    g=h.groupby('id',sort=False)
    q=g.agg(first=('day','min'),minmag=('mag','min'),n35=('n35','sum'),n45=('n45','sum'))
    q['sdmag']=g.mag.std(ddof=0)
    peak=h.loc[g.mag.idxmax()].set_index('id')
    q['peakday']=peak.day
    q['peakr']=peak.r
    q['dr']=g.r.last()-g.r.first()
    q['drift']=g.mag.last()-g.mag.first()
    q['conc']=h.groupby(['id','tbin']).size().pow(2).groupby(level=0).sum()/g.size()**2
    out=z.join(q.loc[f.id].reset_index(drop=True))
    check(np.isfinite(out.values).all(),'Inputs')
    return out
def get():
    f,h,a,y=[load(DEV/(s+'.csv')) for s in ('train','history','after','outcomes')]
    check(y.id.equals(f.id) and np.array_equal(binary(y.maximum.values),y[YS].values),'Label mismatch')
    return f,h,a,inputs(f,h),y.maximum.values
def build():
    save(DEV/'sources.json',inventory())
    panels=[]; hist=[]; future=[]; labs=[]
    for region in REGIONS:
        x=catalog(region)
        f,h=sequences(x,region,False)
        a,y=labels(x,f)
        q=a.merge(f[['id','ms_time','t0']],on='id',validate='m:1')
        y['maximum']=q[q.ms+q.ms_time>=q.t0].groupby('id').mag.max().reindex(f.id).fillna(0.).values
        panels.append(f);hist.append(h);future.append(a);labs.append(y)
        print(region,len(x),len(f),y[YS].sum().values,(y[YS].values*eligibility(f)).sum(axis=0),flush=True)
    f=pd.concat(panels,ignore_index=True)
    check(f.id.is_unique,'Duplicate IDs')
    for key,items in [('train',panels),('history',hist),('after',future),('outcomes',labs)]:
        save(DEV/(key+'.csv'),pd.concat(items,ignore_index=True))
    get()
if __name__=='__main__': build()
