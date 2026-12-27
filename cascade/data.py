"""Separate acquisition, site calibration, and chronological evaluation inputs."""
import os,json
from pathlib import Path
import numpy as np
import pandas as pd
from pulse import data as pulse
from pulse.data import (ROOT,NETS,DAY,R,epoch,check,labels,save,load,sha,eligibility,verify_separation,
                        prev,summary,sequences,temporal)
from escalation.climb import hashes,verify

BASE=Path(os.environ['QUAKE_WORKDIR'])/'extend'
HERE=ROOT/'cascade'
DEV=ROOT/'results/cascade/dev'
EVAL=DEV.parent/'evaluation'
EMSC=tuple(pulse.BOXES)
BOXES={**pulse.BOXES,'Peru':(-16.95,-3,-85,-68),'Chile':(-56,-17,-77,-65),'Mexico':(12,33,-119,-86)}
def ms(s):return pd.Timestamp(s,tz='UTC').value//1_000_000
# Periods are fixed before loading later records. Endpoints exclusive.
WINDOWS={'emsc':[(epoch(2023)+28*DAY,ms('2025-12-01')),(epoch(2026),ms('2026-06-01'))],
         'Peru':[(epoch(2017),ms('2025-12-01'))],
         'Chile':[(epoch(2024)+28*DAY,epoch(2025))],
         'Mexico':[(ms('2025-09-01')+28*DAY,ms('2025-12-01')),(epoch(2026),ms('2026-06-01'))]}
def path(key):
    return BASE/({'train':'other/peru/train.parquet','Peru':'other/peru/test.parquet',
                  'Chile':'other/chile/test.parquet','Chile_context':'other/chile/history.parquet',
                  'Mexico':'mexico/test.parquet','Mexico_context':'../regional/mx/test.parquet',
                  'emsc':'emsc/emsc_202301_202605.parquet'}[key])
def normalize(x,site):
    a,b,w,e=BOXES[site]
    x=x[x.lat.between(a,b)&x.lon.between(w,e)&x.depth.between(-5,700)&x.mag.between(2.95,10,inclusive='left')].copy()
    x['id']=site+'/'+x.id.astype(str)
    x['time']=pd.to_datetime(x.t,unit='ms',utc=True)
    check(x.id.is_unique and not x.isna().any().any(),'Nonunique or missing record '+site)
    return x.sort_values(['t','id'],ignore_index=True)
def screen(site,c,lo,stop):
    a,b,w,e=BOXES[site]
    window=c[c.t.between(lo,stop-1)].reset_index(drop=True)
    try:
        f,h=sequences(window,stop)
    except AttributeError as err:
        if err.name!='ms_time' or not isinstance(err.obj,pd.DataFrame) or err.obj.shape!=(0,0):raise
        return pd.DataFrame(),pd.DataFrame()
    dy=np.radians(np.minimum(f.lat-a,b-f.lat))
    dx=np.radians(np.minimum(f.lon-w,e-f.lon))
    keep=np.minimum(dy,np.arcsin(np.sin(dx)*np.cos(np.radians(f.lat))))*R>f.radius
    if site=='Chile':
        # Stay outside the 2024–25 Argentina rectangle and require full disk clearance.
        flank=np.arcsin(np.sin(np.radians(-70-f.lon))*np.cos(np.radians(f.lat)))*R
        keep &= (flank>f.radius)|(np.radians(-36-f.lat)*R>f.radius)|(np.radians(f.lat+21)*R>f.radius)
    f=f[keep].reset_index(drop=True)
    f['region']=site
    return f,h[h.id.isin(f.id)].reset_index(drop=True)
def local_peru():
    # Additional geographic transfer only. Both models share this pre-2017 ETAS fit.
    c=normalize(pd.read_parquet(path('train')),'Peru')
    check(c.t.between(epoch(2000),epoch(2017)-1).all(),'Peru training time')
    f,h=screen('Peru',c,epoch(2000),epoch(2017)-28*DAY)
    events,_=labels(c,f)
    info=temporal.fit(temporal.records(f,h,events))
    matrix=np.stack([summary(prev.raw(n)) for n in NETS])
    score=np.sqrt((((matrix-summary(c))/np.maximum(.03,matrix.std(0)))**2).mean(1))
    pick=np.argsort(score)[:3]
    weights=np.exp(-score[pick]);weights/=weights.sum()
    proxies={NETS[k]:float(w) for k,w in zip(pick,weights)}
    save(DEV/'Peru.json',dict(proxies=proxies,params=info,n=len(f),training=sha(path('train'))))
    print('Peru development fit',len(f),info['n'],info['events'])
def bind_sources(tag):
    keys=['emsc'] if tag=='replication' else ['train','Peru','Chile','Chile_context','Mexico','Mexico_context']
    pins={k:sha(path(k)) for k in keys}
    if tag!='replication':
        check(pins['train']==json.loads((DEV/'Peru.json').read_text())['training'],'IGP checksum')
        check(pins['Mexico_context']==json.loads((pulse.old.DEV/'sources.json').read_text())['Mexico']['test'],'SSN context')
    save(DEV/(tag+'_sources.json'),pins)
def catalogs(tag):
    pins=json.loads((DEV/(tag+'_sources.json')).read_text())
    def get(key):
        check(sha(path(key))==pins[key],'Acquisition digest '+key)
        return pd.read_parquet(path(key))
    if tag=='replication':
        df=get('emsc')
        check(df.t.between(epoch(2023),ms('2026-06-01')-1).all(),'EMSC dates')
        src={net:[pulse.raw(net,True),normalize(df,net)] for net in EMSC}
    else:
        src={}
        for site,key in [('Peru','train'),('Mexico','Mexico_context'),('Chile','Chile_context')]:
            prior=get(key)
            prior['id']='past-'+prior.id.astype(str)
            new=get(site)
            a=WINDOWS[site][0][0]-(0 if site=='Peru' else 28*DAY)
            check(prior.t.max()<a<=new.t.min(),'Catalog dates')
            src[site]=[normalize(prior,site),normalize(new,site)]
    out={}
    for site,parts in src.items():
        c=pd.concat(parts,ignore_index=True)
        check(c.t.is_monotonic_increasing and c.id.is_unique,'Source boundary '+site)
        out[site]=c
    return out
if __name__=='__main__':
    import sys
    if sys.argv[1]=='peru':local_peru()
    else:bind_sources(sys.argv[1])
