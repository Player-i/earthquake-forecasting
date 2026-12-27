"""Fixed geography and availability screens for assessments. No target fields."""
import json
import numpy as np
import pandas as pd
from escalation.evaluate import disjoint
from .data import EV,DAY,check,old,epoch,load,xyz,distance,sha
from . import issued
PERIODS={'prior':(2022,2023,epoch(2024)),'rep25':(2025,2025,epoch(2025)+334*DAY),
         'rep26':(2026,2026,epoch(2026)+273*DAY)}
METADATA=[EV/s for s in ('older_issued.csv','aliases.json','earlier.csv')]
def catalog(key):
    lo,hi,cut=PERIODS[key]
    check(sha(old.SOURCE)==old.PIN,'Changed catalog')
    x=pd.read_parquet(old.SOURCE,columns=['time','latitude','longitude','depth','mag','id','type'],
                      filters=[('year','>=',lo),('year','<=',hi)])
    x['t']=x.time.astype('datetime64[ms, UTC]').astype('int64')
    x=x.rename(columns={'latitude':'lat','longitude':'lon'})
    x=x[x.t.between(epoch(lo),cut-1)&x.depth.between(-5,700)&x.lat.between(-90,90)&x.lon.between(-180,180)
        &x.type.eq('earthquake')&x.mag.ge(2.95)].sort_values(['t','id'],ignore_index=True)
    check(x.id.is_unique and not x.isna().any().any() and np.diff(np.r_[epoch(lo),x.t,cut]).max()<DAY,
          'Incomplete calendar')
    return x
def global_cases(late):
    other=load(EV/'earlier.csv')
    legacy=load(EV/'older_issued.csv')
    names=set(json.loads((EV/'aliases.json').read_text())['known'])|set(other.id.str.casefold())
    names.update(late.event.str.casefold())
    names.update(late.code.str.casefold())
    prior=pd.concat([other]+[p[['reg_lat','reg_lon','ms_time','t1','radius']].rename(columns={'reg_lat':'lat','reg_lon':'lon'})
                for p in [legacy,late]],ignore_index=True)
    panels=[]; histories=[]; report={}
    for key,(_,_,end) in PERIODS.items():
        f,h=old.sequences(catalog(key),end)
        part=f.loc[~f.id.str.casefold().isin(names)].copy()
        part['segment']=key
        part['disjoint']=disjoint(part,prior)
        report[key]=dict(active=len(f),new_ids=len(part),disjoint=int(part.disjoint.sum()))
        panels.append(part)
        histories.append(h[h.id.isin(part.id)])
    f=pd.concat(panels,ignore_index=True)
    old.verify_separation(f)
    return f,pd.concat(histories,ignore_index=True),report
def overlap(r,cases):
    live=cases[(cases.t0<r.t1)&(cases.t1>r.t0)]
    if live.empty: return False
    p=xyz([r.reg_lat],[r.reg_lon])[0]
    return bool((distance(p,xyz(live.reg_lat,live.reg_lon))<=r.radius+live.radius.values).any())
def choose_windows(f,older):
    f=f.sort_values(['t0','id'],ignore_index=True)
    kept=[]
    for i,r in enumerate(f.itertuples()):
        if overlap(r,older): continue
        if kept and overlap(r,f.iloc[kept]): continue
        kept.append(i)
    return f.iloc[kept].reset_index(drop=True)
def increments(f,h):
    counts=['n3','n4','n5','n6','n7']
    same=['event','ms_time','reg_lat','reg_lon','radius','min_depth','max_depth']
    result=[]
    for r in f.itertuples():
        prev=h[(h.event==r.event)&(h.index_time<r.cat_end)&(h.min_mag<=2.95)]
        for name in same[1:]: prev=prev[prev[name].eq(getattr(r,name))]
        delta=(r.cat_end-prev.cat_end)/DAY
        prev=prev.assign(days=delta,diff=(delta-7).abs())
        use=prev[prev.days.between(2,10)].sort_values(['diff','id'])
        a=np.array([getattr(r,k) for k in counts])
        chosen=['',0.,0,0,0]
        for ref in use.itertuples():
            inc=a-np.array([getattr(ref,k) for k in counts])
            if np.all(inc>=0) and np.all(np.diff(inc)<=0):
                chosen=[ref.id,ref.days,*inc[:3]]
                break
        result.append(chosen)
    return f.reset_index(drop=True).join(pd.DataFrame(result,columns=['previous','lag','inc3','inc4','inc5']))
def late_cases():
    a=issued.issued()
    h=issued.observation_history()
    older=load(EV/'older_issued.csv')
    reserved=set(json.loads((EV/'aliases.json').read_text())['reserved'])
    target=a[~(a.event.str.casefold().isin(reserved)|a.code.str.casefold().isin(reserved))]
    z=choose_windows(target,older)
    f=increments(z,h)
    f['first']=~f.event.duplicated()
    check((f.t1-f.t0).eq(7*DAY).all() and f.min_mag.le(2.95).all() and
          f.index_time.lt(f.t0).all() and not f.id.isin(older.vid).any(),'Issue identity or chronology')
    summary=dict(available=len(a),events=int(a.event.nunique()),retained=len(f),clusters=int(f.event.nunique()),
                 increments=int(f.lag.gt(0).sum()))
    return f,summary
