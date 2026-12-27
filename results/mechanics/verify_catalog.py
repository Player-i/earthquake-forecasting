"""Independent audit of already scored origin cohorts. Only summaries printed."""
from pathlib import Path
from datetime import datetime, timedelta, timezone
import hashlib, json, math
from collections import Counter
import numpy as np, pandas as pd

import sys
root=Path(__file__).resolve().parents[2]
work=Path(sys.argv[1])
out=root/'results/mechanics'
def valid(path,sha):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
def read(path,fields=None):
    return pd.read_csv(path,float_precision='round_trip',keep_default_na=False,usecols=fields)
for rel,val in json.loads((out/'freeze.json').read_bytes())['hashes'].items():
    valid(root/rel,val)
cat=work/'world/catalog/catalog.parquet'
valid(cat,(root/'globalbench/sources.sha256').read_text().split()[0])
cols='time latitude longitude mag depth id type'.split()
raw=pd.read_parquet(cat,columns=cols+['year'])
assert (raw['time'].dt.year==raw.year).all()
del raw['year']
def usable(x):
    return x[x.type.eq('earthquake') & x.latitude.between(-90,90) & x.longitude.between(-180,180) & x.depth.between(-5,700) & x.mag.ge(2.5)].sort_values(['time','id']).reset_index(drop=True)
def hav(a,b,A,B):
    # Haversine great-circle metric in km on specified sphere
    h=np.sin(np.radians((A-a)*0.5))**2+math.cos(math.radians(a))*np.cos(np.radians(A))*np.sin(np.radians((B-b)*0.5))**2
    return np.degrees(2*np.arctan2(np.sqrt(h),np.sqrt(np.maximum(0,1-h))))*111.12
def ms(ts):
    return (ts-datetime(1970,1,1,tzinfo=timezone.utc))//timedelta(milliseconds=1)
def gettimes(x):
    assert (x.time.dt.microsecond%1000==0).all()
    return np.array(list(map(ms,x.time.array.to_pydatetime())),dtype=np.int64)
def locate(x):
    return x.latitude.to_numpy(), x.longitude.to_numpy()
def dist(x,z):
    return hav(x.latitude,x.longitude,z[0],z[1])
def rad(mag):
    return max(10,10**(0.59*mag-2.44))
def utc(year,month=1):
    return datetime(year,month,1,tzinfo=timezone.utc)
def clocks(dt):
    cutoff=dt+timedelta(hours=48)
    begin=cutoff.replace(minute=0,second=0,microsecond=0)+timedelta(hours=1)
    end=begin+timedelta(weeks=1)
    return ms(dt),ms(cutoff),ms(begin),ms(end)
def ids_inside(v,coords,ts,r,left,right,exclusive_left):
    i=ts.searchsorted(left,side='right' if exclusive_left else 'left')
    j=ts.searchsorted(right,side='right' if exclusive_left else 'left')
    d=dist(v,(coords[0][i:j],coords[1][i:j]))
    k=d<=r
    return i+np.flatnonzero(k),d[k]/r

f=read(out/'new.csv')
assert len(f)==692 and f.id.is_unique
y=read(out/'new_outcomes.csv')
assert y.id.equals(f.id) and y.y.isin((0,1)).all()
for suffix in ['forecasts','fields','availability','sensitivity']:
    z=read(out/f'new_{suffix}.csv')
    assert z.id.equals(f.id)
    if suffix=='forecasts':
        for col in ['ms_time','t0','t1','mag']:
            assert z[col].equals(f[col])
f=f.assign(y=y.y).set_index('id')
h=read(out/'history.csv')
grouped=h.groupby('id')
snapshot=read(out/'exclusions.csv')
keys='id ms_time t1 lat lon radius'.split()
files='globalbench/train globalbench/test crossfield/train crossfield/test training_week/issues oaf/issues'.split()
prior=pd.concat([read(root/f'results/{file}.csv',keys)[keys] for file in files],ignore_index=True)
assert snapshot.equals(prior)
prior_ids=set(prior.id)
def intersects(pair,t0,t1,lat,lon,r):
    overlap=pair[(pair.ms_time<t1)&(pair.t1>t0)]
    km=hav(lat,lon,overlap.lat.to_numpy(),overlap.lon.to_numpy())
    return overlap[km<=r+overlap.radius.to_numpy()]
for i, rec in enumerate(f.itertuples()):
    assert len(intersects(f.iloc[:i],rec.ms_time,rec.t1,rec.lat,rec.lon,rec.radius))==0
print('Locked records, forecasts, prior geometry, no within-panel overlap: OK')
timing=[]; checked=[]; confirmed=[]; hist_count=0; errors=[]
for ni,(begin,stop) in enumerate([(utc(2017),utc(2022)),(utc(2024),utc(2024,11))]):
    earlier=begin-timedelta(days=30)
    x=usable(raw[raw.time.between(earlier,stop,inclusive='left')])
    assert x.id.is_unique and x.time.min()<begin and x.time.max()>stop-timedelta(days=1)
    gaps=pd.concat([pd.Series([earlier]),x.time,pd.Series([stop])]).diff().dt.total_seconds().max()
    assert gaps<86400
    active=x.loc[x.mag>=2.95].reset_index(drop=True)
    main=x.loc[x.mag>=3.95].reset_index(drop=True)
    at,mt=gettimes(active),gettimes(main)
    ac,mc=locate(active),locate(main)
    radii=np.array(list(map(rad,main.mag)))
    counters=Counter()
    dates=main.time.array.to_pydatetime()
    for i,v in enumerate(main.itertuples(index=False)):
        origin=dates[i]
        if origin<begin: continue
        t,cut,target,end=clocks(origin)
        if end>ms(stop): continue
        counters['possible']+=1
        r=radii[i]
        if hav(v.latitude,v.longitude,34.5,-118)<=600+r:
            counters['cap']+=1
            continue
        k=mt.searchsorted(ms(origin-timedelta(days=30)))
        intersect=r+radii[k:i]
        near_lat=np.abs(mc[0][k:i]-v.latitude)*111.12<=intersect
        if near_lat.any():
            possible=k+np.flatnonzero(near_lat)
            if (dist(v,(mc[0][possible],mc[1][possible]))<=intersect[near_lat]).any():
                counters['prior30']+=1
                continue
        history,scaled=ids_inside(v,ac,at,r,t,cut,True)
        if len(history)==0:
            counters['inactive']+=1
            continue
        counters['eligible']+=1
        if v.id in prior_ids:
            counters['prior_ID']+=1
            continue
        conflict=intersects(prior,t,end,v.latitude,v.longitude,r)
        if len(conflict):
            counters['overlap']+=1
            first=conflict.ms_time.min()
            period='prior' if first<t else 'history' if first<=cut else 'gap' if first<target else 'target'
            timing.append((v.id,period,bool(conflict.ms_time.max()>cut)))
            continue
        counters['kept']+=1
        checked.append(v.id)
        assert v.id in f.index
        row=f.loc[v.id]
        assert (row.year,row.ms_time,row.cat_end,row.t0,row.t1)==(origin.year,t,cut,target,end)
        assert row.age==2 and row.start==(target-t)/86400000
        assert (row.lat,row.lon,row.depth,row.mag)==(v.latitude,v.longitude,v.depth,v.mag)
        assert abs(row.radius-r)<1e-10
        hist=grouped.get_group(v.id)
        assert np.array_equal(hist.ms,at[history]-t)
        assert np.array_equal(hist.mag,active.mag.to_numpy()[history])
        errors.append(np.abs(hist.r-scaled).max())
        hist_count+=len(hist)
        for j in range(3,8):
            assert row[f'n{j}']==sum(hist.mag>=j-.05)
        future,_=ids_inside(v,mc,mt,r,target,end,False)
        assert int(len(future)>0)==row.y
        counters['positives']+=int(len(future)>0)
        counters['events']+=len(future)
        confirmed.append(tuple(main.id.iloc[future]))
    screen=json.loads((out/'screen.json').read_bytes())[ni]
    assert all(counters[key]==screen[key] for key in ['eligible','prior_ID','kept'])
    assert counters['overlap']+counters['prior_ID']==screen['excluded']
    print(begin.year,dict(counters),'max global outage incl. boundaries h',round(gaps/3600,3),flush=True)
assert checked==list(f.index)
assert len(h)==hist_count
assert np.max(errors)<1e-10
print('History',hist_count,'max |Δr|',np.max(errors), 'timing', Counter((row[1],row[2]) for row in timing))
assert list(read(out/'overlap_timing.csv').itertuples(index=False,name=None))==timing
print(f.groupby('year').y.agg(['sum','size']))
print('Primary reconstruction complete',flush=True)
# Keep original trigger locations, clocks and labels. Check the same 206 verification windows with a prior independent ComCat extract.
if not (work/"independent/dev").is_dir(): sys.exit(0)
parts=[]
for line in (root/'training_week/catalog.sha256').read_text().splitlines():
    sha,name=line.split()
    if name.startswith('2024-') and int(name[5:7])<=10:
        name=work/'independent/dev'/name
        valid(name,sha)
        parts.append(name)
assert len(parts)==10
secondary=usable(pd.read_parquet(parts,columns=cols))
assert secondary.id.is_unique
ss=secondary[secondary.mag>=3.95].reset_index(drop=True)
ss3=secondary[secondary.mag>=2.95].reset_index(drop=True)
s1,s2=gettimes(ss),locate(ss)
u1,u2=gettimes(ss3),locate(ss3)
class Center:
    def __init__(self,v):
        self.latitude=v.lat
        self.longitude=v.lon
secondary_counts=Counter()
for i,v in enumerate(f.itertuples()):
    if v.year!=2024: continue
    sec_hist,sec_r=ids_inside(Center(v),u2,u1,v.radius,v.ms_time,v.cat_end,True)
    sec_future,_=ids_inside(Center(v),s2,s1,v.radius,v.t0,v.t1,False)
    secondary_counts['windows']+=1
    secondary_counts['triggers in secondary']+=int(v.Index in set(ss.id))
    secondary_counts['history count matches']+=int(len(sec_hist)==v.n3)
    secondary_counts['exact M3+ history matches']+=int(np.array_equal(grouped.get_group(v.Index).ms,u1[sec_hist]-v.ms_time) and np.array_equal(grouped.get_group(v.Index).mag,ss3.mag.iloc[sec_hist]))
    secondary_counts['positive weeks']+=int(len(sec_future)>0)
    secondary_counts['label matches']+=int(bool(len(sec_future))==v.y)
    secondary_counts['event ID matches']+=int(tuple(ss.id.iloc[sec_future])==confirmed[i])
print('Other extract',dict(secondary_counts))
