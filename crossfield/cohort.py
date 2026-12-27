"""Construct weekly simulation inputs without OAF probabilities or target fields."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

from training_week.catalog import (stamp, dist, rscale, nearby, DAY, HOUR, fixed, digest, check,
                                   outcomes, uncertainty, transfer)
from training_week.r01 import forecast as omori

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT/'results/crossfield'
COLS = 'id time latitude longitude mag type depth'.split()
WINDOWS = {'old':('2014-01-01','2017-01-01'), 'recent':('2022-02-01','2024-01-01'),
           'v25':('2025-02-01','2025-12-01'), 'v26':('2026-02-01','2026-10-01')}


def save(name, x):
    raw = x.to_csv(index=False) if isinstance(x,pd.DataFrame) else json.dumps(x,indent=2,allow_nan=False)+'\n'
    fixed(OUT/name,raw.encode())


def load(name):
    return pd.read_csv(OUT/name,float_precision='round_trip')


def events(tag,folder):
    first,last=map(stamp,WINDOWS[tag])
    if tag=='old':
        hashes=HERE/'older.sha256'
    elif tag=='recent':
        hashes=ROOT/'training_week/catalog.sha256'
    else:
        hashes=HERE/'newer.sha256'
    parts=[]
    for line in hashes.read_text().splitlines():
        h,n=line.split()
        if tag=='recent' and n[:4] not in ('2022','2023'):
            continue
        if tag.startswith('v') and n[:4]!=WINDOWS[tag][0][:4]:
            continue
        f=folder/n
        check(h==digest(f),'Source changed '+str(f))
        if tag=='old':
            a=pd.read_csv(f,usecols=COLS,low_memory=False)
            a['time']=pd.to_datetime(a.time,utc=True,format='ISO8601')
        else:
            a=pd.read_parquet(f,columns=COLS)
            check(a.time.dt.strftime('%Y-%m').eq(f.stem).all(),'Bad month')
        parts.append(a)
    x=pd.concat(parts,ignore_index=True)
    x['t']=x.time.astype('datetime64[ms, UTC]').astype('int64')
    x=x[(x.t>=first-30*DAY)&(x.t<last)&(x.type=='earthquake')&(x.mag>=2.95)].copy()
    check(x.notna().all().all() and x.id.is_unique and x.latitude.between(-90,90).all()
          and x.longitude.between(-180,180).all(),'Bad events')
    x=x[x.depth.between(-5,700)].sort_values(['t','id'],ignore_index=True)
    check(np.diff(np.r_[first-30*DAY,x.t.values,last]).max()<DAY,'Catalog gap longer than a day')
    return x.rename(columns={'latitude':'lat','longitude':'lon'})


def blocked(folder):
    from m4binary import external, reservations
    seen,existing=external.previous(folder)
    for aliases in reservations.inventory().aliases:
        seen.update(a.casefold() for a in aliases.split('|'))
    clocks=external.panel.table(folder,"versions_qc.csv.gz",external.panels.KEYS+['ms_time'])
    old=existing.merge(clocks,on=external.panels.KEYS,validate='one_to_one',how='left')
    check((old.ms_time<old.t0).all(),'Invalid historical start')
    return seen,old


def simulate(x,tag,prior=None):
    first,last=map(stamp,WINDOWS[tag])
    check((prior is not None)==tag.startswith('v'),'Wrong cohort guard')
    z=x[x.mag>=3.95].reset_index(drop=True)
    times=z.t.values
    radii=rscale(z.mag.values)
    rows=[]
    counts=dict(eligible_calendar=0,prior_trigger=0,protected_cap=0,
                prior_id=0,intersected_previous=0,inactive=0,included=0)
    # Select causally isolated mainshocks. Set aside reserved and historical cells.
    lat,lon=z.lat.values,z.lon.values
    if prior is not None:
        seen,old=prior
    for i,r in enumerate(z.itertuples()):
        cutoff=r.t+2*DAY
        start=(cutoff//HOUR+1)*HOUR
        stop=start+7*DAY
        if r.t<first or stop>last:
            continue
        counts['eligible_calendar']+=1
        j=times.searchsorted(r.t-30*DAY)
        rad=radii[i]
        if (dist(r.lat,r.lon,lat[j:i],lon[j:i])<=rad+radii[j:i]).any():
            counts['prior_trigger']+=1
            continue
        if prior is not None:
            if tag=='v26' and dist(34.5,-118,r.lat,r.lon)<=600+rad:
                counts['protected_cap']+=1
                continue
            if r.id.casefold() in seen:
                counts['prior_id']+=1
                continue
            m=(old.ms_time.values<stop)&(r.t<old.t1.values)
            if m.any() and (dist(r.lat,r.lon,old.reg_lat.values[m],old.reg_lon.values[m])<=rad+old.radius.values[m]).any():
                counts['intersected_previous']+=1
                continue
        obs=nearby(x,r.lat,r.lon,rad,r.t+1,cutoff+1)
        if obs.empty:
            counts['inactive']+=1
            continue
        one=obs[obs.t<=r.t+DAY]
        bins={f'n{k}':int((obs.mag>=k-.05).sum()) for k in range(3,8)}
        rows.append(dict(id=r.id,year=r.time.year,ms_time=r.t,cat_end=cutoff,t0=start,t1=stop,
                         age=2.,start=(start-r.t)/DAY,mag=r.mag,depth=r.depth,lat=r.lat,lon=r.lon,
                         reg_lat=r.lat,reg_lon=r.lon,radius=rad,min_depth=-5,max_depth=700,mcat=3.,
                         has_day1=1,d1_3=len(one),d1_4=int((one.mag>=3.95).sum()),**bins))
    counts['included']=len(rows)
    check(counts['eligible_calendar']==sum(list(counts.values())[1:]),'Missing cases')
    f=pd.DataFrame(rows)
    check(f.id.is_unique and len(np.unique(uncertainty.components(f.assign(t0=f.ms_time))))==len(f),
          'Overlapping histories or targets')
    return f,counts


def inputs(x):
    x=x.copy()
    x['omori']=omori(x)
    x['p']=.25*x.learned+.75*x.omori
    return x


def build(mode, work):
    check(mode in ('train','test'),'Bad mode')
    frames=[]
    reports={}
    if mode=='train':
        jobs={'old':work/'swarm/old','recent':work/'independent/dev'}
        prior=None
    else:
        from .search import verify
        verify('weights.json')
        plan=verify('plan.json')
        for name,h in plan['checkpoints'].items():
            check(digest(transfer.CACHE/name)==h,'Changed transfer model '+name)
        jobs={'v25':work/'swarm/test','v26':work/'swarm/test'}
        prior=blocked(work/'oaf/files/data')
    for tag,folder in jobs.items():
        catalog=events(tag,folder)
        x,reports[tag]=simulate(catalog,tag,prior)
        if mode=='train':
            x['y']=outcomes(catalog,x)
        frames.append(x)
    row=pd.concat(frames,ignore_index=True)
    check(row.id.is_unique,'Duplicate ID')
    print(reports,flush=True)
    save(mode+'_screen.json',reports)
    save(mode+'_rows.csv',row)
    z=transfer.run(row.drop(columns=['y'],errors='ignore'),workers=4)
    check(z.id.equals(row.id),'Transfer order')
    row['learned']=z.climbed4
    row['etas']=z.etas4
    save(mode+'.csv',inputs(row))


if __name__=='__main__':
    build(sys.argv[1],Path(sys.argv[2]))
