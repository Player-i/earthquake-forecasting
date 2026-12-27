"""Extract only unused mainshocks and M3+ histories with the parent screen."""
import numpy as np
import pandas as pd
from globalbench.catalog import catalog, sequences,verify_separation,xyz,distance,HOUR
from .common import ROOT,epoch,DAY,sha,check

END=int(pd.Timestamp('2024-11-01',tz='UTC').timestamp()*1000)
PRIOR=['globalbench/train','globalbench/test','crossfield/train','crossfield/test','training_week/issues','oaf/issues']

def catalogs(folder):
    first,_=catalog(folder,test=True,small=False)
    path=folder/'catalog/catalog.parquet'
    # catalog() already verifies the whole parquet checksum.
    x=pd.read_parquet(path,columns=['id','time','latitude','longitude','depth','mag','type'],
                      filters=[('year','>=',2023),('year','<=',2024)])
    x['t']=x.time.astype('datetime64[ms, UTC]').astype('int64')
    x=x.rename(columns=dict(latitude='lat',longitude='lon'))
    start=epoch(2024)-30*DAY
    x=x[x.t.between(start,END-1)&x.depth.between(-5,700)&x.lat.between(-90,90)&x.lon.between(-180,180)
        &x.type.eq('earthquake')&x.mag.ge(2.5)].sort_values(['t','id'],ignore_index=True).drop(columns='time')
    check(x.id.is_unique and not x.isna().any().any() and np.diff(np.r_[start,x.t,END]).max()<DAY,'Late catalog')
    return first,x

def exposed():
    keys='id ms_time t1 lat lon radius'.split()
    return pd.concat([pd.read_csv(ROOT/('results/'+s+'.csv'),usecols=keys,float_precision='round_trip')
                      for s in PRIOR],ignore_index=True)

def unused(f,old):
    bad=f.id.isin(old.id).to_numpy(copy=True)
    v=xyz(f.lat,f.lon)
    u=xyz(old.lat,old.lon)
    lo,hi,rad=old.ms_time.values,old.t1.values,old.radius.values
    for i,r in enumerate(f.itertuples()):
        same=(lo<r.t1)&(hi>r.ms_time)
        bad[i]|=(distance(v[i],u[same])<=r.radius+rad[same]).any()
    return ~bad

def cases(folder):
    older,later=catalogs(folder)
    older.attrs['absent']=later.attrs['absent']=set()
    a,h,c=sequences(older,test=True)
    # Translate the entire later period by whole UTC days only to reuse the
    # exact hard-coded parent selection function. Restore all real timestamps.
    shift=epoch(2024)-epoch(2017)
    check(shift%DAY==0,'UTC day alignment')
    b,k,d=sequences(later.assign(t=later.t-shift),test=True)
    b[['ms_time','cat_end','t0','t1']]+=shift
    b['year']=2024
    b=b[b.t1<=END].copy()
    check(b.ms_time.ge(epoch(2024)).all() and (b.t0==(b.cat_end//HOUR+1)*HOUR).all(),'Later calendar')
    snapshots=exposed()
    counts=[]
    full=[]
    for part in [a,b]:
        take=unused(part,snapshots)
        counts.append(dict(eligible=len(part),prior_ID=int(part.id.isin(snapshots.id).sum()),
                           excluded=int((~take).sum()),kept=int(take.sum())))
        full.append(part[take])
    f=pd.concat(full,ignore_index=True)
    verify_separation(f)
    check(unused(f,snapshots).all() and (f.cat_end==f.ms_time+2*DAY).all() and
          (f.t1==f.t0+7*DAY).all(),'Invalid new cases')
    history=pd.concat([h,k],ignore_index=True)
    history=history[history.id.isin(f.id)&history.mag.ge(2.95)].reset_index(drop=True)
    check(f.set_index('id').n3.eq(history.groupby('id').size().reindex(f.id)).all(),'M3 count mismatch')
    return f,history,counts
