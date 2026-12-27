"""Pre-seed local rates and depth geometry derived from the same event stream."""
import json,os
import numpy as np
import pandas as pd
from adaptive import data as earlier
from adaptive.data import (DAY,R,ROOT,PS,YS,LEVELS,FOLDS,valid,save,load,check,labels,
        old,epoch,sha,loss,binary,eligibility,verify_separation,xyz,context,sequences)
BASE=earlier.BASE.parent/'reserve'
HERE=ROOT/'frontier'
DEV=ROOT/'results/frontier/dev'
EV=DEV.parent/'evaluation'
NEW={'Indonesia':('bmkg',(-12,8,94,142)),'Santander':('sgc',(5.7,8.2,-74.59,-72.4))}
NETS=earlier.NETS+tuple(NEW)
COVERAGE=BASE/'bmkg/coverage.csv'
def path(n,t):
    return BASE/NEW[n][0]/('test.parquet' if t else 'train.parquet')
def raw(net,test=False):
    if net not in NEW:
        check(not test,'Earlier tests excluded')
        return earlier.raw(net)
    p=path(net,test)
    checks=json.loads((DEV/'sources.json').read_text())
    check(sha(p)==checks[net][int(test)] and sha(COVERAGE)==checks['coverage'],'Version')
    s,n,w,e=NEW[net][1]
    x=pd.read_parquet(p)
    x=x.loc[x.lat.between(s,n)&x.lon.between(w,e)&x.depth.between(-5,700)&x.mag.ge(2.95)].copy()
    lo,hi=(2017,2026) if test else (2000,2017)
    x['id']=net+'/'+x.id.astype(str)
    check(x.id.is_unique and x.notna().all().all() and x.t.between(epoch(lo),epoch(hi)-1).all() and x.mag.lt(10).all(),'Bad source')
    x['time']=pd.to_datetime(x.t,unit='ms',utc=True)
    return x.sort_values(['t','id'],ignore_index=True)
def screen(n,test=False):
    x=raw(n,test)
    stop=epoch(2026) if test else epoch(2017)-28*DAY
    lower=epoch((2019 if test else 2010) if n=='Indonesia' else (2017 if test else 2000))
    f,h=sequences(x[x.t.between(lower,stop-1)].reset_index(drop=True),stop)
    s,b,w,e=NEW[n][1]
    lat=np.radians(f.lat.values)
    tolat=np.radians(np.minimum(f.lat.values-s,b-f.lat.values))
    tolon=np.radians(np.minimum(f.lon.values-w,e-f.lon.values))
    keep=np.minimum(tolat,np.arcsin(np.sin(tolon)*np.cos(lat)))*R>f.radius.values
    if n=='Indonesia':
        days=load(COVERAGE)
        dates=pd.to_datetime(days.date,utc=True).astype('datetime64[ms, UTC]').astype('int64').values
        check((np.diff(dates)==DAY).all() and days.status.isin(['ok','broken']).all() and dates[0]<=lower and dates[-1]+DAY>=stop,'Day coverage')
        if test: check((dates[days.status.eq('broken')]+DAY<=lower).all(),'Unexpected outage in fixed test period')
        for d in dates[days.status.eq('broken')]: keep &= (f.ms_time.values>=d+DAY)|(f.t1.values<=d)
    f=f[keep].reset_index(drop=True)
    f['region']=n
    return f,h[h.id.isin(f.id)].copy()
def extras(c,f):
    t=c.t.values
    check(np.all(np.diff(t)>=0),'Bad timing')
    m=c.mag.values
    depths=c.depth.values
    points=xyz(c.lat,c.lon)
    seeds=xyz(f.lat,f.lon)
    ms=f.ms_time.values
    lo,pre,aft,end=np.searchsorted(t,[ms-730*DAY,ms,ms+1,ms+2*DAY+1])
    rows=[]
    for i,r in enumerate(f.itertuples()):
        a,b=lo[i],pre[i]
        dp=R*(points[a:b]-seeds[i])
        d2=np.einsum('ij,ij->i',dp,dp)
        row={}
        for name,km in [('core',r.radius),('near',30.)]:
            idx=np.flatnonzero(d2<=(2*R*np.sin(km/(2*R)))**2)+a
            age=(ms[i]-t[idx])/DAY
            for days in [1,7,30,365,730]: row[name+str(days)]=int((age<=days).sum())
            row[name+'Max']=m[idx].max(initial=0)
            for k in (4,5): row[name+str(k)+'yr']=int((m[idx]>=k-.05).sum())
            row[name+'Last']=age.min(initial=731.)
            row[name+'Depth']=np.median(depths[idx]) if len(idx) else r.depth
            row[name+'Frac']=np.mean(abs(depths[idx]-r.depth)<=20) if len(idx) else 0.
            row[name+'Days']=len(np.unique(t[idx]//DAY))
            if name=='near': row['nearM3mean']=m[idx].mean() if len(idx) else 3.
        # Use exactly the same 48h sphere as the active-seed rule.
        d=points[aft[i]:end[i]]-seeds[i]
        jj=np.flatnonzero(np.einsum('ij,ij->i',d,d)<=(2*np.sin(r.radius/(2*R)))**2)
        check(len(jj)==r.n3,'Observed history count')
        dep=depths[jj+aft[i]]
        diff=abs(dep-r.depth)
        row['afDepth']=np.median(dep)
        row['afFrac']=np.mean(diff<=20)
        row['afSep']=diff.max()
        z=R*d[jj]
        z-=np.outer(z@seeds[i],seeds[i])
        center=z.mean(axis=0)
        row['afRad']=np.linalg.norm(center)
        row['afSpan']=np.linalg.norm(z-center,axis=1).mean()
        rows.append(row)
    return pd.DataFrame(rows,index=f.index)
def inputs(f,h,test=False):
    x=old.inputs(f.assign(region='Japan'),h)
    x['net']=f.region.map(dict(zip(NETS,range(10)))).values
    parts=[]
    for n,sub in f.groupby('region',sort=False):
        c=raw(n)
        if test: c=pd.concat([c,raw(n,True)],ignore_index=True)
        v=context(c,sub)
        v.index=sub.index
        parts.append(v.join(extras(c,sub)))
    x=x.join(pd.concat(parts).loc[f.index].reset_index(drop=True))
    check(np.isfinite(x.values).all(),'Inputs')
    return x
def train():
    save(DEV/'sources.json',dict(coverage=sha(COVERAGE),**{n:[sha(path(n,b)) for b in [False,True]] for n in NEW}))
    tr,hi,af,_,_=earlier.get()
    terms=[[tr],[hi],[af],[load(earlier.DEV/'outcomes.csv')]]
    for n in NEW:
        f,h=screen(n)
        a,y=labels(raw(n),f)
        q=a.merge(f[['id','ms_time','t0']],on='id',validate='m:1')
        y['maximum']=q[q.ms+q.ms_time>=q.t0].groupby('id').mag.max().reindex(f.id).fillna(0.).values
        print(n,len(f),y[YS].sum().values,(y[YS].values*eligibility(f)).sum(axis=0),flush=True)
        for part,row in zip(terms,[f,h,a,y]): part.append(row)
    f,h,a,y=[pd.concat(part,ignore_index=True) for part in terms]
    check(f.id.is_unique and f.id.equals(y.id) and f.t1.max()<=epoch(2017)-28*DAY,'Training alignment')
    verify_separation(f.sort_values('ms_time',ignore_index=True))
    for name,item in [('train',f),('history',h),('after',a),('outcomes',y)]: save(DEV/(name+'.csv'),item)
    save(DEV/'features.csv',inputs(f,h))
def get():
    f,h,a,y,x=[load(DEV/(s+'.csv')) for s in ('train','history','after','outcomes','features')]
    check(f.id.equals(y.id) and len(x)==len(f) and np.array_equal(binary(y.maximum.values),y[YS].values),'Rows')
    return f,h,a,x,y.maximum.values
if __name__=='__main__':train()
