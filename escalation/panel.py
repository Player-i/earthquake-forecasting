"""Disjoint, causal 48-hour sequence histories. Evaluation outcomes require a separate pass."""
from pathlib import Path
import os, json
import pandas as pd
import numpy as np
from globalbench.catalog import DAY,HOUR,epoch,xyz,distance,verify_separation,check,sha,ROOT,R,future
HERE=ROOT/'escalation'
OUT=ROOT/'results/escalation'
DEV=OUT/'dev'
EV=OUT/'evaluation'
LEVELS=(4,5,6)
YS=['y4','y5','y6']
PS=['p4','p5','p6']
SOURCE=Path(os.environ.get('QUAKE_WORKDIR','.'))/'world/catalog/catalog.parquet'
PIN='a38b21bd3a21e2c4189bc55e81a63fd78b05965cf7ddfc710422b253194c5e32'
SEGMENTS={'dev':(2000,2016,epoch(2017)-28*DAY),
          'early':(2017,2021,epoch(2022)), 'late':(2024,2024,epoch(2024)+305*DAY)}
def save(path,obj):
    raw=(obj.to_csv(index=False) if isinstance(obj,pd.DataFrame) else json.dumps(obj,allow_nan=False,indent=2)+'\n').encode()
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        with path.open('xb') as fd: fd.write(raw)
    check(path.read_bytes()==raw,'Immutable artifact differs '+str(path))
def load(path):
    return pd.read_csv(path,float_precision='round_trip',keep_default_na=False)
def catalog(segment):
    check(sha(SOURCE)==PIN,'Source hash')
    lo,hi,end=SEGMENTS[segment]
    x=pd.read_parquet(SOURCE,columns=['time','latitude','longitude','depth','mag','id','type'],
                      filters=[('year','>=',lo),('year','<=',hi)])
    x['t']=x.time.astype('datetime64[ms, UTC]').astype('int64')
    x=x.rename(columns={'latitude':'lat','longitude':'lon'})
    x=x[x.t.between(epoch(lo),end-1)&x.depth.between(-5,700)&x.lat.between(-90,90)
        &x.lon.between(-180,180)&x.type.eq('earthquake')&x.mag.ge(2.95)].sort_values(['t','id'],ignore_index=True)
    check(x.id.is_unique and not x.isna().any().any() and np.diff(np.r_[epoch(lo),x.t,end]).max()<DAY,
          'Incomplete catalog')
    return x
def sequences(x,end):
    # Allow another seed only after the last overlapping cell has closed.
    # No veto by a larger event after the time of issue.
    t=x.t.values
    pos=xyz(x.lat,x.lon)
    mag=x.mag.values
    rad=np.maximum(10.,10**(-2.44+.59*mag))
    cap=xyz([34.5],[-118])[0]
    ok=np.linalg.norm(pos-cap,axis=1)>2*np.sin((600+rad)/(2*R))
    upper=np.searchsorted(t,t+2*DAY,side='right')
    lower=np.searchsorted(t,t,side='right')
    start=((t+2*DAY)//HOUR+1)*HOUR
    ids=x.id.values
    cases=[]; rows=[]; live=[]
    eligible=np.flatnonzero(ok & (start+7*DAY<=end))
    for i in eligible:
        a,b=lower[i],upper[i]
        delta=pos[a:b]-pos[i]
        j=np.flatnonzero(np.einsum('ij,ij->i',delta,delta)<=(2*np.sin(rad[i]/(2*R)))**2)+a
        if not j.size: continue
        live=[k for k in live if start[k]+7*DAY>t[i]]
        if live and (distance(pos[i],pos[live])<=rad[i]+rad[live]).any(): continue
        live.append(i)
        hist=mag[j]
        cases.append(dict(id=ids[i],year=x.time.iat[i].year,ms_time=t[i],cat_end=t[i]+2*DAY,
          t0=start[i],t1=start[i]+7*DAY,lat=x.lat.iat[i],lon=x.lon.iat[i],mag=mag[i],depth=x.depth.iat[i],
          radius=rad[i],age=2.,start=(start[i]-t[i])/DAY,
          **{f'n{k}':int((hist>=k-.05).sum()) for k in range(3,8)}))
        rows.extend((ids[i],int(t[k]-t[i]),mag[k],d/rad[i]) for k,d in zip(j,distance(pos[i],pos[j])))
    f=pd.DataFrame(cases)
    verify_separation(f)
    return f,pd.DataFrame(rows,columns=['id','ms','mag','r'])
def labels(x,f):
    after,y4=future(x,f)
    a=after.merge(f[['id','ms_time','t0']],how='left',on='id',validate='m:1')
    mx=a[a.ms+a.ms_time>=a.t0].groupby('id').mag.max().reindex(f.id).fillna(-1).to_numpy()
    y=f[['id']].copy()
    y[YS]=(mx[:,None]>=np.array(LEVELS)-.05).astype(int)
    check(np.array_equal(y.y4,y4),'Label mismatch')
    return after,y
def development():
    x=catalog('dev')
    f,h=sequences(x,SEGMENTS['dev'][2])
    a,y=labels(x,f)
    for name,data in [('train',f),('history',h),('after',a),('outcomes',y)]:
        save(DEV/(name+'.csv'),data)
    print(f.join(y[YS]).groupby('year').agg(dict(id='size',y4='sum',y5='sum',y6='sum')))
if __name__=='__main__': development()
