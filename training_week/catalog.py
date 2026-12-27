"""Develop on historical ComCat events only. No OAF verification inputs."""
from pathlib import Path
from hashlib import sha256
import sys
import numpy as np
import pandas as pd
from oaf import panel, transfer, uncertainty

HERE=Path(__file__).resolve().parent
OUT=HERE.parent/'results/training_week'
DAY=86_400_000
HOUR=3_600_000
def stamp(day):
    return pd.Timestamp(day,tz='UTC').value//1_000_000
FIRST=stamp('2022-02-01')
CUT=stamp('2024-01-01')
LAST=stamp('2024-11-01')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def fixed(path,raw):
    if not path.exists():
        with path.open('xb') as f:
            f.write(raw)
    check(path.read_bytes()==raw,'Changed '+str(path))


def catalog(folder):
    parts=[]
    for line in (HERE/'catalog.sha256').read_text().splitlines():
        h,name=line.split()
        p=folder/name
        check(digest(p)==h,'Catalog changed')
        d=pd.read_parquet(p,columns=['id','time','latitude','longitude','mag','type','depth'])
        check(d.time.dt.strftime('%Y-%m').eq(p.stem).all(),'Wrong month')
        parts.append(d)
    x=pd.concat(parts,ignore_index=True)
    check(len(parts)==35 and len(x)==76088 and x.id.is_unique and x.notna().all().all()
          and x.type.eq('earthquake').all() and x.mag.ge(2.5).all(),'Invalid ComCat input')
    x['t']=x.time.astype('datetime64[ms, UTC]').astype('int64')
    x=x[x.mag.ge(2.95)&x.depth.between(-5,700)].sort_values(['t','id'])
    return x.rename(columns={'latitude':'lat','longitude':'lon'}).reset_index(drop=True)


def dist(lat,lon,a,b):
    return 111.12*panel.angle(lat,lon,a,b)


def rscale(m):
    return np.maximum(10.,10.**(-2.44+.59*m))


def nearby(x,lat,lon,radius,lo,hi):
    i,j=np.searchsorted(x.t.values,[lo,hi])
    a=x.iloc[i:j]
    return a[dist(lat,lon,a.lat.values,a.lon.values)<=radius]


def issues(x):
    trig=x[x.mag>=4.95].reset_index(drop=True)
    times=trig.t.values
    radii=rscale(trig.mag.values)
    rows=[]
    for i,r in enumerate(trig.itertuples()):
        end=r.t+2*DAY
        t0=(end//HOUR+1)*HOUR
        t1=t0+7*DAY
        if r.t<FIRST or t1>LAST:
            continue
        j=times.searchsorted(r.t-30*DAY)
        a=trig.iloc[j:i]
        if (dist(r.lat,r.lon,a.lat.values,a.lon.values)<=radii[i]+radii[j:i]).any():
            continue
        obs=nearby(x,r.lat,r.lon,radii[i],r.t+1,end+1)
        if obs.empty:
            continue
        split=('train'+str(pd.Timestamp(t0,unit='ms').year) if t1+28*DAY<=CUT
               else 'validation' if t0>=CUT else 'gap')
        counts={f'n{k}':int((obs.mag.values>=k-.05).sum()) for k in range(3,8)}
        rows.append(dict(id=r.id,ms_time=r.t,cat_end=end,t0=t0,t1=t1,age=2.,start=(t0-r.t)/DAY,
                         mag=r.mag,depth=r.depth,lat=r.lat,lon=r.lon,reg_lat=r.lat,reg_lon=r.lon,
                         radius=radii[i],min_depth=-5,max_depth=700,mcat=3.,**counts,split=split))
    frame=pd.DataFrame(rows)
    g=uncertainty.components(frame)
    check(len(set(g))==len(frame),'Overlapping target circles in time')
    return frame


def outcomes(catalog,rows):
    return np.array([int(nearby(catalog,r.reg_lat,r.reg_lon,r.radius,r.t0,r.t1).mag.ge(3.95).any())
                     for r in rows.itertuples()],dtype=int)


def build(folder):
    frame=issues(catalog(folder))
    print(frame.groupby('split').size(),flush=True)
    fixed(OUT/'issues.csv',frame.to_csv(index=False).encode())
    z=transfer.run(frame, workers=4)
    fixed(OUT/'start.csv',z[['id','climbed4','etas4']].rename(
        columns={'climbed4':'p0','etas4':'etas'}).to_csv(index=False).encode())


if __name__=='__main__':
    build(Path(sys.argv[1]))
