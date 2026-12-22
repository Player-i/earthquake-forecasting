"""Single-purpose partitioner. No predictions or outcome summaries here."""
import os,sys,subprocess
import numpy as np
import pandas as pd
import shapely
from .io import *

def source():
    for row in (HERE/'sources.sha256').read_text().splitlines():
        h,k=row.split()
        p=REPO/k
        if not p.exists():
            u=f'https://raw.githubusercontent.com/ss15859/EarthquakeNPP/{REV}/'+k
            data=subprocess.check_output(['curl','-fsSL','--retry','2',u])
            need(hashlib.sha256(data).hexdigest()==h,'Download checksum')
            write(p,data)
        need(sha(p)==h,'Wrong revision '+k)

def recover(frame,n):
    # Reverse duplicate jitter using only the prefix up to each event. Do not
    # expose the duplicate indicator as a feature. Do not use projected x,y.
    precision={'ComCat':7,'SCEDC':3,'WHITE':6,'SanJac':5,'SaltonSea':5}[n.split('_')[0]]
    xy=frame[['longitude','latitude']].to_numpy(float,copy=True)
    moved=(abs(xy-xy.round(precision))>1e-11).any(axis=1)
    if n.startswith('ComCat'):
        # Some reported coordinates are exact thousandths of arc minutes.
        native=(abs(xy-xy.round(7))<=1e-11)|(abs(xy-np.round(xy*60000)/60000)<=1e-11)
        moved=~native.all(axis=1)
        # Some networks transmit additional digits. Consume an RNG pair
        # only when its inverse lands on the known reporting grid.
        rng=np.random.RandomState(42)
        offsets=rng.uniform(-.0025,.0025,(moved.sum(),2))
        j=0
        for idx in np.flatnonzero(moved):
            q=xy[idx]-offsets[j]
            on_grid=(abs(q-q.round(7))<1e-11)|(abs(q-np.round(q*60000)/60000)<1e-11)
            moved[idx]=on_grid.all()
            j+=int(moved[idx])
    original=xy[moved]-np.random.RandomState(42).uniform(-.0025,.0025,(moved.sum(),2))
    native=original.round(precision)
    if n.startswith('ComCat'):
        native=np.where(abs(original-native)<1e-11,native,np.round(original*60000)/60000)
    need(np.allclose(original,native,atol=1e-11,rtol=0),'Coordinate recovery failed for '+n)
    xy[moved]=native
    return xy

def check_full(n,raw):
    # Independent upstream notebook counts are used for auditing only.
    published={'ComCat':2071,'SCEDC':23685,'WHITE':2594,'SanJac':1935,'SaltonSea':4792}
    xy=recover(raw,n)
    moved=(abs(xy-raw[['longitude','latitude']].to_numpy(float))>1e-11).any(axis=1)
    need(int(moved.sum())==published[n.split('_')[0]],'Unrecovered jitter '+n)
    need(np.array_equal(pd.DataFrame(xy).duplicated(keep=False),moved),'Duplicate inversion '+n)

def transform(frame,n,coords,c):
    xy=recover(frame,n)
    df=pd.DataFrame(dict(eid=frame.iloc[:,0].astype(str),la=xy[:,1],lo=xy[:,0],
                m=np.floor(frame.magnitude.to_numpy()/.1+.5)*.1,
                t=(pd.to_datetime(frame.time,format='mixed').dt.round('ms')-pd.Timestamp(c['auxiliary_start']))/pd.Timedelta(days=1)))
    df=df[(df.t>=0)&(df.t<day(n,c['testwindow_end']))&df.m.ge(c['mc'])&
          shapely.intersects_xy(shapely.Polygon(coords),df.la.values,df.lo.values)]
    need(df.eid.is_unique and not df.isna().any().any(),'Unexpected ID or missing input')
    return df.sort_values(['t','m','la','lo','eid'],ignore_index=True)
def split(held=False):
    source()
    rows={}
    for n in NAMES:
        base=REPO/'Experiments/ETAS'
        c=meta(base/'config'/(n+'.json'))
        need(c['mc']==CUTS[n]/10 and c['delta_m']==.1,n)
        write(paths(n)/'config.json',c)
        write(paths(n)/'polygon.npy',(base/c['shape_coords']).read_bytes())
        raw=pd.read_csv(base/c['fn_catalog'],usecols=[0,1,2,3,4],dtype={0:str})
        cutoff=c['timewindow_end'][:10]
        if not held: raw=raw.loc[raw.time<cutoff].reset_index(drop=True)
        frame=transform(raw,n,np.load(paths(n)/'polygon.npy'),c)
        train=frame[frame.t<day(n,cutoff)]
        write(paths(n)/'events.csv',train)
        if held:
            check_full(n,raw)
            write(BASE/'held'/n/'events.csv',frame[frame.t>=day(n,cutoff)])
        rows[n]=dict(calendar=calendar(n),mc=c['mc'],sha256=sha(paths(n)/'events.csv'),
            config=sha(paths(n)/'config.json'),polygon=sha(paths(n)/'polygon.npy'),development_rows=len(train))
        print(n,len(train),'development',flush=True)
    write(DEV/'inputs.json',rows)
if __name__=='__main__':
    if sys.argv[1]=='held':
        from .seal import verify
        verify()
        split(True)
    elif sys.argv[1]=='development': split()
    else: raise ValueError('Expected development or held')
