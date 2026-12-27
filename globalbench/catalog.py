"""Construct a chronological, outcome-isolated global M4+ benchmark."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=ROOT/'results/globalbench'
DAY=86400000
HOUR=DAY//24
R=111.12*180/np.pi

def epoch(y):
    return int(pd.Timestamp(str(y)+'-01-01',tz='UTC').timestamp()*1000)

def check(ok,s):
    if not ok: raise ValueError(s)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(name,obj):
    raw=(obj.to_csv(index=False) if isinstance(obj,pd.DataFrame) else json.dumps(obj,indent=2,allow_nan=False)+'\n').encode()
    f=OUT/name
    if not f.exists():
        with f.open('xb') as fd: fd.write(raw)
    check(f.read_bytes()==raw,'Refusing to change '+str(f))

def load(name):
    return pd.read_csv(OUT/name,float_precision='round_trip',keep_default_na=False)

def xyz(lat,lon):
    a,b=np.radians(lat),np.radians(lon)
    return np.column_stack([np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)])

def distance(v,x):
    return 2*R*np.arcsin(np.minimum(1.,np.linalg.norm(x-v,axis=1)/2))

def catalog(folder,test=False,small=True):
    # The 30-day lookback precedes the first mainshock and is used only for isolation.
    first=epoch(2017 if test else 2004)-30*DAY
    end=epoch(2022) if test else epoch(2017)-28*DAY
    def read(n):
        path=folder/'catalog'/n
        table={p:h for h,p in (line.split() for line in (HERE/'sources.sha256').read_text().splitlines())}
        check(sha(path)==table[n],'Source mismatch '+n)
        return path
    fields=['time','latitude','longitude','depth','mag']
    x=pd.read_parquet(read('catalog.parquet'),columns=fields+['id','type'],
                      filters=[('year','>=',2016 if test else 2003),('year','<=',2021 if test else 2016)])
    x.time=x.time.astype('datetime64[ms, UTC]').astype('int64')
    def restrict(x):
        return x[x.time.between(first,end-1)&x.depth.between(-5,700)&x.latitude.between(-90,90)
                  &x.longitude.between(-180,180)&x.type.eq('earthquake')].copy()
    x=restrict(x)
    x=x[x.mag.ge(2.5)].sort_values(['time','id'],ignore_index=True)
    check(not x.isna().any().any() and x.id.is_unique and np.diff(np.r_[first,x.time,end]).max()<DAY,
          'Invalid primary catalog or gap of a full day')
    info={'keyed':len(x)}
    if small:
        bits=[]
        for i in ([5,6] if test else [2,3,4,5]):
            a=pd.read_csv(read(f'part{i}.csv'),usecols=fields[:-1]+['magnitudo','data_type'],
                          encoding='latin1',low_memory=False).rename(columns={'magnitudo':'mag','data_type':'type'})
            a=restrict(a)
            bits.append(a[a.mag.ge(.95)&a.mag.lt(2.5)])
        a=pd.concat(bits,ignore_index=True)
        info['supplement']=len(a)
        a=a.drop_duplicates(fields).sort_values(fields,ignore_index=True)
        info['duplicates']=info['supplement']-len(a)
        check(not a.isna().any().any(),'Invalid supplement')
        missing=sorted(set(range(first//DAY,end//DAY))-set(a.time//DAY))
        info['missing_utc_days']=[str(pd.Timestamp(q*DAY,unit='ms').date()) for q in missing]
        # Deduplicate near-collisions only against earlier or simultaneous events.
        # This guard cannot condition a historical input on a later arrival.
        z=pd.concat([x[fields],a[fields]],ignore_index=True).sort_values('time',kind='stable')
        t=z.time.to_numpy()
        v=xyz(z.latitude,z.longitude)
        duplicate=set()
        low=np.searchsorted(t,t-2000)
        for j in np.flatnonzero((z.index.to_numpy()>=len(x)) & (low<np.arange(len(t)))):
            if (distance(v[j],v[low[j]:j])<=5.).any():
                duplicate.add(z.index[j]-len(x))
        a=a.drop(index=list(duplicate))
        info['near_collisions']=len(duplicate)
        info['small']=len(a)
        a['id']=''
        x=pd.concat([x,a],ignore_index=True).sort_values(['time','id'],ignore_index=True)
    if small:
        x.attrs['absent']=set(missing)
    return x.rename(columns={'latitude':'lat','longitude':'lon','time':'t'}),info

def verify_separation(frame):
    t=frame.ms_time.to_numpy()
    stop=frame.t1.to_numpy()
    pos=xyz(frame.lat,frame.lon)
    r=frame.radius.to_numpy()
    check(frame.id.is_unique and (np.diff(t)>=0).all() and (np.diff(stop)>=0).all(),'Order or duplicate')
    for i,a in enumerate(np.searchsorted(stop,t,side='right')):
        check((distance(pos[i],pos[a:i])>r[i]+r[a:i]).all(),'Intersecting histories')

def sequences(x,test=False):
    lower=epoch(2017 if test else 2004)
    end=epoch(2022) if test else epoch(2017)-28*DAY
    z=x[x.mag>=3.95].reset_index(drop=True)
    T=z.t.to_numpy()
    rad=np.maximum(10.,10**(-2.44+.59*z.mag.to_numpy()))
    pos=xyz(z.lat,z.lon)
    dates=x.t.to_numpy()
    coord=xyz(x.lat,x.lon)
    mags=x.mag.to_numpy()
    cap=xyz([34.5],[-118])[0]
    cases=[]; rows=[]
    counts=dict(eligible=0,incomplete=0,geography=0,prior=0,inactive=0,kept=0)
    absent=x.attrs['absent']
    prior=np.searchsorted(T,T-30*DAY)
    for i,r in enumerate(z.itertuples()):
        issue=r.t+2*DAY
        start=(issue//HOUR+1)*HOUR
        stop=start+7*DAY
        if r.t<lower or stop>end: continue
        counts['eligible']+=1
        if not absent.isdisjoint(range(r.t//DAY,(stop-1)//DAY+1)):
            counts['incomplete']+=1
            continue
        radius=rad[i]
        if test and np.linalg.norm(pos[i]-cap)<=2*np.sin((600+radius)/(2*R)):
            counts['geography']+=1
            continue
        j=prior[i]
        # The distance upper bound over the causal 30-day window allows a fast rejection.
        a=pos[j:i]-pos[i]
        if (np.einsum('ij,ij->i',a,a)<=(2*np.sin((radius+rad[j:i])/(2*R)))**2).any():
            counts['prior']+=1
            continue
        lo,hi=np.searchsorted(dates,[r.t+1,issue+1])
        d=distance(pos[i],coord[lo:hi])
        which=np.flatnonzero(d<=radius)+lo
        hist=mags[which]
        if not (hist>=2.95).any():
            counts['inactive']+=1
            continue
        counts['kept']+=1
        cases.append(dict(id=r.id,year=pd.Timestamp(r.t,unit='ms').year,ms_time=r.t,cat_end=issue,t0=start,t1=stop,
                          lat=r.lat,lon=r.lon,mag=r.mag,depth=r.depth,radius=radius,age=2.,start=(start-r.t)/DAY,
                          **{f'n{k}':int((hist>=k-.05).sum()) for k in range(3,8)}))
        rows.extend((r.id,int(dates[k]-r.t),mags[k],d[k-lo]/radius) for k in which)
    frame=pd.DataFrame(cases)
    verify_separation(frame)
    check(sum(list(counts.values())[1:])==counts['eligible'],'Counts do not reconcile')
    return frame,pd.DataFrame(rows,columns=['id','ms','mag','r']),counts

def future(x,frame):
    t=x.t.to_numpy()
    mags=x.mag.to_numpy()
    pos=xyz(x.lat,x.lon)
    anchors=xyz(frame.lat,frame.lon)
    after=[]; labels=[]
    for i,r in enumerate(frame.itertuples()):
        a,b=np.searchsorted(t,[r.cat_end+1,r.t1])
        k=np.flatnonzero(distance(anchors[i],pos[a:b])<=r.radius)+a
        labels.append(int(((mags[k]>=3.95)&(t[k]>=r.t0)).any()))
        after.extend((r.id,int(t[j]-r.ms_time),mags[j]) for j in k)
    return pd.DataFrame(after,columns=['id','ms','mag']),np.array(labels,dtype=int)

def build(folder,mode):
    test=mode=='test'
    if test:
        from .search import verify_weights
        verify_weights()
    elif mode!='train': raise ValueError('Wrong phase')
    x,report=catalog(folder,test)
    print({**report,'missing_utc_days':len(report['missing_utc_days'])},flush=True)
    f,obs,counts=sequences(x,test)
    print(counts,flush=True)
    if not test:
        a,f['y']=future(x,f)
        save('after.csv',a)
        print(f.groupby('year').y.agg(['size','sum']),flush=True)
    save(mode+'.csv',f)
    save(mode+'_history.csv',obs)
    save(mode+'_screen.json',dict(rows=report,screen=counts))

if __name__=='__main__': build(Path(sys.argv[2]),sys.argv[1])
