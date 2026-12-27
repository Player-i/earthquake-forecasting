"""Development-only construction. Never consumes forecast probabilities or scored test data."""
from hashlib import sha256
import numpy as np
import pandas as pd
from escalation import panel as old
from escalation.features import features,eligibility,loss,valid
from escalation.panel import DAY,HOUR,LEVELS,YS,PS,ROOT,xyz,distance,R,check,load,save,sha,epoch
from escalation.temporal import FOLDS
HERE=ROOT/'renewal'
DEV=ROOT/'results/renewal/dev'
EV=DEV.parent/'evaluation'
ARMS=('early','late')
AGES=(10,18,27,41,55)
LAGS=(0,0,3,5,7,7,7,9)
def matrix(f,h=None):
    z=features(f,h)
    z[['lat','lon']]=f[['lat','lon']].to_numpy()
    if h is None:
        cols=['lag','inc3','inc4','inc5']
        z[cols]=f[cols].to_numpy()
    else:
        z['lag']=1.
        z['inc3']=z.n3-z.d1
        z['inc4']=z.n4-z.d1_4
        z['inc5']=f.id.map(((h.ms>DAY)&(h.mag>=4.95)).groupby(h.id).sum()).to_numpy()
    check((z.inc3>=z.inc4).all() and (z.inc4>=z.inc5).all() and (z.inc5>=0).all()
          and z.lag.between(0,z.age).all() and np.isfinite(z.values).all(),'Observation window or counts')
    return z
def early():
    f,h,a,y=[load(old.DEV/(key+'.csv')) for key in ('train','history','after','outcomes')]
    b=a.merge(f[['id','ms_time','t0']],on='id',validate='m:1')
    mx=b[b.ms+b.ms_time>=b.t0].groupby('id').mag.max().reindex(f.id).fillna(0.).values
    check(f.id.equals(y.id) and np.array_equal(y[YS].values,binary(mx)),'Prior labels')
    return f,matrix(f,h),mx
def binary(y):
    return (y[:,None]>=np.array(LEVELS)-.05).astype(int)
def sample_lag(event,age):
    return LAGS[sha256(f'{event}/{age}'.encode()).digest()[0]%len(LAGS)]
def late():
    # Chronological greedy exclusion uses only earlier accepted epicentral disks.
    # Require no aftershock activity to reserve a disk. Inactive windows are screened later.
    x=old.catalog('dev')
    stop=old.SEGMENTS['dev'][2]
    t=x.t.values
    m=x.mag.values
    pos=xyz(x.lat,x.lon)
    radius=np.maximum(10.,10**(-2.44+.59*m))
    cap=xyz([34.5],[-118])[0]
    ok=np.linalg.norm(pos-cap,axis=1)>2*np.sin((600+radius)/(2*R))
    ix=np.flatnonzero(ok & (m>=3.95) & (t+63*DAY<=stop))
    accepted=np.zeros(len(ix),dtype=bool)
    lo=np.searchsorted(t[ix],t[ix]-63*DAY,side='right')
    for j,i in enumerate(ix):
        a=ix[lo[j]:j][accepted[lo[j]:j]]
        d=pos[a]-pos[i]
        if (np.einsum('ij,ij->i',d,d)<=(2*np.sin((radius[i]+radius[a])/(2*R)))**2).any(): continue
        accepted[j]=True
    ix=ix[accepted]
    print('Late seeds',len(ix),flush=True)
    ids=x.id.values
    lat,lon,depth=x.lat.values,x.lon.values,x.depth.values
    rows=[]
    # First find active disks. Restrict distance calculations to contemporaneous sources.
    ends=np.searchsorted(t,t[ix]+63*DAY)
    for i,end in zip(ix,ends):
        delta=pos[i+1:end]-pos[i]
        select=np.flatnonzero(np.einsum('ij,ij->i',delta,delta)<=(2*np.sin(radius[i]/(2*R)))**2)+i+1
        if not len(select): continue
        elapsed=t[select]-t[i]
        mags=m[select]
        for age in AGES:
            obs=(elapsed>0)&(elapsed<=age*DAY)
            if not obs.any(): continue
            lag=sample_lag(ids[i],age)
            recent=obs&(elapsed>(age-lag)*DAY)
            cutoff=t[i]+age*DAY
            t0=(cutoff//HOUR+1)*HOUR
            t1=t0+7*DAY
            target=mags[(t[select]>=t0)&(t[select]<t1)]
            rows.append(dict(id=f'{ids[i]}/{age}',event=ids[i],year=x.time.iat[i].year,ms_time=t[i],
                cat_end=cutoff,t0=t0,t1=t1,mag=m[i],lat=lat[i],lon=lon[i],depth=depth[i],radius=radius[i],
                age=age,start=(t0-t[i])/DAY,lag=lag,**{f'n{k}':int((mags[obs]>=k-.05).sum()) for k in range(3,8)},
                **{f'inc{k}':int((mags[recent]>=k-.05).sum()) for k in (3,4,5)},maximum=target.max(initial=0.)))
    f=pd.DataFrame(rows)
    check((f.groupby('event').t0.diff().dropna()>=7*DAY).all() and f.t1.max()<=stop,'Overlapping targets')
    return f
def inputs(arm):
    if arm=='early': return early()
    check(arm=='late','Arm')
    f=load(DEV/'late.csv')
    mx=f.pop('maximum').values
    return f,matrix(f),mx
if __name__=='__main__':
    save(DEV/'late.csv',late())
    for arm in ARMS:
        f,x,m=inputs(arm)
        print(arm,len(f),'positives',binary(m).sum(axis=0),'crossings',(binary(m)*eligibility(x)).sum(axis=0))
