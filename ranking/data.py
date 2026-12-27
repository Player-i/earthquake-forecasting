"""Causal sequence features. Development is confined to the ten older networks."""
from pathlib import Path
import os,json
import numpy as np
import pandas as pd
from frontier import data as prev
from frontier.forward import cases as source
from frontier.search import verify_model as verify_prior
from frontier.data import (DAY,R,ROOT,PS,YS,LEVELS,valid,save,load,check,labels,old,epoch,
        sha,loss,binary,eligibility,verify_separation,xyz,context,sequences,extras)
from escalation import temporal
from globalbench.catalog import distance
BASE=Path(os.environ.get('QUAKE_WORKDIR','.'))/'ranking'
HERE=ROOT/'ranking'
DEV=ROOT/'results/ranking/dev'
EV=DEV.parent/'evaluation'
NETS=prev.NETS
NEW={'WestChina':('china',(23,45,75,110),2009,2017,2024),
     'Philippines':('philippines',(8,21,115,130),2015,2019,2026)}
RS=['r4','r5','r6']
def path(net,test):
    return BASE/NEW[net][0]/('test.parquet' if test else 'train.parquet')
def raw(net,test=False):
    p=path(net,test)
    check(sha(p)==json.loads((DEV/'sources.json').read_text())[net][int(test)],'Source hash')
    _,(s,n,w,e),lo,start,hi=NEW[net]
    x=pd.read_parquet(p)
    x=x[x.lat.between(s,n)&x.lon.between(w,e)&x.mag.ge(2.95)&x.depth.between(-5,700)].copy()
    x['id']=net+'/'+x.id.astype(str)
    check(x.id.is_unique and x.notna().all().all() and x.mag.lt(10).all() and
          x.t.between(epoch(2017 if test else lo),epoch(hi if test else 2017)-1).all(),'Invalid records')
    x['time']=pd.to_datetime(x.t,unit='ms',utc=True)
    return x.sort_values(['t','id'],ignore_index=True)
def screen(net,test=False):
    c=raw(net,test)
    _,(s,n,w,e),lo,start,end=NEW[net]
    stop=epoch(end) if test else epoch(2017)-28*DAY
    f,h=sequences(c[c.t.between(epoch(start if test else lo),stop-1)].reset_index(drop=True),stop)
    lat=np.radians(f.lat.values)
    dy=np.radians(np.minimum(f.lat.values-s,n-f.lat.values))
    dx=np.radians(np.minimum(f.lon.values-w,e-f.lon.values))
    f=f.loc[np.minimum(dy,np.arcsin(np.sin(dx)*np.cos(lat)))*R>f.radius.values].reset_index(drop=True)
    f['region']=net
    return f,h[h.id.isin(f.id)].reset_index(drop=True)
def intensity(mag,d,age):
    return np.sum(10**(.8*(mag-4))/((age+.1)*(1+(d/5)**2)))
def dynamic(c,f):
    t=c.t.values
    check((np.diff(t)>=0).all(),'Time order')
    m=c.mag.values
    dep=c.depth.values
    pts=xyz(c.lat,c.lon)
    seeds=xyz(f.lat,f.lon)
    ms=f.ms_time.values
    lo,pre,aft,end=np.searchsorted(t,[ms-730*DAY,ms,ms+1,ms+2*DAY+1])
    rows=[]
    for i,r in enumerate(f.itertuples()):
        cen=seeds[i]
        a,b=lo[i],pre[i]
        d=pts[a:b]-cen
        prior=np.flatnonzero(np.einsum('ij,ij->i',d,d)<=(2*np.sin(15/R))**2)+a
        d=pts[aft[i]:end[i]]-cen
        obs=np.flatnonzero(np.einsum('ij,ij->i',d,d)<=(2*np.sin(r.radius/(2*R)))**2)+aft[i]
        check(len(obs)==r.n3 and (t[obs]>ms[i]).all(),'Time range')
        magnitude=np.r_[r.mag,m[obs]]
        changes=np.diff(magnitude)
        jumps=changes[changes>=.2-1e-12]
        dt=(t[obs]-ms[i])/DAY
        gaps=np.diff(np.r_[0,dt])
        point=np.vstack([cen,pts[obs]])
        step=distance(point[1:],point[:-1])
        radial=distance(point,cen)
        energy=intensity(magnitude[:-1],distance(point[:-1],point[-1]),2-np.r_[0.,dt[:-1]])
        history=intensity(m[prior],distance(pts[prior],cen),(ms[i]-t[prior])/DAY)
        old=(ms[i]-t[prior[m[prior].argmax()]])/DAY if len(prior) else 731.
        rank=(m[prior]<max(magnitude)).mean() if len(prior) else .5
        z=R*(point-cen)
        z-=np.outer(z@cen,cen)
        z-=z.mean(axis=0)
        values=np.linalg.eigvalsh(z.T@z/len(z))[-2:]+.25
        rows.append(dict(lastStep=step[-1],meanStep=step.mean(),maxStep=step.max(),
            ups=len(jumps),downs=int((changes<=-.2+1e-12).sum()),upMean=jumps.mean() if len(jumps) else 0.,
            minGap=gaps.min(),lastGap=gaps[-1],waitingCV=gaps.std()/gaps.mean(),
            outward=radial[-1]-radial[-2],stress=energy,historyStress=history,oldMaxAge=old,
            rankMag=rank,relDepth=abs(np.median(dep[obs])-r.depth),axisRatio=values[0]/values[1]))
    return pd.DataFrame(rows,index=f.index)
def development():
    recipe=verify_prior()
    f,x,y=source()
    take=f.year.ge(2010)
    f=f[take].reset_index(drop=True)
    x=x[take].reset_index(drop=True)
    scores=np.zeros((len(x),3))
    for name,w in recipe['weights'].items():
        filename='anchor' if name=='parent' else name
        q=load(prev.DEV/'proposals'/(filename+'.csv'))
        check(q.id.equals(f.id),'OOF id mismatch')
        scores+=w*q[PS].values
    rows=[]
    for net,g in f.groupby('region',sort=False):
        rows.append(dynamic(prev.raw(net),g))
    z=pd.concat(rows).loc[f.index]
    z[RS]=valid(scores,len(x))
    check(np.isfinite(z.values).all(),'Missing features')
    save(DEV/'dynamic.csv',f[['id']].join(z))
    print('Earlier forward rows',len(f),flush=True)
def cases():
    f,x,y=source()
    take=f.year.ge(2010)
    f=f[take].reset_index(drop=True)
    z=load(DEV/'dynamic.csv')
    check(z.id.equals(f.id),'Order')
    return f,x[take].reset_index(drop=True).join(z.drop(columns='id')),y[take.values]
def summary(c):
    # Raw catalog summary, no target weeks. Same last two pre-2017 years everywhere.
    v=c.loc[c.t.between(epoch(2015),epoch(2017)-28*DAY-1)]
    check(len(v)>0,'Missing analog history')
    return np.array([v.mag.mean(),(v.mag>=3.45).mean(),(v.mag>=3.95).mean(),(v.mag>=4.95).mean(),
                     np.log1p(np.maximum(0,v.depth)).mean(),(v.depth>=60).mean(),
                     (abs(v.mag*10-np.rint(v.mag*10))<1e-5).mean()])
def fit_local():
    save(DEV/'sources.json',{n:[sha(path(n,v)) for v in (False,True)] for n in NEW})
    matrix=np.stack([summary(prev.raw(n)) for n in NETS])
    for net in NEW:
        c=raw(net)
        f,h=screen(net)
        a,_=labels(c,f)
        info=temporal.fit(temporal.records(f,h,a))
        score=np.sqrt((((matrix-summary(c))/np.maximum(.03,matrix.std(0)))**2).mean(1))
        select=np.argsort(score)[:3]
        weights=np.exp(-score[select]); weights/=weights.sum()
        proxies={NETS[k]:float(w) for k,w in zip(select,weights)}
        save(DEV/(net+'.json'),dict(proxies=proxies,params=info,n=len(f)))
        print(net,'local ETAS training',len(f),info['events'],proxies,flush=True)
if __name__=='__main__': development();fit_local()
