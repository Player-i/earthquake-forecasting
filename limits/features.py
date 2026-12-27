"""Measurable catalog properties, without assuming an exact completeness threshold."""
import numpy as np
import pandas as pd
from scipy.special import xlogy
from ranking.data import DAY,R,check,xyz
from switch.features import FEATURES as OLD

LABELS='Floor Capture TailB NewB OldB Drift Round Quiet Burst Gap Active Pairs fracDepth Silence'.split()
EXTRAS=[p+k for p in ('loc','area') for k in LABELS]+['coreQuiet','coreBurst','decayErr','growthErr','jumpLate','relTail','shiftLow']
FEATURES=tuple(OLD)+tuple(EXTRAS)

def b(mag):
    high=mag[mag>=3.45]
    return np.log10(np.e)*(len(high)+15)/((high-3.45).sum()+15*.45)

def capture(mag):
    return ((mag<3.45).sum()+14)/(len(mag)+20)

def weeks(age,mask=None):
    index=np.ceil(age/7).astype(int)-1
    if mask is not None:index=index[mask]
    return np.bincount(index[index<104],minlength=104)

def distribution(age,mag,dep,depth):
    # 2.95 is the inclusive M3 bin edge. Weekly windows are measured backwards.
    bin_num=np.floor(10*(mag-2.95)+1.e-9).astype(int)
    floor=3+np.bincount(bin_num[bin_num<16],minlength=16).argmax()/10
    recent=age<=90
    now=mag[recent]
    old=mag[~recent]
    rows=weeks(age)
    return [floor,capture(mag),b(mag),b(now),b(old),capture(now)-capture(old),
            (np.sum(np.abs(mag*10-np.rint(mag*10))<1e-7)+5)/(len(mag)+10),
            np.mean(rows==0),np.log1p(rows.max())-np.log1p(rows.mean()),
            age.min(initial=730.),(rows>0).sum(),(weeks(age,mag>=3.45)>=2).sum(),
            np.mean(np.abs(dep-depth)<=10) if len(age) else .5,
            -np.diff(np.r_[730,age,0]).min()]

def deviance(n,count,start):
    p=np.log(2.03/(start+.03))/np.log(2.03/.03)
    rem=n-count
    dev=xlogy(count,count/(n*p))+xlogy(rem,rem/(n*(1-p)))
    return np.sign(count-n*p)*np.sqrt(max(0.,2*dev))

def observed(days,mag,seed):
    first=days<=1
    low=mag<3.45
    def smooth(sel):return (np.sum(low&sel)+2)/(sel.sum()+3)
    return [deviance(len(days),(~first).sum(),1.),deviance(len(days),(days>1.75).sum(),1.75),
            np.diff(np.r_[seed,mag])[~first].max(initial=0.0),
            ((~low).sum()+1)/(len(low)+3),smooth(first)-smooth(~first)]

def extract(c,f):
    t=c.t.values
    check((np.diff(t)>=0).all(),'Time ordering')
    m=c.mag.values
    dep=c.depth.values
    coords=xyz(c.lat,c.lon)
    origins=xyz(f.lat,f.lon)
    ms=f.ms_time.values
    lo,pre,aft,end=np.searchsorted(t,[ms-730*DAY,ms,ms+1,ms+2*DAY+1])
    def sq(r): return (2*np.sin(r/(2*R)))**2
    rows=[]
    for i,r in enumerate(f.itertuples()):
        vec=coords[lo[i]:pre[i]]-origins[i]
        d2=np.einsum('ij,ij->i',vec,vec)
        series=[]
        for radius in (100,300):
            idx=np.flatnonzero(d2<=sq(radius))+lo[i]
            series+=distribution((ms[i]-t[idx])/DAY,m[idx],dep[idx],r.depth)
        ring=np.flatnonzero(d2<=sq(r.radius))+lo[i]
        w=weeks((ms[i]-t[ring])/DAY)
        series.extend([np.mean(w==0),np.log1p(w.max())-np.log1p(w.mean())])
        delta=coords[aft[i]:end[i]]-origins[i]
        j=np.flatnonzero(np.einsum('ij,ij->i',delta,delta)<=sq(r.radius))+aft[i]
        check(len(j)==r.n3 and r.n3>0,'Early observations')
        series+=observed((t[j]-ms[i])/DAY,m[j],r.mag)
        rows.append(series)
    return pd.DataFrame(rows,columns=EXTRAS,index=f.index)
def attach(catalog,f):
    z=pd.concat([extract(catalog[n],g) for n,g in f.groupby('region',sort=False)]).loc[f.index]
    check(np.isfinite(z.values).all(),'Nonfinite inputs')
    return z
