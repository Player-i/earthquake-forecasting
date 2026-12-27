"""Detect changes during the observed window. All event times are relative to the seed."""
import numpy as np
import pandas as pd
from scipy.special import xlogy, logsumexp
from ranking.data import DAY,R,check,xyz
from globalbench.catalog import distance

CUTS = np.array([.25,.5,.75,.9])
SHIFTS = np.array([2.,5.,12.])
def clock(days):
    n = len(days)
    u = np.log1p(days/.03)/np.log1p(2/.03)
    after = n - np.searchsorted(u,CUTS,side='right')
    before = n-after
    dev = xlogy(after,after/(n*(1-CUTS)))+xlogy(before,before/(n*CUTS))
    z = np.sign(after-n*(1-CUTS))*np.sqrt(2*np.maximum(dev,0))
    # Count-conditional likelihood for a normalized piecewise density.
    bf = np.outer(after,np.log(SHIFTS))-n*np.log1p(np.outer(1-CUTS,SHIFTS-1))
    return dict(zClock=(u.mean()-.5)*np.sqrt(12*n),scanUp=z.max(initial=0.),
                scanDown=-z.min(initial=0.),switchBF=logsumexp(bf)-np.log(bf.size),
                lastClockGap=(1-u[-1])*(n+1))

def process(days,mag,loc):
    # mag and loc include seed as entry zero. Tied timestamps cannot trigger one another.
    n=len(days)
    times=np.r_[0.,days]
    mass=10**(.8*(mag-3))
    rate=mass/(2-times+.03)
    branch=0.
    for start in range(1,n+1,128):
        take=np.arange(start,min(start+128,n+1))
        lag=times[take,None]-times[None,:take[-1]]
        chord=R*(loc[take,None]-loc[None,:take[-1]])
        d2=np.einsum('ijk,ijk->ij',chord,chord)
        weights=(lag>0)*mass[:take[-1]]/((.03+np.maximum(lag,0))*(1+d2/25))
        branch+=np.sum(1-weights[:,0]/weights.sum(axis=1))
    peak=np.argmax(mag)
    tail=loc[peak+1:]
    gap=np.diff(times)
    half=n//2
    left=days<=1
    data=clock(days)
    data.update(splitEnergy=np.log1p(mass[1:][~left].sum())-np.log1p(mass[1:][left].sum()),
        trendM=mag[-half:].mean()-mag[1:1+half].mean() if half else 0.,
        follow=n-peak, recenter=(distance(tail,loc[peak])<distance(tail,loc[0])).mean() if n>peak else 0.,
        restart=np.log((gap[:-1]+.001)/(gap[1:]+.001)).max(initial=0.),
        branch=branch/n,daughter=rate[1:].sum()/rate.sum())
    bins=np.minimum((days*4).astype(int),7)
    peak_m=np.zeros(8)
    np.maximum.at(peak_m,bins,mag[1:])
    for k,(count,high) in enumerate(zip(np.bincount(bins,minlength=8),peak_m)):
        data['tBin'+str(k)]=int(count)
        data['peakBin'+str(k)]=high
    return data

def evidence(c,f):
    t=c.t.values
    check((np.diff(t)>=0).all(),'Unsorted catalog')
    m=c.mag.values
    coords=xyz(c.lat,c.lon)
    seed=xyz(f.lat,f.lon)
    ms=f.ms_time.values
    a,b,d,e=np.searchsorted(t,[ms-730*DAY,ms,ms+1,ms+2*DAY+1])
    rows=[]
    for i,r in enumerate(f.itertuples()):
        cen=seed[i]
        def radii(begin,end):
            shift=coords[begin:end]-cen
            return np.einsum('ij,ij->i',shift,shift)
        narrow,wide,local=(2*np.sin(np.array([r.radius,3*r.radius,30.])/(2*R)))**2
        prior=radii(a[i],b[i])
        space=radii(d[i],e[i])
        sel=np.flatnonzero(space<=narrow)+d[i]
        check(len(sel)==r.n3 and r.n3>0,'History mismatch')
        days=(t[sel]-ms[i])/DAY
        row=process(days,np.r_[r.mag,m[sel]],np.vstack([cen,coords[sel]]))
        past=m[a[i]:b[i]][prior<=local]
        ring=np.flatnonzero((space>narrow)&(space<=wide))+d[i]
        early=(t[ring]<=ms[i]+DAY).sum()
        row.update(localSlope=np.log10(np.e)*(len(past)+15)/((past-2.95).sum()+15*.45),
            shellEarly=early,shellLate=len(ring)-early,shellMax=m[ring].max(initial=0),
            shellPrior=((prior>narrow)&(prior<=wide)).sum())
        rows.append(row)
    return pd.DataFrame(rows,index=f.index)

def attach(catalog,f):
    x=pd.concat([evidence(catalog[n],g) for n,g in f.groupby('region',sort=False)]).loc[f.index]
    check(np.isfinite(x.values).all(),'Nonfinite observation')
    return x

FEATURES = ('zClock','scanUp','scanDown','switchBF','lastClockGap','splitEnergy','trendM',
            'follow','recenter','restart','branch','daughter','localSlope','shellEarly',
            'shellLate','shellMax','shellPrior') + tuple(col+str(b) for b in range(8) for col in ('tBin','peakBin'))
