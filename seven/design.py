"""Common intensity measure and target design, for fitting and for scoring."""
import numpy as np
import pandas as pd
from stockman.panel import RegionalBase, snap, features
from stockman.calibrate import triggered
from .io import *
from . import geo

class Base(RegionalBase):
    def sample(self,a,z,density,rng,floor):
        # As stockman.panel, with explicit protection against subtraction
        # roundoff in the tail of a time integral and zero trigger mass.
        sel=np.flatnonzero(self.t<z)
        left=np.maximum(a-self.t[sel],0)
        right=z-self.t[sel]
        lo=self.I(left)
        diff=np.maximum(0,self.I(right)-lo)
        terms=self.ASR[sel]*diff
        bg=self.bg_day_R*(z-a)
        mass=bg+terms.sum()
        need(mass>0,'Empty reference measure')
        n=max(floor,round(density*mass))
        nb=int(rng.binomial(n,bg/mass))
        lat,lon=self.bg_points(nb,rng)
        bt=rng.uniform(a,z,nb)
        if terms.sum()>0:
            count=rng.multinomial(n-nb,terms/terms.sum())
            j=np.repeat(np.arange(len(sel)),count)
        else:
            need(nb==n,'Empty source')
            j=np.array([],dtype=int)
        dt=np.clip(self.I_inv(lo[j]+rng.random(len(j))*diff[j]),left[j],right[j])
        tt=np.clip(self.t[sel[j]]+dt,a,np.nextafter(float(z),float(a)))
        y,x=self.kernel_points(sel[j],rng)
        q=np.column_stack([np.r_[bt,tt],np.r_[lat,y],np.r_[lon,x]])
        need(np.isfinite(q).all() and (q[:,0]>=a).all() and (q[:,0]<z).all(),'Bad integration sample')
        return q[q[:,0].argsort(kind='stable')]

def history(n,c,period,evaluate=False):
    h=meta(DEV/'fits'/(key(n,c,period)+'.json'))
    aux,start,val,test,stop=calendar(n)
    limit=val if period=='val' else test
    need(h['stop']==limit and h['mc']==c/10 and h['period']==period,'Wrong ETAS vintage')
    df=table(n,c,'development')
    left,right=day(n,start),day(n,limit)
    if evaluate:
        left=right
        right=day(n,test if period=='val' else stop)
        if period=='test':
            from .seal import verify
            verify()
            df=pd.concat([df,table(n,c,'held')],ignore_index=True)
    df=df[df.t<right].reset_index(drop=True)
    need(df.t.is_monotonic_increasing and df.eid.is_unique,'Unordered or duplicate')
    matched=df[(df.t>=day(n,start))&(df.t<day(n,limit))]
    need(len(matched)==h['n_train'] and all((matched.m>=k).sum()==h[f'n{k}'] for k in [3,4]),'ETAS training discrepancy')
    dat={k:df[k].to_numpy(float) for k in ['t','la','lo','m']}
    dat.update(mc=c/10,area=h['area'],poly_xy=np.load(paths(n)/'polygon.npy'))
    b=Base(dat,params=h['theta'],m_ref=h['m_ref'])
    b.mu=b.bg_day_R/geo.area(b.poly_xy)
    p={k:h[f'n{k}']/h['n_train'] for k in [3,4]}
    need(0<p[4]<=p[3]<=1,'Insufficient training support')
    return b,p,left,right,day(n,start),df

def design(b,edges,aux_end):
    take=np.flatnonzero((b.t>=edges[0])&(b.t<edges[-1])&(b.m>=3))
    q=np.column_stack([v[take] for v in (b.t,b.la,b.lo)])
    t,y,x=q[:,0],snap(q[:,1]),snap(q[:,2])
    bg=geo.fraction(b.poly_xy,y,x)*b.bg_day_R
    mapped=geo.auxiliary(b,aux_end,y,x)*b.bg_day_R
    back=b.bg_day_R*np.diff(edges)
    # Compute once per disjoint magnitude class. Add the components for
    # each target, rather than subtracting nearly equal large intensities.
    source=[]
    for use in (b.m<3,(b.m>=3)&(b.m<4),b.m>=4):
        if use.any():
            part=triggered(b,use)
            source.append((geo.cells(part,t,y,x),np.maximum(part.expected_region(edges),0.)))
        else: source.append((np.zeros_like(bg),np.zeros_like(back)))
    base=bg+sum(a[0] for a in source)
    mass=b.expected_region(edges)
    np.testing.assert_allclose(back+sum(a[1] for a in source),mass,rtol=1e-6,atol=1e-7)
    need(np.all(base>0) and np.all(mass>0),'Invalid reference')
    mat={}
    for k in (3,4):
        cutoff=k-2
        cell=[bg,mapped,sum(a[0] for a in source[cutoff:])]
        hazard=[back,back,sum(a[1] for a in source[cutoff:])]
        if k>b.mc:
            cell.append(sum(a[0] for a in source[:cutoff]))
            hazard.append(sum(a[1] for a in source[:cutoff]))
        mat[k]=np.column_stack(cell)[b.m[take]>=k],np.column_stack(hazard)
    return take,q,base,mass,mat

def matrix(b,q):
    frame=features(b,q).astype(np.float32)
    need(not set(frame)&{'t','m','eid','is_target','ev','L','index'},'Unapproved features')
    return frame

def seed(c,period,training):
    return 15600+100*c+10*((0 if period=='val' else 2)+(0 if training else 1))
