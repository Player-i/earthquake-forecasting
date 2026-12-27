"""Geodesic observations in the 48 hours following a seed. No outcome inputs."""
import importlib
import numpy as np
import pandas as pd
from .data import (NETS,prev,DAY,R,xyz,DEV,HERE,check,sha,save,load,cases)
FAMILIES=tuple('f%02d'%i for i in range(1,13))

def samples(c,issues):
    t=c.t.to_numpy()
    check(np.all(t[1:]>=t[:-1]),'Unsorted reports')
    coords=xyz(c.lat,c.lon)
    centers=xyz(issues.lat,issues.lon)
    mag=c.mag.to_numpy()
    dep=c.depth.to_numpy()
    low,upper=np.searchsorted(t,[issues.ms_time,issues.ms_time+2*DAY],side='right')
    for j,r in enumerate(issues.itertuples()):
        center=centers[j]
        points=coords[low[j]:upper[j]]
        displacement=points-center
        dist2=np.einsum('ij,ij->i',displacement,displacement)
        def inside(rad):return dist2 <= (2*np.sin(rad/(2*R)))**2
        keep=inside(4*r.radius)
        inner=inside(r.radius)[keep]
        check(inner.sum()==r.n3 and r.n3>0,'Count discrepancy')
        idx=np.flatnonzero(keep)+low[j]
        lon=np.radians(r.lon)
        east=np.array([-np.sin(lon),np.cos(lon),0.])
        north=np.cross(center,east)
        # Azimuthal equidistant coordinates centered on the seed.
        xy=points[keep]@np.array([east,north]).T
        distance=2*R*np.arcsin(np.sqrt(dist2[keep])/2)
        xy*= (distance/np.maximum(np.linalg.norm(xy,axis=1),1e-15))[:,None]
        rows=np.column_stack([(t[idx]-r.ms_time)/DAY,mag[idx],xy,dep[idx]])
        seed=np.array([0,r.mag,0.,0.,r.depth])
        a,b=np.vstack([seed,rows[inner]]),rows[~inner]
        a.flags.writeable=False
        b.flags.writeable=False
        yield a,b,float(r.radius)

def columns(name):
    fields=importlib.import_module('pulse.'+name).NAMES
    check(3<=len(fields)<=6 and len(fields)==len(set(fields)),'Bad feature names')
    return [name+'_'+k for k in fields]
def extract(f,catalog,names):
    fun=[importlib.import_module('pulse.'+n).features for n in names]
    groups=[]
    for net,g in f.groupby('region',sort=False):
        v=[]
        for obs,env,r in samples(catalog[net],g):
            v.append(np.concatenate([np.asarray(fn(obs,env,r),float) for fn in fun]))
        groups.append(pd.DataFrame(v,index=g.index,columns=sum([columns(n) for n in names],[])))
    a=pd.concat(groups).loc[f.index]
    check(np.isfinite(a.values).all(),'Invalid feature')
    return a

def development():
    f,_,_=cases()
    check(len(f)==13801,'Training cohort')
    catalog={n:prev.raw(n) for n in NETS}
    a=extract(f,catalog,FAMILIES)
    save(DEV/'activity.csv',f[['id']].join(a))
    print('Training observations and features',a.shape)
if __name__=='__main__':development()
