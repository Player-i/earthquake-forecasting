"""One independent ETH fit per input history and training cutoff."""
import sys,os,time
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
from .io import *
sys.path.insert(0,str(ROOT/'etasfast'))
import etasfast as ef

def train(n,c,period):
    a,s,v,k,end=calendar(n)
    need(period in ('val','test'),'Invalid vintage')
    limit=v if period=='val' else k
    conf=cfg(n)
    z=table(n,c,'development')
    z=z[z.t<day(n,limit)].copy()
    x=z[['la','lo','m']].rename(columns={'la':'latitude','lo':'longitude','m':'magnitude'})
    x['time']=pd.to_datetime(np.rint(z.t*86400000).astype('int64'),unit='ms',origin=a)
    need(x.time.max()<pd.Timestamp(limit),'Late data')
    zone=ef.Zone(x,np.load(paths(n)/'polygon.npy'),mc=c/10,delta_m=.1,auxiliary_start=a,
                 timewindow_start=s,timewindow_end=limit,coppersmith_multiplier=conf['coppersmith_multiplier'],
                 earth_radius=6378.1)
    t=z[z.t>=day(n,s)]
    need(zone.n_t==len(t) and zone.n_s==len(z),'History mismatch')
    np.testing.assert_allclose(zone.catalog.magnitude,x.loc[zone.catalog.index].magnitude,rtol=0,atol=1e-12)
    res=ef.fit(zone,conf['theta_0'],free_background=False,tol=.001)
    need(res['history'][-1]<.001,'Convergence '+key(n,c,period))
    return dict(catalog=n,mc=c/10,period=period,m_ref=zone.mc_min,theta=res['theta'],area=zone.area,
                start=s,stop=limit,n_aux=len(z)-len(t),n_train=len(t),
                n3=int((t.m>=3).sum()),n4=int((t.m>=4).sum()),n_pairs=zone.n_pairs,
                iterations=res['iterations'],convergence=res['history'][-1])
def job(task):
    n,c,period=task
    p=DEV/'fits'/(key(*task)+'.json')
    start=time.monotonic()
    r=train(*task)
    write(p,r)
    print(n,c,period,r['n_train'],r['n_pairs'],r['iterations'],r['n3'],r['n4'],round(time.monotonic()-start,2),flush=True)

# Only unique histories. The same SCEDC M3 rows are reused in all three comparisons.
UNIQUE=[(n,c) for n,c in TASKS if not(n.startswith('SCEDC') and c!=CUTS[n])]
if __name__=='__main__':
    big=['ComCat_25','WHITE_06','SaltonSea_10','SCEDC_20']
    jobs=[(n,c,t) for t in ['test','val'] for n,c in UNIQUE]
    jobs.sort(key=lambda j: (0 if j[0] in big and j[1]<30 else 1,j[2]))
    with ProcessPoolExecutor(max_workers=int(os.environ.get('WORKERS',3))) as pool:
        list(pool.map(job,jobs))
