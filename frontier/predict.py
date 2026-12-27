"""Research CLI. Use only observed data from the specified local network."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from globalbench.catalog import distance
from escalation.predict import prepare
from .data import (old,NETS,NEW,DAY,R,PS,context,extras,check,load,save,eligibility,xyz)
from .forward import issue
from .search import verify_model,predict as current
from .controls import predict as controls

def forecast(main,catalog):
    verify_model()
    main=main.reset_index(drop=True)
    check(list(main)==['id','ms_time','mag','depth','lat','lon','region'],'Expected seed fields')
    check(list(catalog)==['region','t','lat','lon','depth','mag'],'Expected catalog fields')
    check(main.region.isin(NEW).all() and catalog.region.isin(NEW).all() and main.id.is_unique,'Unknown network or id')
    check(catalog.t.mod(1).eq(0).all() and catalog.mag.between(2.95,10).all() and
          catalog.depth.between(-5,700).all(),'Invalid observation')
    history=[]; tables={}
    for net,part in main.groupby('region',sort=False):
        _,(s,n,w,e)=NEW[net]
        c=catalog[catalog.region.eq(net)].sort_values('t',kind='stable').reset_index(drop=True)
        tables[net]=c
        check(len(c)>0 and c.lat.between(s,n).all() and c.lon.between(w,e).all() and
              part.lat.between(s,n).all() and part.lon.between(w,e).all(),'Outside network')
        t=c.t.values
        points=xyz(c.lat,c.lon)
        for seed in part.itertuples():
            radius=max(10.,10**(-2.44+.59*seed.mag))
            dy=np.radians(min(seed.lat-s,n-seed.lat))
            dx=np.radians(min(seed.lon-w,e-seed.lon))
            check(min(dy,np.arcsin(np.sin(dx)*np.cos(np.radians(seed.lat))))*R>radius,'Disk crosses edge')
            a,b=np.searchsorted(t,[seed.ms_time+1,seed.ms_time+2*DAY+1])
            center=xyz([seed.lat],[seed.lon])[0]
            delta=points[a:b]-center
            idx=np.flatnonzero(np.einsum('ij,ij->i',delta,delta)<=(2*np.sin(radius/(2*R)))**2)+a
            for j,d in zip(idx,distance(center,points[idx])):
                history.append((seed.id,t[j]-seed.ms_time,c.mag.iat[j],d/radius))
    h=pd.DataFrame(history,columns=['id','ms','mag','r'])
    f=prepare(main.iloc[:,:4],h)
    f[['lat','lon','region']]=main[['lat','lon','region']]
    x=old.inputs(f.assign(region='Japan'),h)
    x['net']=f.region.map(dict(zip(NETS,range(10)))).values
    parts=[]
    for net,part in f.groupby('region',sort=False):
        c=tables[net]
        z=context(c,part)
        z.index=part.index
        parts.append(z.join(extras(c,part)))
    z=issue(f,h,x.join(pd.concat(parts).loc[f.index]))
    out=f[['id','region','cat_end','t0','t1','radius']].copy()
    out[['below4','below5','below6']]=eligibility(f)
    out[PS]=current(z)
    out[['etas4','etas5','etas6']]=controls(z)['full_etas']
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['seeds','catalog','output']: p.add_argument(key,type=Path)
    a=p.parse_args()
    save(a.output,forecast(load(a.seeds),load(a.catalog)))
