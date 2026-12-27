"""Research CLI. Use only observed data from the specified local network."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from globalbench.catalog import distance
from escalation.predict import prepare
from .data import (NEW,DAY,R,PS,check,load,save,eligibility,xyz)
from .transport import estimate
from .search import verify_model
from ranking import bayes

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
        _,(s,n,w,e),_,start,_=NEW[net]
        check((part.ms_time>=pd.Timestamp(str(start)+"-01-01",tz="UTC").value//1000000).all(),"Prior to forecast period")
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
    pred=estimate(f,h,tables)
    out=f[['id','region','cat_end','t0','t1','radius']].copy()
    out[['below4','below5','below6']]=eligibility(f)
    out[PS]=pred['model']
    out[['etas4','etas5','etas6']]=pred['matched']
    out[['prior4','prior5','prior6']]=pred['prior']
    out[['bayes4','bayes5','bayes6']]=bayes.predict(f,h)
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['seeds','catalog','output']: p.add_argument(key,type=Path)
    a=p.parse_args()
    save(a.output,forecast(load(a.seeds),load(a.catalog)))
