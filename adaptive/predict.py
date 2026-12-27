"""Standalone research predictions from the frozen recipe. No verification inputs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from escalation.predict import prepare
from .data import old,NETS,NEW,DAY,R,PS,context,check,load,save,eligibility
from .forward import issue,T,Q
from .search import predict as blend,verify_model
from .controls import predict as controls

def forecast(main,h,background):
    verify_model()
    check(list(main)==['id','ms_time','mag','depth','lat','lon','region'],'Seed fields')
    check(list(background)==['region','t','lat','lon','mag'],'Background fields')
    check(main.region.isin(NEW).all() and background.region.isin(NEW).all(),'Unknown network')
    check(background.t.mod(1).eq(0).all() and background.mag.between(2.95,10).all(),'Background data')
    check(h.groupby('id').ms.diff().dropna().ge(0).all(),'Out of order history')
    f=prepare(main.iloc[:,:4],h)
    f[['lat','lon','region']]=main[['lat','lon','region']].reset_index(drop=True)
    x=old.inputs(f.assign(region='Japan'),h)
    x['net']=f.region.map(dict(zip(NETS,range(8)))).values
    parts=[]
    for net,part in f.groupby('region',sort=False):
        _,(s,n,w,e),_=NEW[net]
        cat=background.loc[background.region.eq(net)].sort_values('t')
        check(len(cat)>0 and cat.lat.between(s,n).all() and cat.lon.between(w,e).all(),'Background bounds')
        dlat=np.radians(np.minimum(part.lat-s,n-part.lat))
        dlon=np.radians(np.minimum(part.lon-w,e-part.lon))
        check(part.lat.between(s,n).all() and part.lon.between(w,e).all() and
              (np.minimum(dlat,np.arcsin(np.sin(dlon)*np.cos(np.radians(part.lat))))*R>part.radius).all(),'Seed disk')
        q=context(cat,part)
        q.index=part.index
        parts.append(q)
    z=issue(f,h,x.join(pd.concat(parts).loc[f.index]))
    out=f[['id','region','cat_end','t0','t1','radius']].copy()
    out[['below4','below5','below6']]=eligibility(f)
    out[PS]=blend(z)
    out[T+Q]=z[T+Q]
    out[['context4','context5','context6']]=controls(z)['context_etas']
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['seeds','history','background','output']: p.add_argument(key,type=Path)
    a=p.parse_args()
    save(a.output,forecast(load(a.seeds),load(a.history),load(a.background)))
