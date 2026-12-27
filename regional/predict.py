"""Issue regional forecasts using only seed, history and training files."""
import argparse
from pathlib import Path
import numpy as np
from escalation.predict import prepare
from .panel import REGIONS,LEVELS,PS,check,contained,inputs,get,load,save,eligibility,DAY
from .forward import refit
from .search import verify_model,mix
from .reference import predict as temporal

def forecast(seeds,h):
    recipe=verify_model()
    check(list(seeds)==['id','ms_time','mag','depth','lat','lon','region'],'Unexpected seed headers')
    check(seeds.region.isin(REGIONS).all() and np.isfinite(seeds[['lat','lon']].values).all(),'Bad region')
    f=prepare(seeds.iloc[:,:4],h)
    check(h.groupby("id").ms.diff().dropna().ge(0).all(),"History must be chronological")
    f[['lat','lon','region']]=seeds[['lat','lon','region']].reset_index(drop=True)
    check(f.loc[f.region.eq('Taiwan'),'depth'].between(0,70).all(),'Taiwan depth')
    for region,part in f.groupby('region'):
        check(contained(part,region).all(),'Outside reporting domain')
    tr,_,_,x,y=get()
    check(not f.id.isin(tr.id).any() and tr.t1.max()+28*DAY<=f.ms_time.min(),'Reused training period')
    z=inputs(f,h)
    tp=temporal(f,h)
    base=refit(x,y,z,tp)
    p=mix(base,x,y,z,recipe['weights'])
    result=f[['id','region','cat_end','t0','t1','radius']].copy()
    result[['below4','below5','below6']]=eligibility(f)
    result[PS]=p
    result[['etas4','etas5','etas6']]=tp
    return result
if __name__=='__main__':
    c=argparse.ArgumentParser(description=__doc__)
    for arg in ['seeds','history','output']: c.add_argument(arg,type=Path)
    args=c.parse_args()
    save(args.output,forecast(load(args.seeds),load(args.history)))
