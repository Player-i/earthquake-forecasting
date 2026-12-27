"""Research inference on new active sequences using only the development archive."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from .panel import DEV,DAY,HOUR,LEVELS,check,load,save,epoch
from .features import features,eligibility
from .forward import inputs,mixture
from .climb import verify_lock
from .temporal import predict as etas_predict

def prepare(main,h):
    check(list(main)==['id','ms_time','mag','depth'] and list(h)==['id','ms','mag','r'],
          'Expected only seed and 48-hour observation headers')
    f=main.reset_index(drop=True).copy()
    check(len(f)>0 and f.id.is_unique and set(f.id)==set(h.id) and not f.id.eq('').any()
          and not f.isna().any().any() and not h.isna().any().any() and f.mag.between(2.95,10).all()
          and f.depth.between(-5,700).all() and f.ms_time.between(epoch(2017),epoch(2200)).all()
          and f.ms_time.mod(1).eq(0).all() and h.ms.mod(1).eq(0).all() and h.ms.between(1,2*DAY).all()
          and h.mag.between(2.95,10).all() and h.r.between(0,1).all(),'Invalid issue, timing or distance')
    f['radius']=np.maximum(10.,10**(-2.44+.59*f.mag))
    f['age']=2.
    f['cat_end']=f.ms_time+2*DAY
    f['t0']=(f.cat_end//HOUR+1)*HOUR
    f['t1']=f.t0+7*DAY
    f['start']=(f.t0-f.ms_time)/DAY
    for k in range(3,8):
        f[f'n{k}']=f.id.map(h.mag.ge(k-.05).groupby(h.id).sum())
    return f
def forecast(main,h):
    recipe=verify_lock()
    f=prepare(main,h)
    train,x,_,y=inputs()
    check(not f.id.isin(train.id).any(),'Development seed ID')
    info=json.loads((DEV/'etas.json').read_text())['2017']
    raw=etas_predict(f,h,info)
    q=mixture(recipe['weights']['history'],raw,x,y,features(f,h))
    out=f[['id','cat_end','t0','t1','radius']].copy()
    out[['below'+str(k) for k in LEVELS]]=eligibility(f)
    out[['p'+str(k) for k in LEVELS]]=q
    out[['etas'+str(k) for k in LEVELS]]=raw
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['seeds','history','output']:
        p.add_argument(key,type=Path)
    args=p.parse_args()
    save(args.output,forecast(load(args.seeds),load(args.history)))
