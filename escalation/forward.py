"""Blind development forecasts. No selection or score feedback in this process."""
import importlib,sys,json,traceback
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
from .panel import DEV,HERE,DAY,YS,PS,ROOT,save,load,sha,epoch,check
from .features import ARMS,features,valid
from .temporal import FOLDS
ROUNDS=tuple(f'r{i:02d}' for i in range(1,19))
def inputs():
    f,h,y=[load(DEV/(s+'.csv')) for s in ('train','history','outcomes')]
    check(f.id.equals(y.id),'Training order')
    return f,features(f,h),features(f),y[YS].values
def propose(name,x,y,z,verify=False):
    fn=importlib.import_module('escalation.'+name).predict
    def forecast(a):
        return valid(fn(x.copy().reset_index(drop=True),y.copy(),a.copy().reset_index(drop=True)),len(a))
    p=forecast(z)
    if verify:
        idx=np.linspace(len(z)-1,0,min(len(z),9),dtype=int)
        check(np.allclose(forecast(z.iloc[idx]),p[idx],rtol=1e-7,atol=1e-9),'Batch-dependent proposal')
    return p
def mixture(weights,base,x,y,z):
    p=weights['base']*base
    for name,w in weights.items():
        if name!='base':
            p=p+w*propose(name,x,y,z)
    return valid(p,len(z),interior=False)
def forward(name):
    dest=DEV/'forward'/(name+'.csv')
    source=HERE/(name+'.py')
    digest=sha(source)
    stamp=dest.with_suffix('.json')
    if stamp.exists():
        meta=json.loads(stamp.read_text())
        check(digest==meta['source'] and (not meta['ok'] or meta['predictions']==sha(dest)),name)
        return name,meta['ok']
    f,*arms,y=inputs()
    parts=[]
    try:
        for lo,hi in FOLDS:
            tr=f.t1.le(epoch(lo)-28*DAY).values
            te=f.year.between(lo,hi-1).values
            check(f.loc[tr,'t1'].max()+28*DAY<=f.loc[te,'ms_time'].min(),'Maturity')
            part=f.loc[te,['id']].copy()
            for arm,x in zip(ARMS,arms):
                part[[arm+str(k) for k in (4,5,6)]]=propose(name,x[tr],y[tr],x[te],lo==FOLDS[0][0])
            parts.append(part)
    except Exception:
        save(stamp,dict(ok=False,source=digest,error=traceback.format_exc()))
        return name,False
    check(sha(source)==digest,'Source changed')
    save(dest,pd.concat(parts,ignore_index=True))
    save(stamp,dict(ok=True,source=digest,predictions=sha(dest)))
    return name,True
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        for result in pool.map(forward,sys.argv[1:] or ROUNDS):
            print(result,flush=True)
