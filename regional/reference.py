"""Conditional temporal ETAS re-estimated within each network before the fold."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import json
from escalation import temporal
from .panel import DEV,REGIONS,get,check,epoch,DAY,save,load,FOLDS,valid
def fit_one(region):
    f,h,a,x,y=get()
    local=f.loc[f.region.eq(region)]
    rows=temporal.records(local,h,a)
    params={}
    out=[]
    for lo,hi in FOLDS+((2017,None),):
        keep=local.t1.le(epoch(lo)-28*DAY)
        info=temporal.fit(rows[:int(keep.sum())])
        params[str(lo)]=info
        if hi:
            new=local.loc[local.year.between(lo,hi-1)]
            part=new[['id']].copy()
            part[['t4','t5','t6']]=valid(temporal.predict(new,h,info),len(new),interior=False)
            out.append(part)
        print(region,lo,info['events'],round(info['b'],4),flush=True)
    save(DEV/(region+'.json'),params)
    save(DEV/(region+'.csv'),pd.concat(out,ignore_index=True))
def predict(f,h):
    p=[]
    for region in REGIONS:
        part=f.loc[f.region.eq(region)]
        fit=json.loads((DEV/(region+'.json')).read_text())['2017']
        v=part[['id']].copy()
        v[['t4','t5','t6']]=valid(temporal.predict(part,h,fit),len(part),interior=False)
        p.append(v)
    return pd.concat(p).set_index('id').loc[f.id].values
def forward(f):
    df=pd.concat([load(DEV/(region+'.csv')) for region in REGIONS],ignore_index=True)
    check(f.id.equals(df.id),'Reference order')
    return df[['t4','t5','t6']].values
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(fit_one,REGIONS))
