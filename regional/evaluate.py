"""Test population builder and first-crossing forecast lock. Label pass is separate."""
import json,sys
import numpy as np
import pandas as pd
from escalation import predict as original
from escalation.evaluate import disjoint
from escalation.spatial import global_probs
from escalation.climb import hashes,verify
from .panel import (EV,ROOT,REGIONS,DAY,get,check,verify_separation,inputs,
                    catalog,sequences,PS,YS,LEVELS,valid,save,load,labels,sha)
from . import reference,spatial
from .forward import refit
from .search import verify_model,mix,calibrated,LOCK
FREEZE=EV/'prediction_lock.json'
VERIFY=EV/'label_lock.json'
def geometry():
    if (EV/'overlap_geometry.csv').exists(): return load(EV/'overlap_geometry.csv')
    prior=[]
    for path,reg in [('escalation/evaluation/previous_geometry',False),('escalation/evaluation/global',False),
                     ('renewal/evaluation/older_issued',True),('renewal/evaluation/early',False),
                     ('renewal/evaluation/late',True)]:
        cols=['ms_time','t1','radius']+(['reg_lat','reg_lon'] if reg else ['lat','lon'])
        v=pd.read_csv(ROOT/('results/'+path+'.csv'),usecols=cols,float_precision='round_trip')
        prior.append(v.rename(columns={'reg_lat':'lat','reg_lon':'lon'}))
    return pd.concat(prior,ignore_index=True).drop_duplicates(ignore_index=True)
def build():
    earlier=geometry()
    save(EV/'overlap_geometry.csv',earlier)
    all_cases=[]; histories=[]
    for region in REGIONS:
        f,h=sequences(catalog(region,True),region,True)
        f['disjoint']=disjoint(f,earlier)
        print(region,len(f),int(f.disjoint.sum()),flush=True)
        all_cases.append(f);histories.append(h)
    f=pd.concat(all_cases,ignore_index=True)
    verify_separation(f.sort_values('ms_time',ignore_index=True))
    return f,pd.concat(histories,ignore_index=True)
def models(f,h,recipe):
    train,obs,after,x,y=get()
    check(not train.id.isin(f.id).any() and train.t1.max()+28*DAY<=f.ms_time.min(),'Split leakage')
    z=inputs(f,h)
    tp=reference.predict(f,h)
    pp=refit(x,y,z,tp)
    q=mix(pp,x,y,z,recipe['weights'])
    cp=calibrated(tp,z,recipe['calibration'])
    global_p=original.forecast(f[['id','ms_time','mag','depth']],h)
    check(global_p.id.equals(f.id) and np.array_equal(global_p.t0,f.t0),'Transfer alignment')
    a=global_probs(f,h)
    b=spatial.predict(f,h,train,obs,after)
    check(a.id.equals(f.id) and b.id.equals(f.id),'Spatial alignment')
    return dict(model=q,regional_parent=pp,transfer=global_p[PS].values,temporal=tp,calibrated=cp,
                spatial=a[['e4','e5','e6']].values,local_marks=b[['e4','e5','e6']].values)
def forecast():
    recipe=verify_model()
    check(not FREEZE.exists(),'Already frozen')
    f,h=build()
    save(EV/'issues.csv',f)
    save(EV/'histories.csv',h)
    out=f[['id']].copy()
    for name,p in models(f,h,recipe).items():
        out[[name+str(k) for k in LEVELS]]=valid(p,len(f),interior=False)
    save(EV/'forecasts.csv',out)
    save(FREEZE,dict(hashes=hashes([LOCK]+[EV/(s+'.csv') for s in ['issues','histories','forecasts','overlap_geometry']])))
    print('Locked',sha(FREEZE))
def outcomes():
    verify_model()
    verify(FREEZE)
    check(not VERIFY.exists(),'Already scored')
    f=load(EV/'issues.csv')
    rows=[labels(catalog(region,True),f.loc[f.region.eq(region)])[1] for region in REGIONS]
    y=pd.concat(rows,ignore_index=True)
    check(f.id.equals(y.id) and (np.diff(y[YS].values,axis=1)<=0).all(),'Nesting')
    save(EV/'outcomes.csv',y)
    save(VERIFY,dict(hashes=hashes([FREEZE,EV/'outcomes.csv'])))
if __name__=='__main__': {'forecast':forecast,'outcomes':outcomes}[sys.argv[1]]()
