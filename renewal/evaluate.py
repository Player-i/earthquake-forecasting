"""Only execute with frozen parameter recipes, then lock predictions before scoring."""
import json,sys
import numpy as np
import pandas as pd
from escalation import predict as parent
from escalation import spatial
from escalation.climb import calibrated,verify_lock as original,verify,hashes
from .data import EV,PS,YS,LEVELS,inputs,old,check,load,save,sha,matrix,valid
from .cohorts import METADATA,PERIODS,global_cases,late_cases,catalog
from .corrected import interval_spatial
from .issued import delayed_labels
from .search import locked,LOCK,final
from .forward import baseline
FREEZE=EV/'forecast_lock.json'
VERIFIED=EV/'verification.json'
def pack(f,**predictions):
    df=f[['id']].copy()
    for name,p in predictions.items():
        if isinstance(p,pd.DataFrame):
            check(p.id.equals(f.id),'ETAS order')
            p=p[['e4','e5','e6']].values
        df[[name+str(k) for k in LEVELS]]=valid(p,len(f),interior=False)
    return df
def early_preds(f,h,weights):
    prev=parent.forecast(f[['id','ms_time','mag','depth']],h)
    check(prev.id.equals(f.id) and np.array_equal(prev.t0,f.t0) and np.array_equal(prev.t1,f.t1),'Parent')
    tp=prev[['etas4','etas5','etas6']].values
    pp=prev[PS].values
    dev,x,y=inputs('early')
    check(dev.t1.max()<f.ms_time.min(),'Calendar')
    new=final(weights,x,y,matrix(f,h),pp)
    return pack(f,model=new,parent=pp,temporal=tp,calibrated=calibrated(tp,original()['calibration']),
                spatial=spatial.global_probs(f,h))
def strip(x):
    return x.assign(lag=0.,inc3=0.,inc4=0.,inc5=0.)
def late_preds(f,weights):
    dev,x,y=inputs('late')
    check(dev.t1.max()<f.ms_time.min(),'Calendar')
    z=matrix(f)
    base=baseline(x,y,z)
    p=final(weights,x,y,z,base)
    reduced=final(weights,strip(x),y,strip(z))
    return pack(f,model=p,usgs=f[PS].values,spatial=spatial.issued_probs(f),
                interval=interval_spatial(f),cumulative=reduced,base=base)
def forecast():
    weights=locked()['weights']
    check(not FREEZE.exists(),'Already forecast')
    l,late_report=late_cases()
    f,h,early_report=global_cases(l)
    save(EV/'screen.json',dict(early=early_report,late=late_report))
    print(early_report,late_report,flush=True)
    save(EV/'late.csv',l)
    save(EV/'early.csv',f)
    save(EV/'history.csv',h)
    save(EV/'early_forecasts.csv',early_preds(f,h,weights['early']))
    print('Early forecasts complete',flush=True)
    save(EV/'late_forecasts.csv',late_preds(l,weights['late']))
    files=METADATA+[EV/f'{s}.csv' for s in ('early','late','history','early_forecasts','late_forecasts')]
    save(FREEZE,dict(hashes=hashes(files+[EV/'screen.json',LOCK])))
    print('Locked',sha(FREEZE))
def verify_predictions():
    locked()
    verify(FREEZE)
def outcomes():
    verify_predictions()
    check(not VERIFIED.exists(),'Already scored')
    f=load(EV/'early.csv')
    l=load(EV/'late.csv')
    y=pd.concat([old.labels(catalog(k),f.loc[f.segment==k].copy())[1] for k in PERIODS],ignore_index=True)
    u=delayed_labels(l)
    for arm,frame,data in [('early',f,y),('late',l,u)]:
        check(data.id.equals(frame.id) and data.id.is_unique and (np.diff(data[YS].values,axis=1)<=0).all(),
              'Labels or ordering')
        save(EV/f'{arm}_outcomes.csv',data)
    save(VERIFIED,dict(hashes=hashes([FREEZE,EV/'early_outcomes.csv',EV/'late_outcomes.csv'])))
if __name__=='__main__': {'forecast':forecast,'outcomes':outcomes}[sys.argv[1]]()
