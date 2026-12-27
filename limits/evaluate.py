"""Separate passes for issue-time probabilities and verification outcomes."""
import sys, json
import pandas as pd
import numpy as np
from escalation.evaluate import disjoint
from escalation.spatial import global_probs
from regional import spatial
from . import transport, search
from escalation import predict as global_model
from .data import (old,NEW,EV,DAY,LEVELS,YS,raw,screen,labels,check,save,
                   load,valid,verify_separation,sha)
from .search import LOCK,verify_model,hashes,verify
FREEZE=EV/'prediction_lock.json'
VERIFY=EV/'label_lock.json'
def build():
    earlier=EV/'overlap_geometry.csv'
    if not earlier.exists():
        save(earlier,load(old.EV/'overlap_geometry.csv'))
    prev=load(earlier)
    rows=[];hist=[]
    for net in NEW:
        f,h=screen(net,True)
        f['disjoint']=disjoint(f,prev)
        print(net,len(f),int(f.disjoint.sum()),flush=True)
        rows.append(f); hist.append(h)
    f=pd.concat(rows,ignore_index=True)
    verify_separation(f.sort_values('ms_time',ignore_index=True))
    return f,pd.concat(hist,ignore_index=True)
def models(f,h):
    check((f.cat_end==f.ms_time+2*DAY).all() and (f.t0>f.cat_end).all() and
          (f.t1-f.t0==7*DAY).all(),'Forecast clock')
    cats={net:pd.concat([raw(net),raw(net,True)],ignore_index=True) for net in NEW}
    results=transport.estimate(f,h,cats)
    prior=global_model.forecast(f[['id','ms_time','mag','depth']],h)
    check(prior.id.equals(f.id) and np.array_equal(prior.t0,f.t0),'Global alignment')
    old_etas=prior[['etas4','etas5','etas6']].values
    a=global_probs(f,h)
    check(a.id.equals(f.id),'Spatial alignment')
    results.update(spatial=a[['e4','e5','e6']].values,global_etas=old_etas,
                   global_blend=prior[['p4','p5','p6']].values)
    out=f[['id']].copy()
    for name,v in results.items(): out[[name+str(k) for k in LEVELS]]=valid(v,len(f),interior=False)
    return out
def forecast():
    verify_model()
    check(not FREEZE.exists() and not VERIFY.exists(),'Already frozen')
    f,h=build()
    save(EV/'issues.csv',f)
    save(EV/'histories.csv',h)
    save(EV/'forecasts.csv',models(f,h))
    from .features import attach
    cats={net:pd.concat([raw(net),raw(net,True)],ignore_index=True) for net in NEW}
    save(EV/'regimes.csv',f[['id']].join(attach(cats,f)[['locQuiet','locDrift']]))
    save(FREEZE,dict(hashes=hashes([LOCK]+[EV/(s+'.csv') for s in ['issues','histories','forecasts','overlap_geometry','regimes']])))
    print('Frozen',sha(FREEZE))
def replay():
    verify_model();verify(FREEZE)
    f,h=load(EV/'issues.csv'),load(EV/'histories.csv')
    p=models(f,h)
    saved=load(EV/'forecasts.csv')
    pd.testing.assert_frame_equal(p,saved,check_exact=True)
    print(len(p),'issues, all probabilities exactly reproduced')
def outcomes():
    verify_model(); verify(FREEZE)
    check(not VERIFY.exists(),'Already scored')
    f=load(EV/'issues.csv')
    y=pd.concat([labels(raw(n,True),f[f.region==n])[1] for n in NEW],ignore_index=True)
    check(y.id.equals(f.id) and (np.diff(y[YS].values,axis=1)<=0).all(),'Target mismatch')
    save(EV/'outcomes.csv',y)
    save(VERIFY,dict(hashes=hashes([FREEZE,EV/'outcomes.csv'])))
if __name__=='__main__': {'forecast':forecast,'replay':replay,'outcomes':outcomes}[sys.argv[1]]()
