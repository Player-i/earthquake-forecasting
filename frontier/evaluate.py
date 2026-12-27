"""Separate passes for issue-time probabilities and verification outcomes."""
import sys, json
import pandas as pd
import numpy as np
from escalation.evaluate import disjoint
from escalation.spatial import global_probs
from regional import spatial
from . import controls, search, blend
from adaptive import rj
from .forward import cases
from .forward import issue,Q,T
from .data import (old,NEW,EV,DAY,LEVELS,YS,inputs,raw,screen,labels,check,get,save,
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
    z=issue(f,h,inputs(f,h,True))
    q=search.predict(z)
    _,x,m=cases()
    previous=blend.prior(x,m,z)
    ref=controls.predict(z)
    anchor=.5*(previous+ref['full_etas'])
    results=dict(model=q,anchor=anchor,previous=previous,regional=z[Q].values,temporal=z[T].values,**ref)
    train,obs,after,_,_=get()
    a=global_probs(f,h)
    b=spatial.predict(f,h,train,obs,after)
    check(a.id.equals(f.id) and b.id.equals(f.id),'Spatial order')
    results.update(spatial=a[['e4','e5','e6']].values,local_marks=b[['e4','e5','e6']].values,generic_rj=rj.predict(f))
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
    save(FREEZE,dict(hashes=hashes([LOCK]+[EV/(s+'.csv') for s in ['issues','histories','forecasts','overlap_geometry']])))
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
