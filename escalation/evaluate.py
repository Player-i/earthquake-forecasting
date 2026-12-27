"""Run only after selection. Forecast and verify are distinct commands."""
import json,sys
import numpy as np
import pandas as pd
from .panel import (DEV,EV,ROOT,LEVELS,YS,PS,SEGMENTS,catalog,sequences,labels,save,load,
                    check,sha,verify_separation,xyz,distance)
from .features import features,valid,prior
from .forward import inputs,mixture
from .climb import LOCK,verify_lock,hashes,verify,calibrated
from . import temporal,spatial,issued
FREEZE=EV/'prediction_lock.json'
OLD=('globalbench/test','mechanics/new','crossfield/train','crossfield/test','training_week/issues','oaf/issues')
def earlier():
    data=[]
    for name in OLD:
        cols=['id','ms_time','t1','radius','reg_lat','reg_lon'] if name not in OLD[:2] else [
            'id','ms_time','t1','radius','lat','lon']
        z=pd.read_csv(ROOT/f'results/{name}.csv',usecols=cols,float_precision='round_trip')
        z=z.rename(columns={'reg_lat':'lat','reg_lon':'lon'})
        data.append(z)
    return pd.concat(data,ignore_index=True)
def disjoint(f,old):
    left=xyz(f.lat,f.lon)
    right=xyz(old.lat,old.lon)
    begins,ends,radii=old.ms_time.values,old.t1.values,old.radius.values
    keep=[]
    for i,r in enumerate(f.itertuples()):
        live=(begins<r.t1)&(ends>r.ms_time)
        keep.append((distance(left[i],right[live])>r.radius+radii[live]).all())
    return keep
def global_issues():
    old=load(EV/"previous_geometry.csv") if (EV/"previous_geometry.csv").exists() else earlier()
    save(EV/"previous_geometry.csv",old)
    frames=[]; histories=[]; report={}
    for key in ('early','late'):
        f,h=sequences(catalog(key),SEGMENTS[key][2])
        mask=~f.id.isin(old.id)
        part=f.loc[mask].copy()
        part['segment']=key
        part['disjoint']=disjoint(part,old)
        report[key]=dict(active=len(f),old_id=int((~mask).sum()),retained=len(part),
                         no_previous_overlap=int(part.disjoint.sum()))
        frames.append(part)
        histories.append(h[h.id.isin(part.id)])
    f,h=pd.concat(frames,ignore_index=True),pd.concat(histories,ignore_index=True)
    verify_separation(f)
    check(not f.id.isin(old.id).any(),'Previous seed ID')
    save(EV/'screen.json',report)
    return f,h
def pack(f,reference,**models):
    check(reference.id.equals(f.id),'Spatial order')
    out=f[['id']].copy()
    models['spatial']=reference[['e4','e5','e6']].values
    for name,p in models.items():
        check(np.isfinite(p).all() and p.min()>=0 and p.max()<=1 and
              (np.diff(p,axis=1)<=1e-12).all(),'Probability range or nesting '+name)
        out[[name+str(k) for k in LEVELS]]=p
    return out
def forecast():
    recipe=verify_lock()
    check(not FREEZE.exists(),'Already forecast')
    f,x,c,y=inputs()
    fit=json.loads((DEV/'etas.json').read_text())['2017']
    a,h=global_issues()
    i=issued.issued()
    check(len(set(f.id)&(set(a.id)|set(i.id)))==0 and f.t1.max()<a.ms_time.min()
          and a.t1.max()<=i.ms_time.min(),'Calendar separation')
    save(EV/'global.csv',a)
    save(EV/'history.csv',h)
    save(EV/'issued.csv',i)
    print('Global, issued',len(a),len(i),flush=True)
    tp=valid(temporal.predict(a,h,fit),len(a),interior=False)
    p=mixture(recipe['weights']['history'],tp,x,y,features(a,h))
    gp=pack(a,spatial.global_probs(a,h),model=p,temporal=tp,calibrated=calibrated(tp,recipe['calibration']),
            omori=prior(a))
    save(EV/'global_forecasts.csv',gp)
    print('Global predictions ready',flush=True)
    q=mixture(recipe['weights']['counts'],prior(i),c,y,features(i))
    up=pack(i,spatial.issued_probs(i),model=q,usgs=i[PS].values,omori=prior(i))
    save(EV/'issued_forecasts.csv',up)
    files=[LOCK,EV/'screen.json',EV/'previous_geometry.csv']+[EV/(s+'.csv') for s in ('global','issued','history','global_forecasts','issued_forecasts')]
    save(FREEZE,dict(hashes=hashes(files)))
    print('Forecast lock',sha(FREEZE))
def unlock():
    verify_lock()
    verify(FREEZE)
def outcomes():
    unlock()
    a=load(EV/'global.csv')
    i=load(EV/'issued.csv')
    y=pd.concat([labels(catalog(k),a.loc[a.segment==k].copy())[1] for k in ('early','late')],ignore_index=True)
    z=issued.delayed_labels()
    for filename,f,data in [('global',a,y),('issued',i,z)]:
        check(data.id.equals(f.id) and (np.diff(data[YS].values,axis=1)<=0).all(),'Label order or nesting')
        save(EV/(filename+'_outcomes.csv'),data)
    save(EV/'verification.json',dict(hashes=hashes([FREEZE,EV/'global_outcomes.csv',EV/'issued_outcomes.csv'])))
if __name__=='__main__': {'forecast':forecast,'outcomes':outcomes}[sys.argv[1]]()
