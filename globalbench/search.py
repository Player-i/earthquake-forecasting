"""Prequential development and fixed stepwise mixing. No evaluation data."""
from importlib import import_module
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from .catalog import ROOT,OUT,HERE,DAY,check,save,sha,load,epoch
from . import features as fe,physics as ph

MODELS=[f'r{i:02}' for i in range(1,13)]
NAMES=['base']+MODELS
STEPS=[.125,.25,.5,.75]

def loss(y,p):
    q=np.clip(np.asarray(p),1e-6,1-1e-6)
    return np.where(np.asarray(y)==1,-np.log(q),-np.log1p(-q))

def pins(paths):
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}

def verify(name):
    a=json.loads((OUT/name).read_bytes())
    for n,h in a['hashes'].items(): check(sha(ROOT/n)==h,'Changed input '+n)
    return a

def verify_weights():
    a=verify('weights.json')
    verify('plan.json')
    return a

def predict(t,y,v):
    check(list(t.columns)==list(v.columns) and not set(t)&set('id lat lon year t1 t0 cat_end y y4 USGS'.split()),
          'Input boundary')
    check(len(y)==len(t) and set(np.unique(y))=={0,1},'Bad development outcomes')
    result={'base':v.base.to_numpy(),'adjusted':fe.adjusted(t,y,v)}
    for k in MODELS:
        fn=import_module('globalbench.'+k).predict
        a=np.asarray(fn(t.copy(),y.copy(),v.copy()),float)
        check(a.shape==(len(v),) and np.isfinite(a).all() and (a>=0).all() and (a<=1).all(),'Invalid forecast '+k)
        result[k]=a
    return pd.DataFrame(result)

def train_input(x,frames,key,year):
    k=fe.ARMS[key]
    if not k: return frames[key].assign(base=frames[key].omori)
    a=load(f'fit_{k}_{year}.csv')
    t,v=ph.fold(x,year)
    check(a.id.tolist()==x.iloc[np.sort(np.r_[t,v])].id.tolist(),'ETAS rows misaligned')
    return frames[key].assign(base=x.id.map(a.set_index('id').base))

def forward():
    x=load('train.csv')
    check(x.id.is_unique and x.year.between(2004,2016).all(),'Expected development data')
    frames=fe.build('train')
    rows=[]
    for yr in ph.FOLDS:
        i,j=ph.fold(x,yr)
        y=x.iloc[i].y.to_numpy(float)
        for key in fe.ARMS:
            f=train_input(x,frames,key,yr)
            t,v=[f.iloc[ids].reset_index(drop=True) for ids in (i,j)]
            p=predict(t,y,v)
            if yr==ph.FOLDS[0]:
                idx=[len(v)-1,0,len(v)//2]
                q=predict(t,y,v.iloc[idx].reset_index(drop=True))
                np.testing.assert_allclose(q,p.iloc[idx],rtol=0,atol=1e-10,err_msg='Order or batch dependence')
            rows.append(p.assign(arm=key,fold=yr,id=x.id.iloc[j].values,nfit=len(i)))
        print('Forward predictions',yr,len(i),len(j),flush=True)
    return pd.concat(rows,ignore_index=True)

def planned_files():
    study=['AGENT.md','PROTOCOL.md','ideas.txt','sources.sha256','catalog.py','etas.py','plate.py',
           'physics.py','features.py','search.py','evaluate.py']+[k+'.py' for k in MODELS]
    inputs=['train.csv','train_plate.csv','train_screen.json','after.csv','train_history.csv','forward.csv']
    return [HERE/n for n in study]+[OUT/n for n in inputs]+sorted(OUT.glob('fit_*'))+[
        ROOT/'training_week/r01.py', ROOT/'results/oaf/issues.csv', ROOT/'results/oaf/base.csv']

def lock():
    save('forward.csv',forward())
    save('plan.json',dict(hashes=pins(planned_files()),selection='forward only',order=NAMES,steps=STEPS))
    print('Preselection digest',sha(OUT/'plan.json'))

def choose(a,arm):
    z=a[NAMES].values
    y=a.y.values
    f=a.fold.values
    check(set(f)==set(ph.FOLDS) and a.id.is_unique and set(np.unique(y))=={0,1},'Selection needs forward folds')
    w=np.zeros(len(NAMES)); w[0]=1.
    records=[]
    for j,k in enumerate(MODELS,1):
        incumbent=z@w
        best=0.; chosen=0.; updated=w
        for step in STEPS:
            p=(1-step)*incumbent+step*z[:,j]
            d=loss(y,incumbent)-loss(y,p)
            trimmed=(d.sum()-d.max())/(len(d)-1)
            if (w[0]*(1-step)>=1/64 and trimmed>=.00025 and trimmed>best
                and sum(d[f==i].mean()>=0 for i in ph.FOLDS)>=3
                and min(d[f<2013].mean(),d[f>=2013].mean())>0
                and np.mean((p-y)**2)<=np.mean((incumbent-y)**2)):
                chosen=step; best=trimmed
                updated=w*(1-step); updated[j]+=step
        w=updated
        records.append(dict(arm=arm,round=j,proposal=k,step=chosen,trimmed=best,
                         initial_loss=loss(y,z[:,0]).mean(),loss=loss(y,z@w).mean(),
                         brier=np.mean((z@w-y)**2)))
    check(w[0]>=1/64 and np.isclose(w.sum(),1.) and min(w)>=0,'Invalid weights')
    for r,weight in zip(records,w[1:]): r['final_weight']=weight
    return w,records

def select():
    verify('plan.json')
    forward_predictions=load('forward.csv')
    x=load('train.csv')
    check(set(forward_predictions.arm)==set(fe.ARMS),'Missing arms')
    weights={}; rows=[]
    for key in fe.ARMS:
        v=forward_predictions[forward_predictions.arm==key]
        check(v.id.tolist()==x.loc[x.year>=2009,'id'].tolist(),'Missing fold rows')
        a=v.merge(x[['id','y']],on='id',validate='one_to_one')
        w,trace=choose(a,key)
        weights[key]=dict(zip(NAMES,w.tolist()))
        rows.extend(trace)
        print(key,'development only',len(a),round(trace[0]['initial_loss'],6),round(trace[-1]['loss'],6),
              [k for k,p in weights[key].items() if p])
    save('rounds.csv',pd.DataFrame(rows))
    save('weights.json',dict(hashes=pins([OUT/'plan.json',OUT/'rounds.csv']),weights=weights))
    print('Model digest',sha(OUT/'weights.json'))

if __name__=='__main__': {'lock':lock,'select':select}[sys.argv[1]]()
