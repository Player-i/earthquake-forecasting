"""Train exclusively on the older global replays. No verification data are loaded here."""
from importlib import import_module
import sys
import json
import numpy as np
import pandas as pd
from .cohort import ROOT, HERE, OUT, save, load, check, digest, stamp, DAY, transfer

FIELDS='p learned etas omori mag depth radius n3 n4 n5 n6 n7 age start has_day1 d1_3 d1_4'.split()
NAMES=['p']+[f'r{i:02d}' for i in range(1,13)]
YEARS=[2015,2016,2022,2023]
GRID=[.125,.25,.5]


def logs(y,p):
    q=np.clip(p,1e-6,1-1e-6)
    return np.where(y==1,np.log(q),np.log1p(-q))


def check_features(x):
    a=x[FIELDS].to_numpy(dtype=float)
    counts=x[['n3','n4','n5','n6','n7']].to_numpy()
    check(np.isfinite(a).all() and (np.diff(counts,axis=1)<=0).all() and (counts>=0).all()
          and (counts%1==0).all() and x.n3.ge(1).all()
          and (a[:,:4]>=0).all() and (a[:,:4]<=1).all()
          and x.has_day1.isin([0,1]).all() and (x.d1_3>=x.d1_4).all() and (x.d1_4>=0).all()
          and (x.n4>=x.d1_4).all() and (x.n3-x.n4>=x.d1_3-x.d1_4).all()
          and (x.d1_3%1==0).all() and (x.d1_4%1==0).all()
          and (x.d1_3[x.has_day1==0]==0).all() and (x.age>1).all() and (x.start>x.age).all(),
          'Malformed issue-time features')


def matrix(train,test):
    check(set(train.year.unique())<={2014,*YEARS} and train.t1.max()<=stamp('2024-01-01')
          and train.y.isin([0,1]).all() and train.y.nunique()==2,'Development-only fits required')
    check_features(test)
    x=train[FIELDS].reset_index(drop=True)
    y=train.y.to_numpy(dtype=float)
    z=test[FIELDS].reset_index(drop=True)
    cols=[z.p.values]
    for key in NAMES[1:]:
        fn=import_module('crossfield.'+key).predict
        p=np.asarray(fn(x.copy(),y.copy(),z.copy()),float)
        check(p.shape==(len(z),) and np.isfinite(p).all() and (p>=0).all() and (p<=1).all(),
              'Invalid forecast from '+key)
        cols.append(p)
    return np.column_stack(cols)


def fold(train,year):
    start=stamp(str(year)+'-01-01')
    f=train[(train.year<year)&(train.t1+28*DAY<=start)]
    v=train[train.year==year]
    check(len(v)>0 and f.t1.max()+28*DAY<=v.cat_end.min()
          and not set(f.id)&set(v.id),'Overlapping training clock')
    return f,v


def forward(train):
    out=[]
    for year in YEARS:
        f,v=fold(train,year)
        a=matrix(f,v)
        idx=[0,len(v)//2,len(v)-1]
        for i in idx:
            np.testing.assert_allclose(matrix(f,v.iloc[[i]])[0],a[i],rtol=0,atol=1e-11)
        np.testing.assert_allclose(matrix(f,v.iloc[::-1])[::-1],a,rtol=0,atol=1e-11)
        part=pd.DataFrame(a,columns=NAMES)
        part.insert(0,'year',year)
        part.insert(0,'id',v.id.values)
        part['train_n']=len(f)
        part['last_mature_ms']=f.t1.max()+28*DAY
        out.append(part)
    return pd.concat(out,ignore_index=True)


def verify(name):
    doc=json.loads((OUT/name).read_bytes())
    for n,h in doc['hashes'].items():
        check(digest(ROOT/n)==h,'Lock mismatch '+n)
    return doc


def pins(paths):
    return {str(p.relative_to(ROOT)):digest(p) for p in paths}


def lock():
    train=load('train.csv')
    check_features(train)
    check(train.id.is_unique and set(train.year)=={2014,*YEARS},'Invalid training sample')
    save('forward.csv',forward(train))
    names=['AGENT.md','agents.txt','PROTOCOL.md','older.sha256','newer.sha256',
           'history.py','cohort.py','search.py','evaluate.py']+[k+'.py' for k in NAMES[1:]]
    files=[HERE/n for n in names]+[OUT/n for n in ['early.json','history.csv','train.csv','forward.csv','train_screen.json']]
    files+=[ROOT/n for n in ['training_week/r01.py','training_week/catalog.sha256','training_week/catalog.py',
                               'results/training_week/plan.json','results/training_week/historical_predictions.csv',
                               'oaf/uncertainty.py','oaf/transfer.py','oaf/score.py','stockman/panel.py','results/oaf/issues.csv','results/oaf/base.csv']]
    prev=json.loads((ROOT/'results/training_week/plan.json').read_bytes())['checkpoints']
    for name,h in prev.items():
        check(digest(transfer.CACHE/name)==h,'Changed transfer model '+name)
    save('plan.json',dict(hashes=pins(files),features=FIELDS,rounds=NAMES[1:],
                          checkpoints={f'model_{m}_30.pkl':digest(transfer.CACHE/f'model_{m}_30.pkl') for m in [3,4]}))
    print('Before selection',digest(OUT/'plan.json'))


def choose(z,y,years):
    check(set(years)==set(YEARS) and np.isin(y,[0,1]).all() and z.shape==(len(y),len(NAMES)),
          'Selection requires four training folds')
    w=np.zeros(len(NAMES))
    w[0]=1.
    ledger=[]
    for i,k in enumerate(NAMES[1:],1):
        base=z@w
        next_w=w
        step=score=0.
        eligible=0
        for a in GRID:
            trial=w*(1-a)
            if trial[0]<.125:
                continue
            trial[i]+=a
            q=z@trial
            g=logs(y,q)-logs(y,base)
            robust=(g.sum()-g.max())/(len(y)-1)
            if (robust>=.0005 and min(g[years<2020].mean(),g[years>=2020].mean())>0
                    and sum(g[years==t].mean()>=0 for t in YEARS)>=3
                    and np.mean((q-y)**2)<=np.mean((base-y)**2)):
                eligible+=1
                if robust>score:
                    step,score,next_w=a,robust,trial
        w=next_w
        p=z@w
        ledger.append(dict(round=i,agent=f'method{i:02d}',proposal=k,eligible_steps=eligible,
                           step=step,trimmed_gain_nats=score,seed_weight=w[0],
                           forward_gain=np.exp((logs(y,p)-logs(y,z[:,0])).mean()),
                           forward_brier=np.mean((p-y)**2)))
    check(np.isclose(w.sum(),1) and min(w)>=0 and w[0]>=.125,'Bad weights')
    return w,pd.DataFrame(ledger)


def select():
    verify('plan.json')
    data=load('train.csv')
    x=load('forward.csv').merge(data[['id','year','y']],on=['id','year'],validate='one_to_one')
    check(len(x)==data.year.isin(YEARS).sum(),'Missing forward decisions')
    w,ledger=choose(x[NAMES].values,x.y.values,x.year.values)
    ledger.insert(3,'hypothesis',[s.split(maxsplit=1)[1] for s in (HERE/'agents.txt').read_text().splitlines()])
    ledger['weight']=w[1:]
    save('rounds.csv',ledger)
    save('weights.json',dict(hashes=pins([OUT/'plan.json',OUT/'rounds.csv']),
                            fit_n=len(data),forward_n=len(x),weights=dict(zip(NAMES,w.tolist()))))
    print(ledger[['round','step','weight','forward_gain']].to_string(index=False))
    print('Selection lock',digest(OUT/'weights.json'))


def forecast(test):
    """Apply the frozen weights to complete features. Fit uses only the pinned source rows."""
    recipe=verify('weights.json')
    verify('plan.json')
    z=matrix(load('train.csv'),test)
    return z@np.array([recipe['weights'][k] for k in NAMES])


if __name__=='__main__':
    {'lock':lock,'select':select}[sys.argv[1]]()
