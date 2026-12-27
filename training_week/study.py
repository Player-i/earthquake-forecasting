"""Pre-benchmark simulations, no issued OAF comparisons or later test records."""
from importlib import import_module
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from oaf import uncertainty
from .catalog import (catalog, check, digest, fixed, issues, outcomes, transfer,
                      HERE, OUT, DAY, CUT, LAST)

FIELDS='p0 etas mag radius depth n3 n4 n5 n6 n7 age start'.split()
NAMES=['p0']+[f'r{i:02d}' for i in range(1,13)]
YEARS=['train2022','train2023']
GRID=(.125,.25,.5,.75)


def output(obj):
    return (json.dumps(obj,allow_nan=False,indent=2)+'\n').encode()


def logs(p,y):
    p=np.clip(p,1e-6,1.-1e-6)
    return np.where(y==1, np.log(p),np.log1p(-p))


def matrix(x):
    features=x[FIELDS].copy()
    check(np.isfinite(features.values).all() and (features.n3>=1).all(),'Bad input')
    result=features[['p0']].copy()
    for name in NAMES[1:]:
        fn=import_module('training_week.'+name).forecast
        p=np.asarray(fn(features.copy()),float)
        check(p.shape==(len(x),) and np.isfinite(p).all()
              and ((p>=0)&(p<=1)).all(), 'Bad output for '+name)
        result[name]=p
    return result


def inputs():
    x=pd.read_csv(OUT/'issues.csv',float_precision='round_trip')
    z=pd.read_csv(OUT/'start.csv',float_precision='round_trip')
    check(x.id.equals(z.id) and x.id.is_unique and set(x.split)==set(YEARS+['gap','validation']),
          'Incomplete simulation')
    check((x.t1-x.t0==7*DAY).all() and (x.t1<=LAST).all()
          and (x.t1+28*DAY<=CUT).equals(x.split.isin(YEARS))
          and (x.t0>=CUT).equals(x.split.eq('validation')), 'Changed partitions')
    return x.merge(z,on='id',validate='one_to_one')


def lock():
    x=inputs()
    z=matrix(x)
    # Check row locality in addition to only providing the declared features.
    local=np.vstack([matrix(x.iloc[[i]]).values for i in range(len(x))])
    np.testing.assert_allclose(z.values,local,atol=1e-13,rtol=0)
    z.insert(0,'id',x.id)
    fixed(OUT/'proposals.csv',z.to_csv(index=False).encode())
    paths=[HERE/k for k in ['catalog.sha256','catalog.py','study.py','PROTOCOL.md',
                            'AGENT.md','agents.txt']+[n+'.py' for n in NAMES[1:]]]
    paths.extend(OUT/k for k in ['issues.csv','start.csv','proposals.csv'])
    paths.extend([Path(transfer.__file__),Path(uncertainty.__file__)])
    plan=dict(hashes={str(p.relative_to(HERE.parent)):digest(p) for p in paths},
              checkpoints={f'model_{m}_30.pkl':digest(transfer.CACHE/f'model_{m}_30.pkl') for m in (3,4)})
    fixed(OUT/'plan.json', output(plan))
    print('Candidate lock',digest(OUT/'plan.json'))


def verify():
    for name,pin in json.loads((OUT/'plan.json').read_bytes())['hashes'].items():
        check(digest(HERE.parent/name)==pin,'Changed '+name)
    x=inputs()
    z=pd.read_csv(OUT/'proposals.csv',float_precision='round_trip')
    check(z.id.equals(x.id),'Proposal misalignment')
    np.testing.assert_array_equal(z[NAMES].values,matrix(x).values)
    return x,z[NAMES].values


def choose(z,year,y):
    check(z.shape==(len(year),len(NAMES)) and len(y)==len(year)
          and set(year)==set(YEARS) and np.isin(y,[0,1]).all(), 'Training only')
    weights=np.zeros(len(NAMES))
    weights[0]=1.
    steps=[]
    for j in range(1,len(NAMES)):
        best=0.
        step=0.
        next_w=weights
        p=z@weights
        for w in GRID:
            candidate=weights*(1-w)
            candidate[j]=w
            if candidate[0] < .125:
                continue
            q=z@candidate
            gains=logs(q,y)-logs(p,y)
            trimmed=[]
            for tag in YEARS:
                m=tag==year
                if (np.unique(y[m]).size<2 or
                    ((q[m]-y[m])**2).sum()>((p[m]-y[m])**2).sum()):
                    break
                g=gains[m]
                trimmed.append(float((g.sum()-g.max())/(len(g)-1)))
            if len(trimmed)==2 and min(trimmed)>=.0005 and min(trimmed)>best:
                next_w,step,best=candidate,w,min(trimmed)
        weights=next_w
        steps.append(dict(round=j,agent=f'early{j:02d}',proposal=NAMES[j],step=step,
                          minimum_trimmed_nats=best,anchor_weight=weights[0],
                          train_gain=np.exp((logs(z@weights,y)-logs(z[:,0],y)).mean())))
    check(np.isclose(weights.sum(),1.) and weights.min()>=0 and weights[0]>=.125,'Bad weights')
    return weights,pd.DataFrame(steps)


def train(folder):
    x,z=verify()
    train=x.split.isin(YEARS).values
    c=catalog(folder)
    # Truncate before computing any responses used by the search.
    past=c[c.t<CUT-28*DAY]
    y=outcomes(past,x[train])
    w,steps=choose(z[train],x.split.values[train],y)
    fixed(OUT/'train.csv',pd.DataFrame(dict(id=x.id[train],y4=y)).to_csv(index=False).encode())
    fixed(OUT/'rounds.csv',steps.to_csv(index=False).encode())
    pred=x.loc[x.split.eq('validation'),['id','t0','t1','p0','etas']].copy()
    pred['candidate']=z[pred.index]@w
    fixed(OUT/'predictions.csv',pred.to_csv(index=False).encode())
    doc=dict(plan=digest(OUT/'plan.json'),weights=dict(zip(NAMES,w.tolist())),
             hashes={n:digest(OUT/n) for n in ('predictions.csv','rounds.csv','train.csv')})
    fixed(OUT/'recipe.json',output(doc))
    print('Frozen validation predictions',len(pred),digest(OUT/'recipe.json'))
    print(steps.to_string(index=False))


def summarize(y,p,ref,groups):
    gain=logs(p,y)-logs(ref,y)
    lo,hi=uncertainty.ci(gain,groups)
    return dict(n=len(y),hits=int(y.sum()),expected=p.sum(),gain=np.exp(gain.mean()),
                lo=lo,hi=hi,brier=np.mean((p-y)**2),
                below1=int((p<.01).sum()),above99=int((p>.99).sum()),
                observed_below5=int((np.exp(logs(p,y))<.05).sum()),
                pos_nats=gain[y==1].sum(),neg_nats=gain[y==0].sum(),
                drop_best=np.exp((gain.sum()-gain.max())/(len(y)-1)))


def replay(y):
    x,z=verify()
    doc=json.loads((OUT/'recipe.json').read_bytes())
    check(digest(OUT/'plan.json')==doc['plan'],'Plan drift')
    for f,h in doc['hashes'].items():
        check(digest(OUT/f)==h,'Changed '+f)
    train=x.split.isin(YEARS).values
    labels=pd.read_csv(OUT/'train.csv')
    check(labels.id.tolist()==x.id[train].tolist(),'Wrong history')
    w,ledger=choose(z[train],x.split.values[train],labels.y4.values)
    np.testing.assert_array_equal(w,[doc['weights'][n] for n in NAMES])
    fixed(OUT/'rounds.csv',ledger.to_csv(index=False).encode())
    p=pd.read_csv(OUT/'predictions.csv',float_precision='round_trip')
    val=x[x.split=='validation']
    check(p.id.tolist()==val.id.tolist() and y.id.tolist()==val.id.tolist()
          and y.y4.isin([0,1]).all(),'Validation drift')
    np.testing.assert_array_equal(p.candidate.values,z[val.index]@w)
    groups=uncertainty.components(val)
    table=pd.DataFrame([dict(model=name,**summarize(y.y4.values,p[name].values,p.p0.values,groups))
                        for name in ['p0','etas','candidate']])
    fixed(OUT/'scores.csv',table.to_csv(index=False).encode())
    print(table.round(6).to_string(index=False))


def validate(folder):
    x,_=verify()
    # Recheck the input-only calendar before scoring the frozen forecasts.
    check((OUT/'recipe.json').exists(),'No validation forecast lock')
    c=catalog(folder)
    fixed(OUT/'issues.csv',issues(c).to_csv(index=False).encode())
    val=x[x.split=='validation']
    y=pd.DataFrame(dict(id=val.id,y4=outcomes(c,val)))
    fixed(OUT/'labels.csv',y.to_csv(index=False).encode())
    replay(y)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['lock','train','validate','replay'])
    parser.add_argument('folder',type=Path,nargs='?')
    args=parser.parse_args()
    if args.action=='lock':
        lock()
    elif args.action=='replay':
        replay(pd.read_csv(OUT/'labels.csv'))
    elif args.folder is None:
        parser.error('source directory required')
    else:
        {'train':train,'validate':validate}[args.action](args.folder)
