"""Apply a fixed candidate once to an already-studied historical panel."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from .catalog import OUT,HERE,check,fixed,digest,LAST
from .study import output, matrix, NAMES, verify, summarize
from oaf import score,uncertainty

RECIPE='89e7c7c552e4b80c16fca0287f97c858e35884b6fbcfeaf70180a84a0f34785f'
BASE=OUT.parent/'oaf'


def predict(x):
    """Column names and meanings are the same as in the training_week simulation."""
    check(digest(OUT/'recipe.json')==RECIPE,'Changed candidate recipe')
    doc=json.loads((OUT/'recipe.json').read_bytes())
    check(doc['plan']==digest(OUT/'plan.json'),'Changed candidate plan')
    for name,pin in json.loads((OUT/'plan.json').read_bytes())['hashes'].items():
        check(digest(HERE.parent/name)==pin,'Changed '+name)
    return matrix(x).values@np.array([doc['weights'][n] for n in NAMES])


def freeze():
    sim,_=verify()
    val=sim[sim.split=='validation']
    old=pd.read_csv(OUT/'predictions.csv',float_precision='round_trip')
    np.testing.assert_allclose(predict(val),old.candidate.values,atol=1e-13,rtol=0)
    x=score.read('issues').merge(score.read('base'),on='id',validate='one_to_one')
    x=x[x.n3>=1].reset_index(drop=True)
    check(len(x)==47 and x.id.is_unique and not set(sim.id)&set(x.id)
          and x.t0.min()>LAST and (x.index_time<x.t0).all()
          and (x.cat_end<x.t0).all(),'Invalid historical cohort')
    f=x[['id','split','t0','t1','cat_end','reg_lat','reg_lon','radius','n3','n4']].copy()
    f['p0']=x.climbed4
    f['candidate']=predict(x.rename(columns={'climbed4':'p0','etas4':'etas'}))
    pred=OUT/'historical_predictions.csv'
    fixed(pred,f.to_csv(index=False).encode())
    files=[HERE/'TRANSFER.md',Path(__file__),BASE/'issues.csv',BASE/'base.csv',pred]
    doc=dict(recipe_sha256=RECIPE,hashes={str(p.relative_to(HERE.parent)):digest(p) for p in files})
    fixed(OUT/'historical_lock.json',output(doc))
    print(digest(OUT/'historical_lock.json'))


def assess(expected):
    check(digest(OUT/'historical_lock.json')==expected,'Changed historical freeze')
    freeze()
    f=pd.read_csv(OUT/'historical_predictions.csv',float_precision='round_trip')
    prior=OUT.parent/'chron'/'cases.csv'
    x=score.read('issues').query('n3>=1').reset_index(drop=True)
    y=score.outcomes(x)[:,1]
    ref=score.reference(x)[:,1]
    c=pd.read_csv(prior,float_precision='round_trip')
    check(c.id.equals(f.id) and c.id.equals(x.id) and np.array_equal(y,c.y4)
          and np.array_equal(ref,c.USGS),'Historical benchmark mismatch')
    rows=[]
    for name,m in [('all',np.ones(len(f),bool)),('earlier',f.split=='dev'),('later',f.split=='test')]:
        groups=uncertainty.components(x[m])
        p=ref[m]
        yy=y[m]
        ceiling=1./np.exp(np.mean(np.log(np.where(yy==1,p,1-p))))
        for key,q in [('USGS',p),('SCEDC30',f.p0.values[m]),('candidate',f.candidate.values[m])]:
            stats=summarize(yy,q,p,groups)
            check(stats['gain']<=ceiling<1.50,'Bad ceiling')
            rows.append(dict(panel=name,model=key,**stats,ceiling=ceiling))
    scores=pd.DataFrame(rows)
    fixed(OUT/'historical_scores.csv',scores.to_csv(index=False).encode())
    print(scores.round(5).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--score',metavar='LOCK_SHA256')
    args=parser.parse_args()
    if args.score:
        assess(args.score)
    else:
        freeze()
