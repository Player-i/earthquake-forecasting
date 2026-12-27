"""Freeze both sets of weekly probabilities before any comparison with outcomes."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from oaf import score
from .cohort import (OUT, ROOT, DAY, check, digest, load, save, uncertainty,
                     events, outcomes, inputs)
from .search import forecast, logs, pins, verify

META='id ms_time t0 t1 reg_lat reg_lon radius mag has_day1'.split()
REFS=['learned','etas','omori','p','candidate','no_first_day']


def original():
    x=score.read('issues').merge(score.read('base'),on='id',validate='one_to_one')
    x=x.loc[x.n3>=1].reset_index(drop=True)
    d=load('history.csv')
    check(len(x)==47 and x.id.equals(d.id) and (x.cat_end==d.issue_cutoff).all()
          and (x.index_time<x.t0).all(),'Invalid issue histories')
    x=x.merge(d[['id','d1_3','d1_4','has_day1']],on='id',validate='one_to_one')
    return inputs(x.rename(columns={'climbed4':'learned','etas4':'etas'}))


def apply(x):
    check(x.id.is_unique and 'y' not in x and 'y4' not in x,'Require issue-only inputs')
    a=x[META+['p','learned','etas','omori']].copy()
    a['candidate']=forecast(x)
    a['no_first_day']=forecast(x.assign(d1_3=0,d1_4=0,has_day1=0))
    np.testing.assert_allclose(forecast(x.iloc[::-1])[::-1],a.candidate,atol=1e-11,rtol=0)
    return a


def freeze():
    x=load('test.csv')
    old=original()
    prev=pd.read_csv(ROOT/'results/training_week/historical_predictions.csv',float_precision='round_trip')
    check(old.id.equals(prev.id),'Historical benchmark changed')
    np.testing.assert_allclose(old.p,prev.candidate,rtol=0,atol=1e-13)
    f=load('train.csv')
    check(f.t1.max()+28*DAY < min(x.cat_end.min(),old.cat_end.min()),'Noncausal training calendar')
    check(not set(f.id)&(set(x.id)|set(old.id)) and not set(old.id)&set(x.id),
          'Reused event across samples')
    check(x.year.isin([2025,2026]).all() and x.id.is_unique and 'y' not in x,'Unexpected simulation')
    merged=pd.concat([x[META],old[META]],ignore_index=True)
    check(len(np.unique(uncertainty.components(merged.assign(t0=merged.ms_time))))==len(merged),
          'Overlapping history or target')
    save('validation.csv',apply(x).assign(year=x.year))
    save('issued.csv',apply(old).assign(split=old.split))
    files=[OUT/n for n in ['weights.json','validation.csv','issued.csv','test.csv','test_screen.json']]
    save('lock.json',dict(hashes=pins(files),primary='all 47 historical issues vs issued USGS',
                          validation='all isolated replay sequences vs previous frozen candidate',target=1.30))
    print('Both forecasts frozen',digest(OUT/'lock.json'))


def metrics(y,p,u,g):
    y=np.asarray(y,dtype=int)
    check(len(y)>1 and np.isin(y,[0,1]).all(),'Insufficient verification')
    d=logs(y,p)-logs(y,u)
    lo,hi=uncertainty.ci(d,g)
    return dict(n=len(y),hits=int(y.sum()),expected=p.sum(),gain=np.exp(d.mean()),lo=lo,hi=hi,
                brier=((p-y)**2).mean(),log_loss=-logs(y,p).mean(),
                nats_hit=d[y==1].sum(),nats_quiet=d[y==0].sum(),
                delete_best=np.exp((d.sum()-d.max())/(len(y)-1)),
                low=int((p<.01).sum()),high=int((p>.99).sum()),
                realized_below5=int((np.exp(logs(y,p))<.05).sum()),
                ceiling=np.exp(-logs(y,u).mean()))


def results(tab,panel):
    source='USGS' if panel=='issued' else 'p'
    cases=[('all',np.ones(len(tab),dtype=bool))]
    if panel=='issued':
        cases.extend([('earlier',tab.split=='dev'),('later',tab.split=='test')])
    else:
        cases.extend([('2025',tab.year==2025),('2026',tab.year==2026),('large',tab.mag>=4.95)])
    summary=[]
    for name,mask in cases:
        x=tab[mask]
        g=uncertainty.components(x)
        check(len(set(g))==len(x),'Expected separate weekly targets')
        for key in dict.fromkeys([source]+REFS):
            row=metrics(x.y4.values,x[key].values,x[source].values,g)
            summary.append(dict(panel=panel,subset=name,model=key,reference=source,**row))
    return pd.DataFrame(summary)


def bind_labels(folder):
    v=load('validation.csv')
    rows=[]
    for yr in [2025,2026]:
        x=v[v.year==yr]
        y=outcomes(events('v'+str(yr)[2:],folder),x)
        rows.append(pd.DataFrame(dict(id=x.id,y4=y)))
    labels=pd.concat(rows,ignore_index=True)
    check(labels.id.equals(v.id),'Missing simulation labels')
    save('labels.csv',labels)


def assess(pin,folder=None):
    check(digest(OUT/'lock.json')==pin,'Prediction record has changed')
    verify('lock.json')
    freeze()
    if folder:
        bind_labels(folder)
    a=load('validation.csv')
    tab=a.merge(load('labels.csv'),on='id',validate='one_to_one')
    check(a.id.equals(tab.id),'Missing labels')
    orig=load('issued.csv')
    x=score.read('issues').query('n3>=1').reset_index(drop=True)
    check(x.id.equals(orig.id) and len(x)==47,'Wrong release identities')
    orig['USGS']=score.reference(x)[:,1]
    orig['y4']=score.outcomes(x)[:,1]
    old=pd.read_csv(ROOT/'results/chron/cases.csv',float_precision='round_trip')
    for k in ['id','y4','USGS','t0','t1']:
        np.testing.assert_array_equal(old[k].values,orig[k].values)
    for k,frame in [('validation',tab),('issued',orig)]:
        reference='p' if k=='validation' else 'USGS'
        frame['gain_nats']=logs(frame.y4,frame.candidate)-logs(frame.y4,frame[reference])
        save(k+'_cases.csv',frame)
    summary=pd.concat([results(tab,'validation'),results(orig,'issued')],ignore_index=True)
    save('scores.csv',summary)
    print(summary.loc[(summary.model=='candidate')|(summary.subset=='all'),
                      'panel subset model n hits expected gain lo hi brier nats_hit nats_quiet delete_best low high ceiling'.split()].round(5).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--score')
    parser.add_argument('--test',type=Path)
    args=parser.parse_args()
    if args.score:
        assess(args.score,args.test)
    elif not args.test:
        freeze()
    else:
        parser.error('Supply the prediction digest before scoring')
