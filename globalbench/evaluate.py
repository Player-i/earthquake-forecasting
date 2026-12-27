"""Predict both evaluation panels without verification data. Validate the digest before scoring."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from .catalog import OUT,ROOT,DAY,load,check,save,sha,catalog,future,epoch,verify_separation
from . import physics as ph,features as fe,search as s

def historical(n):
    return pd.read_csv(ROOT/'results/oaf'/(n+'.csv'),float_precision='round_trip')

def mixture(t,y,v,key,recipe):
    p=s.predict(t,y,v)
    w=np.array([recipe[key][k] for k in s.NAMES])
    a=p[s.NAMES].values@w
    idx=[len(v)-1,0,len(v)//2]
    q=s.predict(t,y,v.iloc[idx].reset_index(drop=True))
    np.testing.assert_allclose(p.iloc[idx],q,rtol=0,atol=1e-10)
    check(np.isfinite(a).all() and (a>=0).all() and (a<=1).all(),'Forecast outside unit interval')
    return a,p.adjusted.values

def freeze(folder=None):
    recipe=s.verify_weights()['weights']
    x,z=load('train.csv'),load('test.csv')
    old=historical('issues').query('n3>=1').reset_index(drop=True).merge(historical('base'),on='id',validate='one_to_one')
    check(len(old)==47 and (old.index_time<old.t0).all() and (old.t1-old.t0==7*DAY).all()
          and 'y' not in z and 'y4' not in old and z.year.between(2017,2021).all()
          and z.t1.max()<=epoch(2022) and z.ms_time.min()>=epoch(2017)
          and x.t1.max()+28*DAY<=z.ms_time.min() and z.t1.max()<old.ms_time.min()
          and not set(old.id)&(set(x.id)|set(z.id)),'Reused sequence or timing violation')
    verify_separation(pd.concat([x,z],ignore_index=True))
    if folder: fe.geodata('test',folder)
    tx=fe.build('train')
    tz=fe.build('test')
    anchors={k:ph.apply(k) for k in ph.CUTS}
    test=z[['id','year','ms_time','t0','t1','mag']].copy()
    y=x.y.to_numpy(float)
    for key,k in fe.ARMS.items():
        t=s.train_input(x,tx,key,ph.FINAL)
        v=tz[key].assign(base=anchors[k] if k else tz[key].omori)
        a,b=mixture(t,y,v,key,recipe)
        test[key]=a
        test[key+'_base']=v.base
        test[key+'_adjusted']=b
    v=fe.counts(old)
    a,b=mixture(s.train_input(x,tx,'K',ph.FINAL),y,v.assign(base=v.omori),'K',recipe)
    issued=old[['id','split','t0','t1','mag','age']].assign(K=a,K_base=v.omori,K_adjusted=b,
                ETAS=old.etas4,learned=old.climbed4)
    save('forecasts.csv',test)
    save('issued.csv',issued)
    paths=[OUT/p for p in ['weights.json','test.csv','test_screen.json','test_history.csv','test_plate.csv',
                           'forecasts.csv','issued.csv']]
    save('freeze.json',dict(hashes=s.pins(paths),global_primary='A vs A_base',issued_primary='K vs USGS',loss_target=.01))
    print('Predictions frozen',sha(OUT/'freeze.json'))

def summarise(y,p,q,groups):
    a,b=s.loss(y,p),s.loss(y,q)
    gain=b-a
    _,idx=np.unique(groups,return_inverse=True)
    count=np.bincount(idx)
    sums=np.bincount(idx,weights=gain)
    n=len(count)
    rng=np.random.default_rng(48661)
    samples=rng.integers(n,size=(20000,n))
    lo,hi=np.percentile(sums[samples].sum(axis=1)/count[samples].sum(axis=1),[2.5,97.5])
    g=gain.mean()
    return dict(n=len(y),events=int(y.sum()),expected=float(p.sum()),blocks=n,loss=a.mean(),ref_loss=b.mean(),
                factor=b.mean()/a.mean(),loss_reduction=1-a.mean()/b.mean(),gain_nats=g,lo_nats=lo,hi_nats=hi,
                brier=np.mean((p-y)**2),worst=a.max(),under5=int((a>-np.log(.05)).sum()),
                nats_event=gain[y==1].sum(),nats_quiet=gain[y==0].sum(),
                drop_best=(gain.sum()-gain.max())/(len(y)-1),goal_met=bool(a.mean()<=b.mean()*.01))

def score_global(z):
    rows=[]
    for subset,mask in [('all',np.ones(len(z),bool)),('M4.95+',z.mag>=4.95)]+[(str(y),z.year==y) for y in range(2017,2022)]:
        d=z[mask]
        blocks=pd.to_datetime(d.ms_time,unit='ms').dt.to_period('Q')
        def compare(model,ref):
            return dict(panel='global',subset=subset,model=model,ref=ref,
                        **summarise(d.y.values,d[model].values,d[ref].values,blocks))
        for k in fe.ARMS:
            base=k+'_base'
            adj=k+'_adjusted'
            rows.extend([compare(k,base),compare(adj,base),compare(k,adj)])
            if k!='A':
                rows.append(compare(k,'A'))
        rows.extend([compare('B_base','A_base'),compare('C_base','A_base'),compare('C','B'),
                     compare('F','C'),compare('K','A_base')])
    return rows

def score_issued(a):
    rows=[]
    for subset,d in [('all',a),('earlier',a[a.split=='dev']),('later',a[a.split=='test']),('48h',a[a.age==2.])]:
        for name,ref in [('K','USGS'),('ETAS','USGS'),('learned','USGS'),('K_base','USGS'),
                         ('K_adjusted','USGS'),('K','ETAS'),('K','K_base')]:
            rows.append(dict(panel='issued',subset=subset,model=name,ref=ref,
                  **summarise(d.y.values,d[name].values,d[ref].values,d.id.values)))
    return rows

def score(pin,folder=None):
    check(pin==sha(OUT/'freeze.json'),'Prediction digest mismatch')
    s.verify('freeze.json'); s.verify_weights()
    z=load('forecasts.csv')
    if folder:
        raw,_=catalog(folder,True,small=False)
        _,y=future(raw,load('test.csv'))
        save('labels.csv',pd.DataFrame(dict(id=z.id,y=y)))
    labels=load('labels.csv')
    check(z.id.equals(labels.id) and labels.y.isin([0,1]).all(),'Missing outcomes')
    z['y']=labels.y
    a=load('issued.csv')
    old=a.merge(historical('controls')[['id','p4']],on='id',validate='one_to_one').merge(
        historical('labels')[['id','y4']],on='id',validate='one_to_one').rename(columns={'p4':'USGS','y4':'y'})
    check(a.id.equals(old.id) and old.y.isin([0,1]).all(),'Incomplete issued data')
    prev=pd.read_csv(ROOT/'results/chron/cases.csv',float_precision='round_trip')
    for k in ['id','t0','t1','USGS','y4']:
        np.testing.assert_array_equal(prev[k],old['y' if k=='y4' else k])
    save('issued_cases.csv',old)
    scores=pd.DataFrame(score_global(z)+score_issued(old))
    save('scores.csv',scores)
    print(scores.loc[(scores.subset=='all')&((scores.model.str.len()==1)|scores.ref.eq('USGS')),
          'panel model ref n events expected loss ref_loss factor loss_reduction lo_nats hi_nats under5'.split()].round(6).to_string(index=False))
    print('Goals met across all rows:',scores.goal_met.sum())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path)
    p.add_argument('--score')
    args=p.parse_args()
    if args.score: score(args.score,args.folder)
    else: freeze(args.folder)
