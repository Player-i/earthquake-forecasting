"""Replay an assessment period with strictly prior histories and immutable estimators."""
import pickle,sys,time,os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from stockman import model
from .design import history,design,matrix,seed
from .io import *
from .fit import UNIQUE
from .statistics import summarize

def load_models(task,par):
    trees={}
    for k in [3,4]:
        p=BASE/'models'/(key(*task)+'_'+str(k)+'.pkl')
        need(sha(p)==par[str(k)]['model_sha256'],'Wrong local fitted model')
        # Load only our locally trained and verified trees.
        trees[k]=pickle.loads(p.read_bytes())
    return trees

def record(root,task,kind): return root/'ledgers'/(key(*task)+'_'+kind+'.csv')

def job(task):
    start=time.monotonic()
    n,c,period=task
    root=DEV if period=='val' else EVAL
    par=meta(DEV/'corrections'/(key(*task)+'.json'))
    b,p,l,r,aux,f=history(*task,evaluate=True)
    trees=load_models(task,par)
    edges=np.r_[np.arange(l,r,30.),r]
    ids,q,base,mass,mat=design(b,edges,aux)
    nb=len(mass)
    X=matrix(b,q) if len(q) else None
    # Draw points from the source mixture for each time block. The fitted
    # function at each point only has access to history strictly before it.
    charges={3:[],4:[]}
    stream_counts=[]
    for rep in [0,1]:
        rng=np.random.default_rng(seed(c,period,False)+rep)
        controls=[b.sample(a,z,16*p[3],rng,12) for a,z in zip(edges,edges[1:])]
        sizes=np.array([len(i) for i in controls])
        off=np.r_[0,sizes.cumsum()[:-1]]
        stream_counts.append(sizes)
        draws=np.vstack(controls)
        corr={k:[] for k in trees}
        for a in range(0,len(draws),20000):
            Z=matrix(b,draws[a:a+20000])
            for k,tree in trees.items(): corr[k].append(model.start(tree,Z))
        for k in trees:
            weighted=mass*p[k]*np.add.reduceat(np.concatenate(corr[k]),off)/sizes
            charges[k].append(weighted)
    event_rows=[];blocks=[]
    for k,tree in trees.items():
        ok=b.m[ids]>=k
        rate,hazard=mat[k]
        coeff=np.array(par[str(k)]['coef'])
        need(p[k]==par[str(k)]['q'] and len(coeff)==rate.shape[1],'Changed model')
        v=model.start(tree,X.loc[ok]) if ok.any() else np.empty(0)
        events=f.iloc[ids[ok]][['eid','t','la','lo','m']].reset_index(drop=True)
        group=np.searchsorted(edges,events.t,'right')-1
        events=events.assign(catalog=n,period=period,cut=c/10,target=k,block=group,
               etas=p[k]*base[ok],calibrated=rate@coeff,v3=p[k]*base[ok]*v)
        event_rows.append(events['catalog period cut target eid t la lo m block etas calibrated v3'.split()])
        for name,first,second in [('etas',mass*p[k],mass*p[k]),('calibrated',hazard@coeff,hazard@coeff),
                                   ('v3',*charges[k])]:
            values=events[name].to_numpy()
            need(np.isfinite(values).all() and (values>0).all() and (first>=0).all() and
                    (second>=0).all(),'Nonpositive intensity '+str((task,k,name)))
            reward=np.bincount(group,np.log(values),minlength=nb).astype(float)
            blocks.append(pd.DataFrame(dict(catalog=n,period=period,cut=c/10,target=k,model=name,
                block=np.arange(nb),start=edges[:-1],end=edges[1:],n=np.bincount(group,minlength=nb),
                reward=reward,expected=(first+second)/2,expected_1=first,expected_2=second,
                draws_1=stream_counts[0],draws_2=stream_counts[1])))
    write(record(root,task,'targets'),pd.concat(event_rows,ignore_index=True))
    write(record(root,task,'blocks'),pd.concat(blocks,ignore_index=True))
    print('Scored',key(*task),round(time.monotonic()-start,2),'seconds',flush=True)

def combine(period):
    root=DEV if period=='val' else EVAL
    result={}
    for kind in ['blocks','targets']:
        rows=[]
        for n,c in TASKS:
            source='SCEDC_30' if n.startswith('SCEDC') and c==30 else n
            p=record(root,(source,c,period),kind)
            d=pd.read_csv(p,float_precision='round_trip',dtype={'eid':str})
            need(d.catalog.eq(source).all() and d.cut.eq(c/10).all() and d.period.eq(period).all(),'Arm match')
            rows.append(d.assign(catalog=n))
        result[kind]=pd.concat(rows,ignore_index=True)
        write(root/(kind+'.csv'),result[kind])
    for n in NAMES:
        ref=None
        for j,c in TASKS:
            if n!=j:continue
            raw=table(n,c,'held' if period=='test' else 'development')
            l=day(n,calendar(n)[3 if period=='test' else 2])
            observed=[]
            for k in [3,4]:
                f=result['targets']
                cols=['eid','t','la','lo','m']
                a=f.loc[(f.catalog==n)&(f.cut==c/10)&(f.target==k),cols].reset_index(drop=True)
                b=raw.loc[(raw.t>=l)&(raw.m>=k),cols].reset_index(drop=True)
                pd.testing.assert_frame_equal(a,b,check_exact=True)
                observed.append(a)
            if ref is not None:
                for a,b in zip(observed,ref):pd.testing.assert_frame_equal(a,b,check_exact=True)
            ref=observed
    scores,comparisons=summarize(result['blocks'])
    write(root/'scores.csv',scores)
    write(root/'comparisons.csv',comparisons)

def run(period):
    need(period in ['val','test'],'Unknown phase')
    if period=='test':
        from .seal import verify
        verify()
    tasks=[(n,c,period) for n,c in UNIQUE]
    if len(sys.argv)>2:
        tasks=[t for t in tasks if key(*t) in sys.argv[2:]]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('WORKERS',3))) as pool:
        list(pool.map(job,tasks))
    if len(sys.argv)==2:combine(period)

if __name__=='__main__': run(sys.argv[1])
