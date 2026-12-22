"""No test data in this module. All corrections use the original fixed V3 recipe."""
import time,sys,pickle
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
from stockman import calibrate,model
from .design import history,design,matrix,seed
from .io import *
from .fit import UNIQUE
import numpy as np
import pandas as pd

def train(task):
    name,cut,period=task
    stamp=key(*task)
    tick=time.monotonic()
    b,p,l,r,aux,f=history(*task)
    need(b.t.max()<r and aux==l,'Post-cutoff event')
    ids,q,cell,mass,mat=design(b,np.array([l,r]),aux)
    controls=b.sample(l,r,4*p[3],np.random.default_rng(seed(cut,period,True)),1)
    X=matrix(b,np.vstack([q,controls]))
    config={}
    for k in (3,4):
        rates,charge=mat[k]
        coef=calibrate.fit(rates,charge.sum(0))
        ok=b.m[ids]>=k
        frame=X.loc[np.r_[ok,np.ones(len(controls),dtype=bool)]].reset_index(drop=True)
        frame['is_target']=np.arange(len(frame))<ok.sum()
        frame['L']=mass.sum()*p[k]/len(controls)
        tree=model.Tree().fit(SimpleNamespace(x=frame,period='train' if period=='val' else 'refit'))
        dest=BASE/'models'/(stamp+'_'+str(k)+'.pkl')
        write(dest,pickle.dumps(tree,protocol=5))
        config[str(k)]=dict(n=int(ok.sum()),q=p[k],n_controls=len(controls),
            coef=coef.tolist(),alpha=tree.alpha_,trees=tree.n_iter_,
            model_sha256=sha(dest),columns=tree.cols_)
    write(DEV/'corrections'/(stamp+'.json'),config)
    print('Fit',stamp,len(q),len(controls),round(time.monotonic()-tick,2),flush=True)

if __name__=='__main__':
    jobs=[(n,c,t) for t in ['test','val'] for n,c in UNIQUE]
    if len(sys.argv)>1: jobs=[j for j in jobs if key(*j) in sys.argv[1:]]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('WORKERS',3))) as pool:
        list(pool.map(train,jobs))
