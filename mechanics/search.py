"""Blind proposal selection. Only forward development data are loaded."""
import numpy as np
import pandas as pd
from globalbench.search import verify_weights
from .common import HERE,ROOT,OUT,OLD,save,verify,read,check,epoch,DAY,pins,loss
from .model import MODELS,development,matrix,proposals

def forward(arm):
    z=development(arm)
    rows=[]
    for year in range(2013,2017):
        a=z[z.t1+28*DAY<=epoch(year)]
        b=z[z.year==year]
        check(a.t1.max()+28*DAY<=b.ms_time.min() and not set(a.id)&set(b.id),'Overlap')
        t,v=matrix(a),matrix(b)
        y=a.y.values.astype(float)
        q=proposals(t,y,v,MODELS)
        # Proposals cannot depend on evaluation cohort composition.
        idx=[len(v)-1,0,len(v)//2]
        sample=proposals(t,y,v.iloc[idx].reset_index(drop=True),MODELS)
        check(np.allclose(sample,q.iloc[idx],atol=1e-10,rtol=0),'Batch dependence')
        rows.append(q.assign(id=b.id.values,year=year,nfit=len(a),arm=arm))
    return pd.concat(rows,ignore_index=True)

def plan():
    verify_weights()
    files=[HERE/p for p in ['__init__.py','AGENT.md','PROTOCOL.md','common.py','ingest.py','fields.py',
         'model.py','search.py','sources.sha256','cohort.py','evaluate.py']+[n+'.py' for n in MODELS]]
    files+=[OLD/n for n in ['train.csv','forward.csv','plan.json','weights.json']]
    files+=[OUT/n for n in ['development_fields.csv','development_availability.csv','forward.csv']]
    files+=[ROOT/'globalbench'/p for p in ['predict.py','spatial.py','catalog.py','sources.sha256']]
    files+=[ROOT/'oaf/transfer.py',ROOT/'stockman/panel.py',ROOT/'results/stockman/fits/30_2014.json']
    save('plan.json',dict(hashes=pins(files)))

def select(arm):
    f=read('forward.csv')
    f=f[f.arm==arm]
    z=development(arm)
    check(f.id.tolist()==z[z.year>=2013].id.tolist(),'Calendar mismatch')
    y=z[z.year>=2013].y.to_numpy(float)
    p=f.parent.to_numpy()
    w={'parent':1.}
    ledger=[]
    for name in MODELS:
        base=loss(y,p)
        best=0
        chosen=None
        for step in [.125,.25,.5]:
            q=(1-step)*p+step*f[name].values
            gain=base-loss(y,q)
            folds=[float(gain[f.year==year].mean()) for year in range(2013,2017)]
            brier=np.mean((p-y)**2-(q-y)**2)
            robust=(gain.sum()-gain.max())/(len(gain)-1)
            ok=(1-step)*w['parent']>=.25 and gain.mean()>.0001 and sum(g>0 for g in folds)>=3 and robust>0 and brier>=0
            ledger.append(dict(arm=arm,proposal=name,step=step,parent_weight=(1-step)*w['parent'],
                incumbent=base.mean(),loss=loss(y,q).mean(),gain=gain.mean(),drop_best=robust,brier_gain=brier,
                **{str(2013+j):g for j,g in enumerate(folds)},eligible=ok,selected=False))
            if ok and gain.mean()>best:
                best=gain.mean()
                chosen=(len(ledger)-1,step,q)
        if chosen:
            k,step,p=chosen
            ledger[k]['selected']=True
            w={n:a*(1-step) for n,a in w.items()}
            w[name]=step
    check(np.isclose(sum(w.values()),1) and w['parent']>=.25,'Weight guard')
    print(arm,len(y),w,loss(y,f.parent).mean(),loss(y,p).mean())
    return w,ledger

if __name__=='__main__':
    save('forward.csv',pd.concat([forward(a) for a in ['A','K']],ignore_index=True))
    plan()
    verify('plan.json')
    w={}; rows=[]
    for a in ['A','K']:
        w[a],ledger=select(a)
        rows.extend(ledger)
    save('rounds.csv',pd.DataFrame(rows))
    save('weights.json',dict(weights=w,hashes=pins([OUT/'plan.json',OUT/'rounds.csv'])))
