"""Jointly prespecified log loss and regional ranking contrasts against upgraded ETAS."""
import numpy as np
import pandas as pd
from .score import DRAWS
from .rank import pair_matrix,quadratic
from .data import EV,save,load,loss,check
from .evaluate import verify_model,verify,FREEZE,VERIFY
ORDER=['matched','model','lead','joint','temporal']

def estimate(d,k):
    rows=[];stat=[]
    y=d['y'+k].values.astype(bool)
    b=d[[m+k for m in ORDER]].values
    l=loss(y[:,None],b)
    reg=d.region.values
    block,index=np.unique((d.region+d.quarter).values,return_inverse=True)
    N=len(block)
    totals=np.stack([np.bincount(index,weights=vec) for vec in l.T],axis=1)
    draws=np.random.default_rng(2493).multinomial(N,np.ones(N)/N,size=DRAWS)@totals
    reduc=100*(1-draws/draws[:,[0]])
    total,num=pair_matrix(y,reg,index,b)
    rng=np.random.default_rng(41237)
    W=np.zeros((DRAWS,N))
    for site in sorted(set(reg)):
        ids=np.unique(index[reg==site])
        W[:,ids]=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=DRAWS)
    denom=quadratic(W,total)
    good=denom>0
    for j,m in enumerate(ORDER):
        for label,use in [('all',np.ones(len(y),bool)),('single',d.single.values),('multiple',~d.single.values),
                         ('disjoint',d.disjoint.values)]:
            if not use.any(): continue
            stat.append(dict(k=k,model=m,subset=label,n=use.sum(),hits=y[use].sum(),expected=b[use,j].sum(),
                loss=l[use,j].mean(),reduction_pct=100*(1-l[use,j].mean()/l[use,0].mean()),
                hit_loss=l[use&y,j].sum(),nonhit_loss=l[use&~y,j].sum()))
        if not j:continue
        for metric in ('loss_reduction_pct','within_auc_change'):
            if metric=='loss_reduction_pct':
                vals=reduc[:,j]
                effect=100*(1-l[:,j].mean()/l[:,0].mean())
            else:
                if not good.any():continue
                mat=num[j]-num[0]
                vals=quadratic(W,mat)[good]/denom[good]
                effect=mat.sum()/total.sum()
            a,b1,c,e=np.percentile(vals,[.3125,2.5,97.5,99.6875])
            rows.append(dict(k=k,model=m,metric=metric,estimate=effect,low95=b1,high95=c,
                         adjusted_low=a,adjusted_high=e,draws=len(vals),hits=y.sum(),n=len(y),
                         planned=m in ['model','lead']))
    return rows,stat
def run():
    verify_model();verify(FREEZE);verify(VERIFY)
    data=load(EV/'anonymous.csv')
    both=[];groups=[]
    for k in '45':
        d=data[data['below'+k]]
        check(len(d)>0,'No opportunities')
        a,b=estimate(d,k)
        both+=a;groups+=b
    save(EV/'signals.csv',pd.DataFrame(both))
    save(EV/'calibration.csv',pd.DataFrame(groups))
if __name__=='__main__':run()
