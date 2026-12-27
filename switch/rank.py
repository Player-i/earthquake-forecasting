"""Paired within-network concordance and quarter-block uncertainty for first crossings."""
import numpy as np
import pandas as pd
from .data import EV,check,load,save,LEVELS
from .score import MODELS,DRAWS
def pair_matrix(pos,region,blocks,p):
    size=blocks.max()+1
    total=np.zeros((size,size))
    num=np.zeros((p.shape[1],size,size))
    for r in np.unique(region):
        hit=np.flatnonzero((region==r)&pos)
        miss=np.flatnonzero((region==r)&~pos)
        if not len(hit) or not len(miss): continue
        total+=np.outer(np.bincount(blocks[hit],minlength=size),np.bincount(blocks[miss],minlength=size))
        for u in hit:
            ties=p[miss]==p[u]
            greater=p[miss]<p[u]
            for j in range(p.shape[1]):
                num[j,blocks[u]]+=np.bincount(blocks[miss],weights=greater[:,j]+.5*ties[:,j],minlength=size)
    return total,num
def quadratic(w,mat):
    return ((w@mat)*w).sum(axis=1)
def compare(f,k):
    active=f[f['below'+str(k)]].copy()
    pos=active['y'+str(k)].values.astype(bool)
    region=active.region.values
    block,index=np.unique((active.region+active.quarter).values,return_inverse=True)
    p=active[[m+str(k) for m in MODELS]].values
    total,num=pair_matrix(pos,region,index,p)
    if total.sum()==0:
        return [dict(k=k,model=m,within_auc=np.nan,difference=np.nan,low=np.nan,high=np.nan,
                     pairs=0,resamples=0,empty_draws=DRAWS) for m in MODELS]
    auc=num.sum(axis=(1,2))/total.sum()
    rng=np.random.default_rng(41237)
    weights=np.zeros((DRAWS,len(block)))
    for net in np.unique(region):
        take=np.unique(index[region==net])
        weights[:,take]=rng.multinomial(len(take),np.full(len(take),1/len(take)),size=DRAWS)
    denom=quadratic(weights,total)
    good=denom>0
    out=[]
    for j,model in enumerate(MODELS):
        delta=quadratic(weights,num[0]-num[j])[good]/denom[good]
        lo,hi=np.percentile(delta,[2.5,97.5])
        out.append(dict(k=k,model=model,within_auc=auc[j],difference=auc[0]-auc[j],
                        low=lo,high=hi,pairs=int(total.sum()),resamples=int(good.sum()),empty_draws=int((~good).sum())))
    return out
def run():
    f=load(EV/'anonymous.csv')
    out=pd.DataFrame([r for k in LEVELS for r in compare(f,k)])
    check((out.within_auc.dropna()>=0).all() and (out.within_auc.dropna()<=1).all(),'Concordance range')
    save(EV/'within_network.csv',out)
if __name__=='__main__': run()
