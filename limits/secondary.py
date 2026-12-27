"""Changes in forecast loss when adding the new features to ETAS. No model fitting."""
import numpy as np
import pandas as pd
from .data import EV,load,loss,save
from .score import intervals

def summarize(q,subset,k):
    y=q['y'+k].values
    if not len(y):return []
    p=q[[n+k for n in ['matched','history','model','prior','trigger']]].values
    blocks=pd.factorize(q.region+q.quarter)[0]
    out=[]
    for new,ref,a,b in [('matched','history',0,1),('model','prior',2,3),('model','matched',2,0),('trigger','matched',4,0)]:
        L=loss(y[:,None],p[:,[a,b]])
        score=L.mean(0)
        lo,hi,drop,count=intervals(L,blocks)
        out.append(dict(subset=subset,k=k,method=new,reference=ref,n=len(y),hits=y.sum(),
            loss=score[0],ref_loss=score[1],reduction_pct=100*(1-score[0]/score[1]),
            low=lo[1],high=hi[1],without_best=drop[1],blocks=count))
    return out

def run():
    rows=[]
    data=load(EV/'anonymous.csv')
    for k in '456':
        q=data[data['below'+k]]
        rows+=summarize(q,'pooled',k)
        rows+=summarize(q[q.disjoint],'disjoint',k)
        for name,b in q.groupby('region'):
            rows+=summarize(b,name,k)
            for year,frame in b.groupby(b.quarter.str[:4]):
                rows+=summarize(frame,name+'_'+year,k)
    save(EV/'time_and_features.csv',pd.DataFrame(rows))
if __name__=='__main__':run()
