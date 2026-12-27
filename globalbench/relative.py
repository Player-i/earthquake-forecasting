"""Translate paired score differences to relative loss reductions using the same block draws."""
import numpy as np
import pandas as pd
from .catalog import save,load,check
from .search import loss

def ratio(y,a,b,blocks):
    _,idx=np.unique(blocks,return_inverse=True)
    n=len(np.unique(idx))
    x=np.bincount(idx,weights=loss(y,a)); z=np.bincount(idx,weights=loss(y,b))
    sample=np.random.default_rng(48661).integers(n,size=(20_000,n))
    per=1-x[sample].sum(axis=1)/z[sample].sum(axis=1)
    lo,hi=np.percentile(per,[2.5,97.5])
    return (1-x.sum()/z.sum(),lo,hi)

def run():
    f=load('forecasts.csv')
    y=load('labels.csv')
    sp=load('spatial.csv')
    check(f.id.equals(y.id) and sp.id.equals(f.id),'Misaligned cases')
    f=f.assign(y=y.y,spatial=sp.spatial,omori=f.K_base)
    a=load('issued_cases.csv')
    rows=[]
    for name,d,pairs in [('global',f,[(k,k+'_base') for k in 'ABCDEFK']+
        [(k,'A') for k in 'BCDEFK']+[('A','spatial'),('A','omori'),('F','C')]),
        ('issued',a,[('K','USGS'),('K','ETAS'),('learned','USGS'),('ETAS','USGS')]),
        ('later',a[a.split=='test'],[('K','USGS')])]:
        groups=pd.to_datetime(d.ms_time,unit='ms').dt.to_period('Q') if name=='global' else d.id.values
        for model,ref in pairs:
            g,l,h=ratio(d.y,d[model],d[ref],groups)
            rows.append(dict(panel=name,model=model,ref=ref,reduction=g,lo=l,hi=h))
    out=pd.DataFrame(rows)
    save('relative.csv',out)
    print(out.round(5).to_string(index=False))

if __name__=='__main__': run()
