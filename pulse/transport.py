"""Transport the unchanged ten-source models to a catalog with no prior network indicator."""
import numpy as np
import pandas as pd
import json
from .forward import samples
from .features import extract,FAMILIES
from .model import predict
from frontier.forward import T
from .data import (verify_prior,NETS,DEV,prev,RS,raw,temporal,check,valid,binary,old,DAY,
                   NEW,context,extras,dynamic,cases)
from . import search
from switch.features import attach as earlier_features
from limits.features import attach

def materialize(f,h,catalog):
    z=old.inputs(f.assign(region='Japan'),h)
    z['net']=f.region.map({n:i+len(NETS) for i,n in enumerate(NEW)}).values
    local=[]; new=[]
    for net,g in f.groupby('region',sort=False):
        c=catalog[net]
        v=context(c,g); v.index=g.index
        local.append(v.join(extras(c,g)))
        new.append(dynamic(c,g))
    extended=z.join(pd.concat(local).loc[f.index])
    d=pd.concat(new).loc[f.index]
    check(np.isfinite(extended.values).all() and np.isfinite(d.values).all(),'Missing design')
    return extended,d.join(earlier_features(catalog,f)).join(attach(catalog,f))
def estimate(f,h,catalog):
    rule=search.verify_model()
    tr,training,y=samples()
    check(not f.id.isin(tr.id).any() and f.ms_time.min()>=tr.t1.max()+28*DAY,'Contamination')
    z,d=materialize(f,h,catalog)

    tp=np.zeros((len(f),3))
    proxies=np.zeros((len(f),3),int)
    weights=np.zeros((len(f),3))
    for net,ii in f.groupby('region').indices.items():
        study=json.loads((DEV/(net+'.json')).read_text())
        tp[ii]=temporal.predict(f.iloc[ii],h,study['params'])
        proxies[ii]=[NETS.index(n) for n in study['proxies']]
        weights[ii]=[1.,0.,0.] if len(study['proxies'])==1 else list(study['proxies'].values())
    check(np.allclose(weights.sum(1),1.),'Weights')
    z[T]=valid(tp,len(z),interior=False)
    src=pd.concat([z.assign(net=proxies[:,k]) for k in range(3)],ignore_index=True)
    add=d.join(extract(f,catalog,FAMILIES))
    panel=src.join(pd.concat([add]*3,ignore_index=True))
    check(all(k in training for k in panel.columns),'Column names')
    # Apply the identical feature order used for calibration.
    panel=panel[[k for k in training if k in panel.columns]]
    names=lambda frame:[k for k in frame if k.startswith(('core','near','af'))]
    check(names(panel)==names(training),'Design mismatch')
    p=np.zeros_like(tp)
    out={'temporal':tp}
    for name,w in rule['weights'].items():
        if w==0 and name not in ('matched','joint',rule['lead']): continue
        a=predict(training,y,panel,name).reshape(3,len(f),3)
        q=np.clip(np.einsum('ijk,ji->jk',a,weights),1e-6,1-1e-6)
        if name in ('matched','joint'):out[name]=q
        if name==rule['lead']:out['lead']=q
        p+=w*q
    out['model']=valid(p,len(f))
    return out
