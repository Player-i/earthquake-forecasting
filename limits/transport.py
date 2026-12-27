"""Transport the unchanged ten-source models to a catalog with no prior network indicator."""
import numpy as np
import pandas as pd
import json
from frontier import controls as oldctrl, search as original
from frontier.forward import baseline,Q,T
from .data import (verify_prior,NETS,DEV,prev,RS,raw,temporal,check,valid,binary,old,DAY,
                   NEW,context,extras,dynamic,cases)
from . import search,controls
from switch.features import attach as earlier_features
from .features import attach, EXTRAS
from switch import controls as previous, s02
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
    search.verify_model()
    tr,obs,after,x,y=prev.get()
    check(not f.id.isin(tr.id).any() and f.ms_time.min()>=tr.t1.max()+28*DAY,'Contamination')
    z,d=materialize(f,h,catalog)
    check(list(z)==list(x),'Column order')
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
    src[Q]=baseline(x,y,src,src[T].values)
    def mix(v):
        return valid(np.einsum('ijk,ji->jk',v.reshape(3,len(z),3),weights),len(f),interior=False)
    z[Q]=mix(src[Q].values)
    incumbent=mix(original.predict(src))
    oldx=oldctrl.predict(src)
    full=mix(oldx['full_etas'])
    simple=mix(oldx['calibrated'])
    z=z.join(d)
    z[RS]=incumbent
    _,v,m=cases()
    check(set(v.columns)==set(z.columns),'Candidate input schema')
    z=z.loc[:,v.columns]
    p=search.predict(z)
    panel=src.join(pd.concat([d]*3,ignore_index=True))
    reduced=v.drop(columns=EXTRAS)
    trigger=.5*(incumbent+s02.predict(reduced,m,z.drop(columns=EXTRAS)))
    prior_match=mix(previous.fit(reduced,binary(m),panel.drop(columns=EXTRAS),T,'full'))
    # Confirm feature ordering agrees across training and forecast contexts.
    names=lambda frame:[k for k in frame if k.startswith(('core','near','af'))]
    check(names(v)==names(panel),'Control feature order')
    new=mix(controls.fit(v,binary(m),panel,T,'full'))
    return dict(model=p,prior=incumbent,trigger=trigger,regional=z[Q].values,temporal=tp,
                calibrated=simple,context=full,history=prior_match,matched=new)
