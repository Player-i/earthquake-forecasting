"""Extract the two locked Pulse fits from pre-2017 data and replay their exact transforms."""
import json
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy.special import expit
from limits import controls
from frontier.forward import T
from pulse import search,model,transport
from pulse.features import FAMILIES,extract
from pulse.forward import samples
from .data import (HERE,DEV,ROOT,pulse,NETS,EMSC,DAY,temporal,save,check,hashes,verify)
NAMES=('matched','f07')
FIX=DEV/'frozen.json'

def design(x,k,name):
    m=controls.design(x,T,k,'full')
    if name!='matched':m=np.column_stack([m,model.matrix(x,name)])
    return m

def build():
    original=search.verify_model()
    check(original['lead']=='f07','Different original family')
    f,x,y=samples()
    output={}
    for name in NAMES:
        mod=controls if name=='matched' else model
        original_fit=mod.minimize
        bets=[]
        def capture(*args,**kwargs):
            res=original_fit(*args,**kwargs)
            bets.append(res.x.tolist())
            return res
        demo=x.iloc[::97]
        with patch.object(mod,'minimize',capture):
            original_pred=model.predict(x,y,demo,name)
        params=[]
        for j in range(3):
            raw=design(x,j,name)
            params.append(dict(beta=bets[j],mu=raw[:,12:].mean(0).tolist(),
                     scale=np.maximum(.15,raw[:,12:].std(0)).tolist()))
        output[name]=params
        check(np.allclose(classify(demo,name,output),original_pred,atol=2e-14,rtol=0),'Coefficient parity')
    files=[search.PLAN,search.LOCK,DEV/'Peru.json',ROOT/'results/regional/dev/Mexico.json',
           ROOT/'results/adaptive/dev/Chile.json']
    save(FIX,dict(hashes=hashes(files),models=output,columns=list(x),training=len(f),end=int(f.t1.max())))
    print('Extracted unchanged Pulse calibrations',len(f))
def classify(x,name,models):
    ps=[]
    for j,pars in enumerate(models[name]):
        m=design(x,j,name)
        m[:,12:]=np.clip((m[:,12:]-pars['mu'])/pars['scale'],-5.,5.)
        ps.append(expit(m@pars['beta']))
    return np.minimum.accumulate(np.column_stack(ps),axis=1)
def rule():
    check(search.verify_model()['lead']=='f07','Frozen method changed')
    return verify(FIX)
def location(site):
    if site in EMSC:return json.loads((pulse.DEV/(site+'.json')).read_text())
    if site=='Peru':return json.loads((DEV/'Peru.json').read_text())
    group={'Chile':'adaptive','Mexico':'regional'}[site]
    meta=json.loads((ROOT/'results'/group/'dev'/(site+'.json')).read_text())
    return dict(params=meta['2017'],proxies={site:1.})

def forecast(f,h,catalog):
    locked=rule()
    check(f.ms_time.min()>=locked['end']+28*DAY,'Temporal contamination')
    # The temporary network index in materialize is replaced with pre-2017 analogs below.
    z,d=transport.materialize(f,h,catalog)
    z['net']=f.region.map({k:10+j for j,k in enumerate(catalog)}).values
    check(z.net.notna().all(),'Network code')
    d=d.join(extract(f,catalog,FAMILIES))
    tp=np.zeros((len(f),3))
    proxies=np.zeros((len(f),3),int)
    weights=np.zeros((len(f),3))
    for net,ii in f.groupby('region').indices.items():
        study=location(net)
        tp[ii]=temporal.predict(f.iloc[ii],h,study['params'])
        for k,(other,w) in enumerate(study['proxies'].items()):
            proxies[ii,k]=NETS.index(other)
            weights[ii,k]=w
    check(np.allclose(weights.sum(1),1.),'Analog weights')
    z[T]=tp
    base=z.join(d)
    base=base[[k for k in locked['columns'] if k in base]]
    panel=pd.concat([base.assign(net=proxies[:,k]) for k in range(3)],ignore_index=True)
    names=lambda fields:[k for k in fields if k.startswith(('core','near','af'))]
    check(names(panel)==names(locked['columns']),'Controls')
    for name,prefix in [('matched','base'),('f07','chain')]:
        a=classify(panel,name,locked['models']).reshape(3,len(f),3)
        q=np.clip(np.einsum('ijk,ji->jk',a,weights),1e-6,1-1e-6)
        base[[prefix+str(k) for k in (4,5,6)]]=q
    return base
if __name__=='__main__':build()
