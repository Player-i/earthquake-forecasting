"""Read-only model interpretation on the development cohort, after selection."""
from unittest.mock import patch
import numpy as np
import pandas as pd
from pulse import model,forward,search
from pulse.data import DEV,save,check,load
def examine():
    item=search.verify_model()
    family=item['lead']
    f,x,y=forward.samples()
    rows=[]
    original=model.minimize
    keys=model.columns(family)
    for label,take,here in [('full',np.ones(len(f),bool),np.arange(len(f))<2)]+[
            (str(f.year[test].min()),train,test) for mode,train,test in forward.folds(f,x) if mode=='time']:
        params=[]
        def collect(*args,**kwargs):
            res=original(*args,**kwargs)
            params.append(res.x[-len(keys):].copy())
            return res
        with patch.object(model,'minimize',collect):
            preds=model.predict(x[take],y[take],x[here],family)
        if label!='full':
            ref=load(DEV/'streams'/(family+'.csv')).set_index('id')
            check(np.allclose(preds,ref.loc[f.id[here],['time4','time5','time6']].values,atol=1e-10,rtol=1e-8),'Replay')
        for k,v in zip([4,5],params):
            for key,b in zip(keys,v):
                rows.append(dict(fit_before=label,feature=key,target=k,coef=b,odds_multiplier=np.exp(b)))
    save(DEV/'coefficients.csv',pd.DataFrame(rows))
if __name__=='__main__':examine()
