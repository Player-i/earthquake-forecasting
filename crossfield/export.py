"""Export the frozen calibration parameters in raw feature units, without fitting on evaluation data."""
from unittest.mock import patch
import numpy as np
from . import r01,r03,search as s
from .cohort import check,load,save,digest,OUT


def extract(module, x, y):
    answers={}
    def record(f,name):
        def call(*a,**kw):
            result=f(*a,**kw)
            answers[name]=result
            return result
        return patch.object(module,name,call)
    with record(module.minimize,'minimize'):
        if module is r03:
            with record(module.brentq,'brentq'):
                module.predict(x,y,x)
        else:
            module.predict(x,y,x)
    check(answers['minimize'].success,'Optimizer did not converge')
    return answers['minimize'].x,answers.get('brentq')


def export():
    plan=s.verify('weights.json')
    s.verify('plan.json')
    w=plan['weights']
    check({k:v for k,v in w.items() if v}==dict(p=.25,r01=.25,r03=.5),'Different model')
    train=load('train.csv')
    x,y=train[s.FIELDS],train.y.to_numpy(float)
    met,_=extract(r01,x,y)
    _,a=r01._inputs(x)
    met[0]-=a[:,1:].mean(0)@met[1:]
    firth,shift=extract(r03,x,y)
    _,raw=r03._features(x)
    center=raw.mean(0)
    centered=raw-center
    sd=centered.std(0)
    _,sv,vt=np.linalg.svd(centered/sd,full_matrices=False)
    check(sv[-1]>1e-8*sv[0],'Rank deficient')
    beta=(vt.T@firth[1:])/sd
    med=np.r_[shift-center@beta,beta]
    save('coefficients.json',dict(selection=digest(OUT/'weights.json'),rows=len(x),
         meteo=dict(zip(['constant','no_M4','cbrt_n3','cbrt_n4'],met.tolist())),
         rare=dict(zip(['constant','log_odds','log1p_n4','magnitude'],med.tolist()))))


if __name__=='__main__':
    export()
    print(digest(OUT/'coefficients.json'))
