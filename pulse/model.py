"""First-48-hour additions to the upgraded ETAS control. Keep its full fit unchanged."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from limits import controls
from frontier.forward import T
from .features import FAMILIES,columns
from .data import valid,check,binary

NAMES=('matched',)+FAMILIES+('joint',)

def matrix(frame,group):
    names=FAMILIES if group=='joint' else [group]
    keys=sum([columns(name) for name in names],[])
    return np.arcsinh(frame[keys].to_numpy(dtype=float))

def predict(x,y,z,group):
    if group=='matched':
        return controls.fit(x,y,z,T,'full')
    A,B=matrix(x,group),matrix(z,group)
    out=[]
    # Same regularization, scaling, ETAS slope bound and nesting as limits.controls.fit.
    for j in range(3):
        a=np.column_stack((controls.design(x,T,j,'full'),A))
        b=np.column_stack((controls.design(z,T,j,'full'),B))
        mu=a[:,12:].mean(0)
        sd=np.maximum(.15,a[:,12:].std(0))
        for mat in [a,b]:mat[:,12:]=np.clip((mat[:,12:]-mu)/sd,-5.,5.)
        start=np.zeros(a.shape[1]);start[1]=1.
        strength=np.full(a.shape[1],100.)
        strength[:2]=[.1,1.]
        strength[2:12]=6.
        def obj(beta):
            s=a@beta
            d=beta-start
            cost=(np.logaddexp(0,s)-s*y[:,j]).sum()+.5*(strength*d)@d
            return cost,a.T@(expit(s)-y[:,j])+strength*d
        res=minimize(obj,start,jac=True,method='L-BFGS-B',bounds=[(None,None),(0,5)]+[(None,None)]*(len(start)-2),
                     options={'maxiter':500,'ftol':1e-11})
        check(res.success,'Calibration failed')
        out.append(expit(b@res.x))
    return valid(np.minimum.accumulate(np.column_stack(out),axis=1),len(z),interior=False)
