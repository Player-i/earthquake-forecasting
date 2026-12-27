"""Partially pooled calibration of ETAS and the prior model on forward data."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logit,expit
from .data import binary,valid,check
from frontier.forward import T,Q
def design(frame,cols,j,context):
    p=logit(np.clip(frame[cols[j]].values,1e-6,1-1e-6))
    net=np.eye(10)[frame.net.to_numpy(int)]
    X=np.column_stack((np.ones(len(p)),p,net))
    if not context: return X
    # Use identical raw context, with both counts and smoothed frequency ratios.
    extra=[]
    for zone in ['local','wide','netall']:
        total=frame[zone+'3'].values
        for k in ('3','35','4','45','5','6','30d'):
            n=frame[zone+k].values
            extra.append(np.log1p(n))
            if k!='3': extra.append(np.log((n+1)/(total+2)))
        extra.append(frame[zone+'avg'].values)
    for key in ('mag','depth','n3','n4','n5','n6','n7','last6','d1','d1_4','energy','recent','n35','n45'):
        v=frame[key].values
        extra.append(np.log1p(np.maximum(0,v)) if key!='mag' else v)
    for key in ('maxmag','minmag','avgmag','last','first','radial','outer','peakday','peakr','sdmag','conc','dr','drift'):
        extra.append(frame[key].values)
    if context=='full':
        for key in frame.columns:
            if key.startswith(('core','near','af')) and key not in ('coreQuiet','coreBurst'):
                v=frame[key].values
                extra.append(np.log1p(np.maximum(0,v)) if 'Frac' not in key else v)
        for key in ['lastStep','meanStep','maxStep','ups','downs','upMean','minGap','lastGap',
                    'waitingCV','outward','stress','historyStress','oldMaxAge','rankMag','relDepth','axisRatio']:
            v=frame[key].values
            extra.append(np.arcsinh(v))
    if context=='full':
        from .features import FEATURES
        for key in FEATURES:
            extra.append(np.arcsinh(frame[key].values))
    return np.column_stack([X]+extra)
def fit(x,y,z,cols,context):
    out=[]
    for j in range(3):
        a,b=design(x,cols,j,context),design(z,cols,j,context)
        if context:
            mu=a[:,12:].mean(0)
            sd=np.maximum(.15,a[:,12:].std(0))
            for mat in [a,b]: mat[:,12:]=np.clip((mat[:,12:]-mu)/sd,-5.,5.)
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
