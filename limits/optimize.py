"""Convex combinations with a numerical first-order upper bound on further gain."""
import numpy as np
from scipy.optimize import minimize, brentq

def certificate(w,grad):
    # For feasible v, f(w) - f(v) <= g·w - g·v <= g·w - min_i g_i.
    return max(0.,float(w@grad-np.min(grad)))

def solve(fun,start,tol=1e-8):
    """Solve over a simplex, correcting any residual via pairwise mass transfers."""
    start=np.asarray(start,dtype=float)
    n=len(start)
    trace=[]
    def record(w):
        f,g=fun(w)
        trace.append((float(f),certificate(w,g)))
    record(start)
    if trace[-1][1] <= tol:return start,trace
    res=minimize(fun,start,method='SLSQP',jac=True,bounds=[(0.,1.)]*n,
                 constraints={'type':'eq','fun':lambda w:w.sum()-1.,'jac':lambda w:np.ones(n)},
                 options={'ftol':1.e-14,'maxiter':400},callback=record)
    w=res.x.clip(0,1)
    w=w/w.sum()
    if not np.isfinite(w).all() or fun(w)[0]>fun(start)[0]:w=start.copy()
    for _ in range(3000):
        val,g=fun(w)
        gap=certificate(w,g)
        if gap<=tol:break
        # The gain from moving mass out of i into j is maximal at this pair.
        i=int(np.argmax(np.where(w>0.,g,-np.inf)))
        j=int(np.argmin(g))
        if i==j:break
        d=np.zeros(n); d[j]=1;d[i]=-1
        def slope(t):return fun(w+t*d)[1]@d
        cap=w[i]
        alpha=cap if slope(cap)<=0 else brentq(slope,0.,cap,xtol=1e-15)
        w=w+alpha*d
        record(w)
    w=np.clip(w,0,1); w/=w.sum()
    record(w)
    if not np.isfinite(w).all() or trace[-1][1]>tol*1.001 or trace[-1][0]>trace[0][0]+1e-12:
        raise RuntimeError((res.message,trace[0],trace[-1]))
    return w,trace

def log_rate_loss(densities,cost,reg,anchor,normalizer):
    """Relative intensity rows and total exposure costs of individual experts."""
    def objective(w):
        rate=densities@w
        diff=w-anchor
        score=(cost@w-np.log(rate).sum())/normalizer + reg*(diff@diff)/2
        grad=(cost-(1/rate)@densities)/normalizer + reg*diff
        return score,grad
    return objective
