"""M4+ offset calibration and coherent weekly probabilities."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit

DAY = 86_400_000
KEYS = ["mag","mcat","n3","n4","n5","n6","n7","depth","radius","age","start","min_mag",
        "cat_count","cat_maxmag","reg_lat","reg_lon","lat","lon",
        "climbed3","climbed4","etas3","etas4","v33","v34","v5293","v5294"]
PRIOR = np.array([0.,.5,.35,0.])
SD = np.array([.50,.60,.50,.35])
COEFS = ["intercept","main","completeness","marks"]


def design(x):
    main,mc,n,m = x[["mag","mcat","n3","n4"]].to_numpy(float).T
    return np.column_stack((np.ones(len(x)),np.clip(main-5.5,-1.5,1.5),
                            np.clip(mc-3.5,-1.,1.),np.clip(np.log((m+1)/(.1*n+1)),-1.5,1.5)))


def log_odds(p):
    return logit(np.clip(p,1e-9,1-1e-9))


def fit(x,y):
    """Conditional Bernoulli likelihood with diagonal Gaussian regularization."""
    z = design(x)
    offset = log_odds(x.climbed4.to_numpy())
    beta = PRIOR.copy()
    prec = 1/SD**2
    for _ in range(50):
        prob = expit(offset+z@beta)
        grad = z.T@(prob-y)+prec*(beta-PRIOR)
        info = z.T@((prob*(1-prob))[:,None]*z)+np.diag(prec)
        step = np.linalg.solve(info,grad)
        beta -= step
        if np.max(np.abs(step))<1e-10:
            return beta
    raise ValueError("Unconverged M4 logistic correction")


def separate(p):
    """P(M3-only | no M4+) and P(M4+)."""
    a,b=p.T
    return np.divide(a-b,1-b,out=np.zeros_like(a),where=b<1), b


def combine(small,big):
    return np.column_stack([big+(1-big)*small,big])


def prior_path(history,labels):
    """Create a dated path of parameters. No target release can train itself."""
    eligible = history.n3.to_numpy()>0
    end = history.t1.to_numpy()+28*DAY
    y = np.asarray(labels)
    if len(y)!=len(history) or not np.isin(y,[0,1]).all():
        raise ValueError("Expected one binary M4 label per historical issue")
    dates = np.unique(end[eligible])
    rows=[]
    for date in [0,*dates]:
        use = eligible & (end<=date)
        beta = fit(history[use],y[use])
        rows.append([date,int(use.sum()),int(y[use].sum()),*beta])
    return pd.DataFrame(rows,columns=["eligible_ms","training_n","training_hits",*COEFS])


def correct(x,path):
    p = x[["climbed3","climbed4"]].to_numpy(float,copy=True)
    active = x.n3.to_numpy()>=1
    j = np.searchsorted(path.eligible_ms.to_numpy(),x.cat_end.to_numpy(),side="right")-1
    if np.any(j<0) or not path.eligible_ms.is_monotonic_increasing:
        raise ValueError("Invalid coefficient path")
    beta = path[COEFS].to_numpy()[j]
    small,big = separate(p[active])
    shift = (design(x[active])*beta[active]).sum(1)
    p[active] = combine(small,expit(log_odds(big)+shift))
    return p
