"""Spatial ETAS transfer with interval counts, using the original seed and mark model."""
from hashlib import sha256
import numpy as np
from escalation import spatial
from oaf import transfer
from .data import check

def conditioned(r,rng):
    # Keep the published total count in each mark bin. Draw marks and radii
    # as in the transfer, condition on the increment in M3/M4/M5 separately.
    original=transfer.history(r,rng)
    if r.lag==0: return original
    t,x,y,m=original
    after=m[1:]
    hi=np.array([r.inc3-r.inc4,r.inc4-r.inc5,r.inc5],int)
    cat=(after>=4).astype(int)+(after>=5)
    recent=[]
    for k,v in enumerate(hi):
        pool=np.flatnonzero(cat==k)
        check(0<=v<=len(pool),'Inconsistent increment')
        recent.extend(rng.choice(pool,size=v,replace=False))
    is_recent=np.zeros(len(after),bool)
    is_recent[np.asarray(recent,int)]=True
    cut=r.age-r.lag
    low,high=np.where(is_recent,cut,0),np.where(is_recent,r.age,cut)
    u=rng.uniform(np.log(low+.05),np.log(high+.05))
    times=np.r_[0.,np.exp(u)-.05]
    order=np.argsort(times)
    return (t[0]+times[order],x[order],y[order],m[order])
def interval_spatial(f):
    rows=[]; cache={}
    for r in f.itertuples(index=False):
        key=sha256(f'{spatial.SEED}/{r.id}'.encode()).hexdigest()
        rng=np.random.default_rng(int(key[:16],16))
        samples=[conditioned(r,rng) for _ in range(spatial.HISTORIES)]
        histories=tuple(np.stack(a) for a in zip(*samples,strict=True))
        rows.append((r.id,*spatial._probabilities(r,histories,cache)))
    return spatial._frame(rows)
