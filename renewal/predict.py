"""Evaluate a frozen recipe on an unlabelled batch without any evaluation files."""
import argparse
from pathlib import Path
import numpy as np
from escalation.predict import prepare,forecast as previous
from .data import inputs,load,save,check,PS,eligibility,matrix,DAY,epoch
from .search import locked,final
COLUMNS='id ms_time lat lon mag depth radius age start n3 n4 n5 n6 n7 lag inc3 inc4 inc5'.split()

def predict(f,h=None):
    arm='late' if h is None else 'early'
    weights=locked()['weights'][arm]
    train,x,y=inputs(arm)
    check(len(f)>0 and f.id.is_unique and not f.id.isin(train.id).any() and
          f.lat.between(-90,90).all() and f.lon.between(-180,180).all() and
          f.ms_time.ge(epoch(2017)).all() and not f.isna().any().any(),'Invalid batch')
    if h is not None:
        check(list(f)==['id','ms_time','mag','depth','lat','lon'],'Early columns')
        base=f.iloc[:,:4]
        full=prepare(base,h)
        full[['lat','lon']]=f[['lat','lon']].values
        z=matrix(full,h)
        p=final(weights,x,y,z,previous(base,h)[PS].values)
    else:
        check(list(f)==COLUMNS and f.mag.between(3.95,10.).all() and f.depth.between(-5,700).all()
              and f.radius.gt(0).all() and f.age.between(10,60).all() and
              (f.start-f.age).between(0,1/24+1e-10).all(),'Late input columns, age or seed')
        counts=f[['n3','n4','n5','n6','n7']].values
        changes=f[['inc3','inc4','inc5']].values
        earlier=counts[:,:3]-changes
        check(np.all(counts%1==0) and np.all(counts>=0) and np.all(np.diff(counts,axis=1)<=0)
              and np.all(changes%1==0) and np.all(earlier>=0) and np.all(np.diff(earlier,axis=1)<=0)
              and ((f.lag.between(2,10))|((f.lag==0)&f.inc3.eq(0))).all(),'Invalid count history')
        z=matrix(f)
        p=final(weights,x,y,z)
    out=f[['id']].copy()
    out[['below4','below5','below6']]=eligibility(z)
    out[PS]=p
    return out
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--history',type=Path)
    args=cli.parse_args()
    save(args.output,predict(load(args.input),load(args.history) if args.history else None))
