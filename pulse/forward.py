"""Embargoed training folds and parity-excluded network transfer diagnostics."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .data import DEV,epoch,DAY,binary,load,save,check,cases,valid
from .model import NAMES,predict
YEARS=tuple(range(2012,2017))
def samples():
    f,x,m=cases()
    table=load(DEV/'activity.csv')
    check(len(f)==len(table) and table.id.equals(f.id),'Order')
    return f,x.join(table.drop(columns='id')),binary(m)
def folds(f,x):
    for year in YEARS:
        earlier=f.t1.le(epoch(year)-28*DAY).values
        later=f.year.eq(year).values
        check(f.t1[earlier].max()+28*DAY<=f.ms_time[later].min(),'Embargo')
        yield 'time',earlier,later
        for side in (0,1):
            here=(x.net.values%2)==side
            train=earlier&~here
            test=later&here
            check(set(x.net[train]).isdisjoint(x.net[test]),'Group overlap')
            yield 'transfer',train,test
def initialize():
    global DATA
    DATA=samples()
def forward(name):
    f,x,y=DATA
    outputs={a:np.full((len(f),3),np.nan) for a in ('time','transfer')}
    for arm,train,test in folds(f,x):
        check(np.isnan(outputs[arm][test]).all(),'Repeat')
        outputs[arm][test]=predict(x[train],y[train],x[test],name)
    use=f.year.ge(YEARS[0]).values
    out=f.loc[use,['id']].copy()
    for arm,values in outputs.items():
        out[[arm+str(k) for k in (4,5,6)]]=valid(values[use],len(out),interior=False)
    save(DEV/'streams'/(name+'.csv'),out)
    return name
def run():
    from .search import PLAN,verify
    verify(PLAN)
    with ProcessPoolExecutor(3,initializer=initialize) as pool:
        for group in pool.map(forward,NAMES):print(group,flush=True)
if __name__=='__main__':run()
