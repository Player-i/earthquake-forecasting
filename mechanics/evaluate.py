"""One-way evaluation. Run 'lock' prior to 'score SHA256'."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from globalbench.predict import forecast as primary,MAIN,EVENT
from globalbench.catalog import future
from .common import OUT,OLD,ROOT,save,read,load,merge,weights,verify,check,pins,sha
from .cohort import PRIOR,cases,catalogs
from .model import forecast
from .fields import INPUT,join

def estimate(arm,f,h,cov):
    check('y' not in f and 'y4' not in f,'Outcomes prohibited')
    x=merge(f,cov)
    if arm=='A':
        from globalbench.spatial import calculate
        raw=primary(f[MAIN],h[EVENT])
        check(raw.id.equals(f.id) and raw.t0.equals(f.t0) and raw.t1.equals(f.t1),'Target mismatch')
        groups=h.groupby('id')
        sp=[calculate(r,groups.get_group(r.id)) for r in f.assign(reg_lat=f.lat,reg_lon=f.lon).itertuples()]
        x['p']=raw.m4_probability
        x['etas']=raw.etas
        out=forecast(arm,x[INPUT+['etas']])
        out['temporal']=raw.etas
        out['spatial']=sp
    else:
        z=merge(f,load('issued.csv')[['id','K','ETAS','t0','t1']].rename(columns={'t0':'start0','t1':'stop1'}))
        check(z.t0.equals(z.start0) and z.t1.equals(z.stop1) and len(z)==47,'USGS windows')
        x['p']=z.K
        out=forecast(arm,x[INPUT])
        out['spatial']=z.ETAS
    check(out.ge(0).all().all() and out.le(1).all().all(),'Probability range')
    return pd.concat([f[['id','ms_time','t0','t1','mag']],out],axis=1)

def lock(world,folder):
    weights()
    f,h,c=cases(world)
    print(c,flush=True)
    save('screen.json',c)
    save('new.csv',f)
    save('history.csv',h)
    old=pd.read_csv(ROOT/'results/oaf/issues.csv',float_precision='round_trip').query('n3>=1').reset_index(drop=True)
    check(not set(f.id)&set(old.id),'Issued reuse')
    files=['new.csv','history.csv','screen.json','weights.json','plan.json']
    for arm,panel,frame in [('A','new',f),('K','issued',old)]:
        fields,audit=join(frame,folder)
        pred=estimate(arm,frame,h,fields)
        for name,table in [('fields',fields),('availability',audit),('forecasts',pred)]:
            p=panel+'_'+name+'.csv'
            save(p,table)
            files.append(p)
        print(panel,len(pred),flush=True)
    # Include only the prior geometry that was used to exclude other panels.
    from .cohort import exposed
    save('exclusions.csv',exposed())
    paths=[OUT/s for s in files+['exclusions.csv']]+[OLD/'issued.csv',ROOT/'results/oaf/issues.csv']
    save('freeze.json',dict(hashes=pins(paths)))
    print('Forecast SHA256',sha(OUT/'freeze.json'))

def score(world,digest):
    weights()
    check(sha(OUT/'freeze.json')==digest,'Wrong prediction digest')
    verify('freeze.json')
    f=read('new.csv')
    x=pd.concat(catalogs(world),ignore_index=True)
    check(x.t.is_monotonic_increasing and x.id.is_unique,'Catalog order')
    _,y=future(x,f)
    save('new_outcomes.csv',pd.DataFrame(dict(id=f.id,y=y)))
    z=read('issued_forecasts.csv')[['id']]
    for name,col in [('controls','p4'),('labels','y4')]:
        z=merge(z,pd.read_csv(ROOT/f'results/oaf/{name}.csv',usecols=['id',col],float_precision='round_trip'))
    save('issued_outcomes.csv',z.rename(columns={'p4':'USGS','y4':'y'}))

if __name__=='__main__':
    if sys.argv[1]=='lock': lock(Path(sys.argv[2]),Path(sys.argv[3]))
    elif sys.argv[1]=='score': score(Path(sys.argv[2]),sys.argv[3])
    else: raise ValueError('Expected lock or score')
