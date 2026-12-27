"""Paired scores on a fixed selection. Each resample draws paired quarters or paired issued IDs."""
import numpy as np
import pandas as pd
from .common import load,merge,read,weights,sha,check,verify,OUT,loss,save
from .sensitivity import PIN

def evaluate():
    weights()
    check(sha(OUT/'freeze.json')==PIN and sha(OUT/'sensitivity.json')=='c8c5195e81d2f2751a34130facc45fee1eac9884ac622e1eb6ff447ce0b16fa3','Forecast lock')
    verify('freeze.json')
    verify('sensitivity.json')
    scores=[]; deltas=[]; coverage=[]; yearly=[]
    for name in ['development','new','issued']:
        fields=read(name+'_fields.csv')
        a=read(name+'_availability.csv')
        check(a.id.equals(fields.id),'Availability alignment')
        coverage.append(dict(panel=name,n=len(a),mechanisms=int(fields.fm_ok.sum()),gps=int(fields.gps_ok.sum()),
            grid=int(fields.grid_ok.sum()),stress=int((fields.stress_count>0).sum()),hanagan=int((a.hanagan_points>0).sum()),
            pamir=int((a.pamir_points>0).sum()),daily=int((a.daily_stations>0).sum())))
        if name=='development': continue
        x=merge(merge(read(name+'_forecasts.csv'),read(name+'_outcomes.csv')),read(name+'_sensitivity.csv'))
        check(x.y.isin([0,1]).all(),'Not binary')
        x['year']=pd.to_datetime(x.ms_time,unit='ms').dt.year
        for yr,f in x.groupby('year'):
            yearly.append(dict(panel=name,year=yr,n=len(f),events=f.y.sum(),**{m:loss(f.y,f[m]).mean()
                         for m in ['selected','parent','spatial','temporal' if name=='new' else 'USGS']}))
        panels={'pooled':x,'2017-21':x[x.year<=2021],'2024':x[x.year==2024]} if name=='new' else {'issued':x}
        for panel,f in panels.items():
            refs=['temporal','enhanced_ETAS','spatial'] if name=='new' else ['USGS','spatial']
            models=['selected','parent','muted','fault','GPS','stress','all']+refs
            y=f.y.to_numpy()
            blocks=pd.to_datetime(f.ms_time,unit='ms').dt.to_period('Q') if name=='new' else f.id
            inv=pd.factorize(blocks)[0]
            k=inv.max()+1
            w=np.random.default_rng(83604).multinomial(k,np.full(k,1./k),size=20000)
            vals={m:loss(y,f[m]) for m in models}
            res={m:w@np.bincount(inv,weights=vals[m]) for m in models}
            for m in models:
                p=f[m].to_numpy()
                scores.append(dict(panel=panel,model=m,n=len(y),events=y.sum(),expected=p.sum(),
                     loss=vals[m].mean(),brier=np.mean((p-y)**2),hit_loss=vals[m][y==1].mean(),
                     quiet_loss=vals[m][y==0].mean(),large_trigger=int((f.mag>=4.95).sum())))
            pairs=[('selected',m) for m in refs+['parent','muted']]+[(m,'parent') for m in ['fault','GPS','stress','all']]
            for m,r in pairs:
                a,b=vals[m],vals[r]
                low,high=np.quantile(1-res[m]/res[r],[.025,.975])
                deltas.append(dict(panel=panel,model=m,reference=r,n=len(y),blocks=k,
                      loss=a.mean(),ref_loss=b.mean(),reduction=1-a.mean()/b.mean(),lower=low,upper=high,
                      factor=b.mean()/a.mean(),target=b.mean()/100,success=a.mean()<=b.mean()/100,
                      mean_gain=(b-a).mean(),drop_best=((b-a).sum()-(b-a).max())/(len(y)-1),
                      brier_gain=np.mean((f[r]-y)**2-(f[m]-y)**2)))
    for n,data in [('scores',scores),('comparisons',deltas),('coverage',coverage),('years',yearly)]:
        save(n+'.csv',pd.DataFrame(data))

if __name__=='__main__': evaluate()
