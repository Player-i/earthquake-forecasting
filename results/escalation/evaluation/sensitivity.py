"""Exploratory after scoring. Identify where the M5 result is concentrated, without refitting."""
import numpy as np
import pandas as pd
from escalation.panel import EV,load,save
from escalation.features import loss,eligibility
from escalation.evaluate import unlock,verify
from escalation.score import bootstrap
def main():
    unlock()
    verify(EV/'verification.json')
    f=load(EV/'global.csv')
    for key in ('forecasts','outcomes'):
        f=f.merge(load(EV/('global_'+key+'.csv')),on='id',validate='one_to_one')
    f=f[eligibility(f)[:,1]]
    days=pd.to_datetime(f.ms_time,unit='ms',utc=True)
    quarter=(days.dt.year*4+days.dt.quarter).values
    model=loss(f.y5.values,f.model5.values)
    ref=loss(f.y5.values,f.spatial5.values)
    below=eligibility(f)[:,0]
    subgroups=[]
    for group,mask in [('M4 reached',~below),('below M4',below)]:
        rows=f[mask]
        subgroups.append(dict(group=group,n=len(rows),hits=int(rows.y5.sum()),model_expected=rows.model5.sum(),
                 ref_expected=rows.spatial5.sum(),model_loss=model[mask].mean(),spatial_loss=ref[mask].mean(),
                 reduction_pct=100*(1-model[mask].sum()/ref[mask].sum()),**bootstrap(quarter[mask],model[mask],ref[mask])))
    cells=np.floor(f[['lat','lon']].values/10)*10
    tests=[]
    for cell in np.unique(cells,axis=0):
        include=(cells!=cell).any(axis=1)
        tests.append(dict(south=cell[0],west=cell[1],dropped=(~include).sum(),hits_dropped=f.y5.values[~include].sum(),
                   reduction_pct=100*(1-model[include].sum()/ref[include].sum())))
    save(EV/'exploratory_groups.csv',pd.DataFrame(subgroups))
    save(EV/'exploratory_spatial.csv',pd.DataFrame(tests))
    print(pd.DataFrame(subgroups).round(4).to_string(index=False))
    print(pd.DataFrame(tests).reduction_pct.agg(['size','min','max']))
if __name__=='__main__': main()
