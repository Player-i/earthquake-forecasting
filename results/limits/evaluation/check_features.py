"""Recompute group losses, ETAS contrasts and their paired bootstrap intervals."""
import csv
from pathlib import Path
import numpy as np
from check_intervals import read,compare,block_loss,prob

def run():
    data=read('anonymous.csv')
    tags=read('groups.csv')
    if [r['case'] for r in data]!=[r['case'] for r in tags]:raise ValueError('Order')
    flag={'early':'single','history':'dry','low_report_shift':'changed'}
    calibration=read('calibration.csv')
    for r in calibration:
        k=r['k']
        key=flag.get(r['strat'])
        use=[a for a,b in zip(data,tags) if a['below'+k]=='True' and
             (key is None or (b[key]=='True')==(key==r['group']))]
        y,p=prob(use,k,[r['model']])
        p=p.ravel()
        L=-np.log(np.where(y,p,1-p).clip(1e-6,1-1e-6))
        compare([len(p),y.sum(),p.sum(),p.mean()-y.mean(),L.mean(),L[y].sum(),L[~y].sum()],
                list(map(float,[r[h] for h in ['n','hits','expected','bias','loss','hit_loss','no_hit_loss']])),r)
    contrasts=read('time_and_features.csv')
    groups={}
    for r in contrasts:groups.setdefault((r['subset'],r['k']),[]).append(r)
    for (place,k),report in groups.items():
        use=[a for a in data if a['below'+k]=='True' and (place in ('pooled',a['region'],
            a['region']+'_'+a['quarter'][:4]) or (place=='disjoint' and a['disjoint']=='True'))]
        for r in report:
            names=[r['method'],r['reference']]
            y,p=prob(use,k,names)
            L=-np.log(np.where(y[:,None],p,1-p).clip(1e-6,1-1e-6))
            u,v=L.mean(0)
            compare([u,v,100*(1-u/v)],[float(r[c]) for c in ['loss','ref_loss','reduction_pct']],r)
            if place in ['pooled','disjoint']:
                bounds=block_loss(use,k,names,'archive').ravel()
                compare(bounds,[float(r['low']),float(r['high'])],r)
    print('Verified',len(calibration),'group rows,',len(contrasts),'contrasts and aggregate intervals.')
if __name__=='__main__':run()
