"""Exploratory concentration diagnostic on immutable reported forecasts. No estimation."""
import csv
import math
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def read(name):
    with (ROOT/name).open() as f:return list(csv.DictReader(f))
def score(r,method,k):
    yes=int(r['y'+k])
    p=max(1e-6,min(1-1e-6,float(r[method+k])))
    return -math.log(p) if yes else -math.log1p(-p)
def summary(data,k,ref,omitted):
    rr=[r for r in data if r['quarter']!=omitted and r['below'+k]=='True']
    changes=[score(r,ref,k)-score(r,'model',k) for r in rr]
    total=math.fsum(changes)
    pos=[d for d,r in zip(changes,rr) if r['y'+k]=='1']
    neg=[d for d,r in zip(changes,rr) if r['y'+k]=='0']
    return dict(k=k,reference=ref,omitted=omitted,n=len(rr),hits=len(pos),
                gain=total/len(rr),hit_gain=math.fsum(pos)/len(rr),quiet_gain=math.fsum(neg)/len(rr),
                quiet_share_pct=100*math.fsum(neg)/total if total>0 else None,
                reduction_pct=100*total/math.fsum(score(r,ref,k) for r in rr))
def run():
    data=read('anonymous.csv')
    refrows=read('comparisons.csv')
    out=[]
    for k in '456':
        for ref in ('matched','prior'):
            reported=next(r for r in refrows if r['task']=='cross' and r['subset']=='pooled' and r['reference']==ref and r['k']==k)
            full=summary(data,k,ref,'none')
            for col in ('n','hits','gain','hit_gain','quiet_gain','reduction_pct'):
                assert math.isclose(float(reported[col]),full[col],abs_tol=1e-11)
            subset=[summary(data,k,ref,q) for q in sorted({r['quarter'] for r in data if r['below'+k]=='True'})]
            out.extend([full]+subset)
            worst=min(subset,key=lambda r:r['gain'])
            print(k,ref,'quiet share',full['quiet_share_pct'],'min gain omitting',worst['omitted'],round(worst['gain'],7))
    with (ROOT/'concentration.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
if __name__=='__main__':run()
