"""Audit the timing of non-ID overlap exclusions without extracting event labels."""
from pathlib import Path
import sys
from .cohort import *
from .common import save

def review(folder):
    _,x=catalogs(folder)
    x.attrs['absent']=set()
    shift=epoch(2024)-epoch(2017)
    b,_,_=sequences(x.assign(t=x.t-shift),test=True)
    b[['ms_time','cat_end','t0','t1']]+=shift
    old=exposed()
    b=b[(b.t1<=END)&~b.id.isin(old.id)].reset_index(drop=True)
    v=xyz(b.lat,b.lon)
    u=xyz(old.lat,old.lon)
    rows=[]
    for i,r in enumerate(b.itertuples()):
        close=(old.ms_time<r.t1)&(old.t1>r.ms_time)&(distance(v[i],u)<=r.radius+old.radius)
        if not close.any(): continue
        j=old.loc[close,'ms_time'].min()
        period='prior' if j<r.ms_time else 'history' if j<=r.cat_end else 'gap' if j<r.t0 else 'target'
        rows.append(dict(id=r.id,first_conflict=period,any_post_cutoff=bool((old.loc[close,'ms_time']>r.cat_end).any())))
    a=pd.DataFrame(rows)
    print(a.first_conflict.value_counts(),a.any_post_cutoff.sum())
    save('overlap_timing.csv',a)

if __name__=='__main__': review(Path(sys.argv[1]))
