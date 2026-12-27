"""Complete the legacy feature table after scoring. No fit or inference here."""
import sys
from pathlib import Path
from .fields import join
from .common import save,load,read,check
from globalbench.search import verify
import pandas as pd

if __name__=='__main__':
    verify('freeze.json')
    old=load('test.csv')
    check('y' not in old and len(old)==1427,'Legacy input')
    m,a=join(old,Path(sys.argv[1]))
    save('legacy_fields.csv',m)
    save('legacy_availability.csv',a)
    rows=[]
    for name in ('development','legacy','new','issued'):
        x=read(name+'_fields.csv')
        c=read(name+'_availability.csv')
        check(x.id.equals(c.id),'Coverage order')
        rows.append(dict(partition=name,records=len(x),mechanisms=int(x.fm_ok.sum()),station_fit=int(x.gps_ok.sum()),
                         strain_grid=int(x.grid_ok.sum()),modeled_stress=int((x.stress_count>0).sum()),
                         regional_maps=int(((c.hanagan_points+c.pamir_points)>0).sum()),
                         recent_daily=int((c.daily_stations>0).sum())))
    save('all_coverage.csv',pd.DataFrame(rows))
