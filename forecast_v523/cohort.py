"""Discover versions using metadata alone. No outcomes or scores in the output."""
import sys
from pathlib import Path
import pandas as pd

DAY = 86400000


def candidates(folder):
    versions = pd.read_csv(folder/'versions_qc.csv.gz', low_memory=False)
    windows = pd.read_csv(folder/'scored.csv.gz', usecols=[
        'vid','kind','label','mag','above_main','t0','t1'])
    w = windows[(windows.kind=='issued') & (windows.label=='1 Week') &
                (windows.mag==3) & ~windows.above_main]
    d = versions.merge(w, on='vid', validate='one_to_one')
    start = pd.to_datetime(d.t0, unit='ms')
    keep = ((d.source=='us') & d.has_fd & ~d.region_filled &
            (d.region_class=="['SphRegionCircle']") &
            (start>='2024-12-01') & (start<'2026-10-01') &
            (d.t1-d.t0==7*DAY) & (d.update_time<d.t0) &
            (d.cat_end<=d.creation_time) & (d.creation_time<=d.update_time) &
            (d.creation_time-d.ms_time).between(DAY,7*DAY))
    order = d[keep].sort_values(['update_time','vid']).drop_duplicates('event')
    return order[['event','vid','source','code','update_time','t0']]


if __name__=='__main__':
    candidates(Path(sys.argv[1])).to_csv(sys.argv[2],index=False,mode='x')
