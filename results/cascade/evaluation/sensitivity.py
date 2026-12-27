"""Reporting only. Recreate sensitivity.csv and inspect proximity using the anonymous releases."""
import csv
from pathlib import Path
import math
from collections import Counter
from io import StringIO
import sys
ROOT=Path(__file__).resolve().parent

def read(tag,stem):
    with (ROOT/tag/(stem+'.csv')).open() as f:
        return list(csv.DictReader(f))

def rows(tag):
    data=read(tag,'anonymous')
    grp={r['case']:r['group'] for r in read(tag,'proximity')}
    assert set(grp)=={r['case'] for r in data}
    assert len(data)==len(grp)
    primary='chain' if tag=='replication' else 'candidate'
    others=['base'] if tag=='replication' else ['base','chain']
    cohorts={'all':data,'disjoint':[d for d in data if d['disjoint']=='True']}
    # Post hoc coverage check. The Peru extract has a reporting gap in 2024–25.
    if tag=='transfer':
        cohorts['omit_Peru_after_gap']=[d for d in data
            if d['region']!='Peru' or d['quarter']<'2024Q1']
    for place in sorted(set(d['region'] for d in data)):
        cohorts['omit_'+place]=[d for d in data if d['region']!=place]
    for key,d in cohorts.items():
        hits=[r for r in d if int(r['y'])]
        def total(m):
            return math.fsum(-math.log(float(r[m])) if int(r['y']) else -math.log1p(-float(r[m])) for r in d)
        for ref in others:
            yield dict(stage=tag,subset=key,model=primary,reference=ref,n=len(d),hits=len(hits),
                       reduction_pct=round(100*(1-total(primary)/total(ref)),8),
                       hit_area_quarters=len({(x['region'],x['quarter']) for x in hits}),
                       proximity_groups=len({grp[x['case']] for x in d}),
                       hit_groups=len(Counter(grp[x['case']] for x in hits)))

if __name__=='__main__':
    table=list(rows('replication'))+list(rows('transfer'))
    out=StringIO()
    writer=csv.DictWriter(out,fieldnames=list(table[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(table)
    path=ROOT/'sensitivity.csv'
    if sys.argv[1:]==['--write']:
        with path.open('x') as f:f.write(out.getvalue())
    if out.getvalue()!=path.read_text():raise ValueError('Sensitivity table mismatch')
    print('Verified',len(table),'sensitivities')
