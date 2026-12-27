"""Forecast exposure only. No evaluation labels, fitting, or model selection."""
import argparse, csv, json, math
from pathlib import Path
from hashlib import sha256
from collections import Counter
ROOT=Path(__file__).resolve().parent
WEEK=7*86400000
def require(cond,msg):
    if not cond: raise ValueError(msg)
def save(name,rows):
    with (ROOT/name).open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
def extract(data,earlier):
    import pandas as pd
    for src,h in [('versions_qc','af28c492ab520c9f43a7a98c9cf2d65ef67b8a149c4bf20dcd47991fb83e4b65'),('scored','4e1738d2ca43030d7c89bac0de1a52dd09d0eed7fa6100a04812d0cd51fcda2e')]:
        require(sha256((data/(src+'.csv.gz')).read_bytes()).hexdigest()==h,'Changed '+src)
    a=pd.read_csv(data/'versions_qc.csv.gz',usecols=['vid','event','creation_time','update_time','ms_time','ms_mag','magMain','obs','has_fd','source','min_mag'],float_precision='round_trip')
    require(a.source.eq('us').all() and a.vid.is_unique,'Duplicate version or wrong source')
    a['age']=(a.creation_time-a.ms_time)/86400000
    a['seed']=a.ms_mag.fillna(a.magMain)
    for k in [3,4,5,6]:
        a['n'+str(k)]=a.obs.map(lambda z:next((s['count'] for s in json.loads(z) if s['magnitude']==k),-1))
    p=pd.read_csv(data/'scored.csv.gz',usecols=['vid','event','kind','label','t0','t1','above_main','mag','prob'],float_precision='round_trip')
    p=p[(p.kind=='issued')&(p.label=='1 Week')&(p.above_main==False)&p.mag.isin([4,5,6])]
    require(((p.t1-p.t0)==WEEK).all() and p.prob.between(0,1).all(),'Window or probability')
    z=p.pivot(index=['event','vid','t0'],columns='mag',values='prob').rename(columns=lambda k:'p'+str(int(k))).reset_index()
    a=a.merge(z,on=['event','vid'],how='left',validate='one_to_one')
    used=set()
    for label,file in [('early','escalation/evaluation/issued.csv'),('late','renewal/evaluation/late.csv')]:
        ids=pd.read_csv(earlier/file,usecols=['vid','p4','p5','p6'],float_precision='round_trip').set_index('vid')
        require(used.isdisjoint(ids.index) and ids.index.is_unique,'Repeated release')
        used.update(ids.index)
        grid=a.set_index('vid').loc[ids.index,ids.columns]
        require((grid-ids).abs().max().max()<1e-12 and grid.notna().all().all(),'Published risk mismatch')
        a[label]=a.vid.isin(ids.index)
    a.drop(columns=['obs','ms_mag','creation_time','ms_time','source']).sort_values(['update_time','vid']).to_csv(ROOT/'exposure.csv',index=False)
def summarize():
    with (ROOT/'exposure.csv').open() as f: rows=list(csv.DictReader(f))
    require(len(set(r['vid'] for r in rows))==len(rows),'Duplicate release')
    require(all(int(r['n3'])>=0 for r in rows),'Unknown activity')
    active=[r for r in rows if int(r['n3'])>=1]
    broad=[r for r in active if r['has_fd']=='True' and r['min_mag'] and float(r['min_mag'])<=2.95 and r['t0'] and r['age']]
    candidates=[r for r in broad if 1<=float(r['age'])<=3]
    screens={'matched_early':[r for r in rows if r['early']=='True'],'matched_late':[r for r in rows if r['late']=='True'],
             'broad_first_1to3days':candidates,'broad_first_any_age':broad}
    counts={'all_versions':len(rows),'all_ids':len(set(r['event'] for r in rows)),'active_versions':len(active),
            'active_ids':len(set(r['event'] for r in active)),'below4_versions_by_id':dict(Counter(r['event'] for r in rows if float(r['seed'])<3.95)),
            'min_active_seed':min(float(r['seed']) for r in active),'min_active_published_mag':min(float(r['magMain']) for r in active)}
    result=[]
    for label,group in screens.items():
        for k in [4,5,6]:
            eligible=[r for r in group if float(r['seed'])<k-.05 and int(r['n'+str(k)])==0 and r['p'+str(k)]]
            selected={}
            for r in sorted(eligible,key=lambda r:(int(r['update_time']),r['vid'])):
                selected.setdefault(r['event'] if label.startswith('broad') else r['vid'],r)
            probs=[float(r['p'+str(k)]) for r in selected.values()]
            require(all(0<=p<=1 for p in probs),'Invalid probability')
            result.append(dict(panel=label,k=k,screened_versions=len(group),eligible_versions=len(eligible),
                    eligible_ids=len({r['event'] for r in eligible}),included_forecasts=len(selected),expected=math.fsum(probs)))
    (ROOT/'inventory.json').write_text(json.dumps(counts,indent=2)+'\n')
    save('capacity.csv',result)
    print(counts)
    for r in result: print(r['panel'],r['k'],r['eligible_ids'],r['included_forecasts'],round(r['expected'],6))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract',nargs=2,type=Path,metavar=('DATA','RESULTS'))
    args=parser.parse_args()
    if args.extract: extract(*args.extract)
    summarize()
