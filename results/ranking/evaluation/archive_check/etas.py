"""Secondary analysis of archived ETAS forecasts. No estimation or model selection."""
from pathlib import Path
import csv
import sys
import numpy as np
from verify import concordance, log_loss, read_csv

DIRECTORY = Path(__file__).resolve().parent
RECIPE = {'regional':'calibrated','adaptive':'context_etas','frontier':'full_etas','ranking':'matched'}
MODELS = ['frozen','calibrated','spatial','bayes']

def write(name, rows):
    with (DIRECTORY / name).open('w',newline='') as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)

def export():
    # Requires the complete four historical research directories.
    from hashlib import sha256
    import json
    root = DIRECTORY.parents[3]
    original = []
    for study, comparator in RECIPE.items():
        ev = root / 'results' / study / 'evaluation'
        fn = ev / 'forecasts.csv'
        record = json.loads((ev/'prediction_lock.json').read_text())
        if sha256(fn.read_bytes()).hexdigest() != record['hashes'][str(fn.relative_to(root))]:
            raise ValueError('Historical forecast changed '+study)
        with fn.open() as stream:
            for r in csv.DictReader(stream):
                out={'study':study}
                for k in '456':
                    out['frozen'+k] = float(r['model'+k])
                    out['calibrated'+k] = r[comparator+k]
                    out['spatial'+k] = r['spatial'+k]
                original.append(out)
    rows = []
    for i,p in zip(np.random.default_rng(7261).permutation(len(original)),read_csv('paired.csv'),strict=True):
        r = original[i]
        if r['study']!=p['study'] or any(r['frozen'+k]!=float(p['frozen'+k]) for k in '456'):
            raise ValueError('Join mismatch '+p['case'])
        rows.append({'case':p['case'],**{a:v for a,v in r.items() if a.startswith(('calibrated','spatial'))}})
    write('etas_probabilities.csv',rows)

def pct(loss):
    return 100*(1.-loss[...,0:1]/loss[...,1:])

def interval(mass):
    n = len(mass)
    rng = np.random.default_rng(94736)
    # Same draws for all methods. Bound peak memory on the largest panel.
    draws = [pct(rng.multinomial(n,np.repeat(1./n,n),size=1000) @ mass) for _ in range(20)]
    return np.percentile(np.vstack(draws),[2.5,97.5],axis=0)

def evaluate(rows,k,subset):
    records = [(r['region'],int(r['y'+k]),[float(r[m+k]) for m in MODELS]) for r in rows]
    q = np.array([rec[2] for rec in records])
    if not (np.isfinite(q).all() and q.min()>=0 and q.max()<=1):
        raise ValueError('Invalid forecast')
    L = np.array([[log_loss(y,p) for p in probs] for _,y,probs in records])
    auc = [concordance(records,i)[1] for i in range(len(MODELS))]
    region,group = np.unique([r['region'] for r in rows],return_inverse=True)
    _,block = np.unique([r['region']+'/'+r['quarter'] for r in rows],return_inverse=True)
    by_region = np.zeros((len(region),len(MODELS)))
    by_quarter = np.zeros((block.max()+1,len(MODELS)))
    np.add.at(by_region,group,L)
    np.add.at(by_quarter,block,L)
    mean = L.mean(axis=0)
    macro = pct((by_region/np.bincount(group)[:,None]).mean(axis=0))
    drop = pct(L.sum(axis=0)-by_region)
    low,high = interval(by_quarter)
    rlow,rhigh = interval(by_region)
    hits = sum(r[1] for r in records)
    for j,name in enumerate(MODELS[1:]):
        yield dict(subset=subset,k=k,reference=name,n=len(rows),hits=hits,networks=len(region),
                   frozen_loss=mean[0],reference_loss=mean[j+1],reduction_pct=pct(mean)[j],
                   quarter_low=low[j],quarter_high=high[j],network_low=rlow[j],network_high=rhigh[j],
                   equal_network_pct=macro[j],worst_omission_pct=drop[:,j].min(),
                   omitted_at_worst=region[drop[:,j].argmin()],best_omission_pct=drop[:,j].max(),
                   omitted_at_best=region[drop[:,j].argmax()],frozen_auc=auc[0],reference_auc=auc[j+1],
                   networks_improved=int((by_region[:,0]<by_region[:,j+1]).sum()))

def run():
    data = []
    for p,e in zip(read_csv('paired.csv'),read_csv('etas_probabilities.csv'),strict=True):
        if p['case']!=e['case'] or int(p['case'])!=len(data)+1:
            raise ValueError('Misaligned projections')
        data.append({**p,**e})
    results = []
    for subset in ['all_records','disjoint',*RECIPE]:
        kept = [r for r in data if subset in ('all_records',r['study']) or (subset=='disjoint' and r['disjoint']=='True')]
        for k in '456':
            eligible = [r for r in kept if r['below'+k]=='True']
            results.extend(evaluate(eligible,k,subset))
    for row in results:
        if row['reference']=='bayes':
            tab = next(a for a in read_csv('comparisons.csv') if a['subset']==row['subset'] and a['k']==row['k'])
            if abs(float(tab['reduction_pct'])-row['reduction_pct'])>1.e-8:
                raise ValueError('Cross-check failed')
    write('sensitivity.csv',results)
    print('Verified retrospective Bayesian contrasts and calculated',len(results),'sensitivity results.')
if __name__=='__main__':
    if sys.argv[1:]==['--export']: export()
    run()
