"""Reconstruct the released loss and AUC intervals from case-level projections only.

Requires NumPy with the original multinomial stream. No original code or catalogs.
"""
import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
N = 20_000

def read(name):
    with (HERE / name).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))

def compare(actual, expected, label):
    if not np.allclose(actual, expected, rtol=1e-10, atol=1e-10):
        raise ValueError((label, actual, expected))

def sample(size, rng):
    return rng.multinomial(size, np.repeat(1.0 / size, size), N)

def prob(rows, k, names):
    y = np.array([int(r['y'+k]) for r in rows], dtype=bool)
    p = np.array([[float(r[name+k]) for name in names] for r in rows])
    return y, p

def block_loss(rows, k, names, mode):
    y, p = prob(rows, k, names)
    p = p.clip(1.e-6, 1.-1.e-6)
    loss = np.where(y[:,None], -np.log(p), -np.log1p(-p))
    # Recreate the original block order for the exact same Monte Carlo stream.
    if mode == 'calendar':
        labels = [r['quarter'] for r in rows]
    elif mode == 'primary':
        labels = [(r['region'] != 'WestChina',r['quarter']) for r in rows]
    else:
        labels = [(r['region'],r['quarter']) for r in rows]
    keys = list(dict.fromkeys(labels)) if mode == 'archive' else sorted(set(labels))
    index = dict(zip(keys, range(len(keys))))
    totals = np.zeros((len(keys),len(names)))
    for key, values in zip(labels, loss):
        totals[index[key]] += values
    sums = sample(len(keys), np.random.default_rng(2493)) @ totals
    return np.quantile(100 - 100 * sums[:,[0]] / sums[:,1:], [.025,.975],axis=0)

def primary(data):
    groups = {}
    for r in read('comparisons.csv'):
        groups.setdefault((r['subset'],r['task'],r['k']),[]).append(r)
    count = 0
    for (place,task,k),report in groups.items():
        active = [r for r in data if (place=='pooled' or place==r['region'] or
                  (place=='disjoint' and r['disjoint']=='True')) and
                  (task=='any' or (r['below'+k]=='True' and
                   (task=='cross' or r['below4']=='False')))]
        names = ['model']+[s['reference'] for s in report]
        for mode,prefix in [('primary','pct'),('calendar','calendar')]:
            values = block_loss(active,k,names,mode)
            expected = [[float(s[prefix+'_'+end]) for s in report] for end in ('low','high')]
            compare(values,expected,(place,task,k,mode))
            count += len(report)
    return count

def archive():
    data = read('archive_check/paired.csv')
    report = read('archive_check/comparisons.csv')
    for row in report:
        subset,k = row['subset'],row['k']
        active = [r for r in data if r['below'+k]=='True' and
                  (subset in ('all_records',r['study'],r['region']) or
                   (subset=='disjoint' and r['disjoint']=='True'))]
        result = block_loss(active,k,['frozen','bayes'],'archive')
        compare(result[:,0], [float(row['low']),float(row['high'])], ('archive',subset,k))
    return len(report)

def auc(data):
    full = read('within_network.csv')
    for k in '456':
        active = [r for r in data if r['below'+k]=='True']
        report = [r for r in full if r['k']==k]
        names = [r['model'] for r in report]
        y,p = prob(active,k,names)
        rng = np.random.default_rng(41237)
        numer = np.zeros((N,len(names)))
        denom = np.zeros(N)
        for region in sorted(set(r['region'] for r in active)):
            ix = [i for i,r in enumerate(active) if r['region']==region]
            quarters = sorted(set(active[i]['quarter'] for i in ix))
            weights = sample(len(quarters),rng)
            rank = {q:i for i,q in enumerate(quarters)}
            pos = [i for i in ix if y[i]]
            neg = [i for i in ix if not y[i]]
            if not pos or not neg:
                continue
            slots = [rank[active[j]['quarter']] for j in neg]
            incidence = np.eye(len(quarters))[slots]
            for i in pos:
                # Each positive contributes one comparison for every negative
                # in its network, including negatives in its own quarter.
                higher = p[i] > p[neg]
                ties = p[i] == p[neg]
                points = incidence.T @ (higher + .5*ties)
                copies = weights[:,rank[active[i]['quarter']]]
                denom += copies * (weights @ incidence.sum(axis=0))
                numer += copies[:,None] * (weights @ points)
        usable = denom>0
        scores = numer[usable] / denom[usable,None]
        differences = scores[:,[names.index('model')]] - scores
        result = np.quantile(differences, [.025,.975], axis=0)
        compare(result,[[float(r[b]) for r in report] for b in ('low','high')],('auc',k))
        for r in report:
            if int(r['resamples'])!=usable.sum() or int(r['empty_draws'])!=(~usable).sum():
                raise ValueError(('draws',k,r['model']))
    return len(full)

if __name__=='__main__':
    data = read('anonymous.csv')
    print('Verified loss intervals on the new networks',primary(data))
    print('Verified within-network AUC intervals',auc(data))
    print('Verified archive loss intervals',archive())
