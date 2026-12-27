"""An optimistic bound for any monotone change to each network's probabilities.

For a crossing ranked below a quiet case, any transformed scores q <= r
satisfy q * (1-r) <= 1/4, costing at least log(4) nats for the pair.
Disjoint pairs give additive bounds. The routine only counts pairs.
It does not fit a calibration or issue replacement predictions.
"""
from pathlib import Path
import csv
import math
from collections import defaultdict

ROOT = Path(__file__).resolve().parent

def read(name):
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f))

def inversions(pos,neg):
    # Ascend through positive probabilities and use the smallest available
    # quiet probability >= each. Earlier discarded cases can never qualify.
    quiet = sorted(neg)
    i = n = 0
    for score in sorted(pos):
        while i < len(quiet) and quiet[i] < score:
            i += 1
        if i == len(quiet):
            break
        n += 1
        i += 1
    return n

def analyze(rows,k,name,loss):
    eligible = [r for r in rows if r['below'+k]=='True']
    groups = defaultdict(lambda:[[],[]])
    for row in eligible:
        groups[row['region']][int(row['y'+k])].append(float(row[name+k]))
    n = len(eligible)
    hits = sum(len(g[1]) for g in groups.values())
    pairs = sum(inversions(g[1],g[0]) for g in groups.values())
    floor = pairs*math.log(4)/n
    budget = loss*n/50
    # If one true event has m false cases tied or ranked higher, its loss
    # plus those quiet losses is at least log(m+1)+m log(1+1/m).
    m = 0
    while m<n-hits and math.log(m+2)+(m+1)*math.log1p(1/(m+1)) <= budget:
        m+=1
    return dict(k=k,model=name,n=n,crossings=hits,matched_loss=loss,required_loss=loss/50,
                pairs=pairs,pair_budget=math.floor(budget/math.log(4)),min_loss=floor,
                max_factor=loss/floor if floor else '',max_quiet_above_one_hit=m)

def run():
    if any(inversions(a,b)!=v for a,b,v in [([.2,.3],[.1,.2,.3],2),([.9],[.7],0),
            ([.5,.6],[.6],1),([],[.3],0),([.1],[],0),([.2,.3],[.25,.25],1)]):
        raise ValueError('Invalid matching')
    data = read('anonymous.csv')
    results = []
    report = read('scores.csv')
    for k in '456':
        scores = {r['model']:float(r['loss']) for r in report
                  if r['subset']=='pooled' and r['task']=='cross' and r['k']==k}
        for name in scores:
            x = analyze(data,k,name,scores['matched'])
            if x['min_loss'] > scores[name]+1e-12:
                raise ValueError('Invalid loss bound')
            results.append(x)
    with (ROOT/'rank_limit.csv').open('w',newline='') as f:
        out = csv.DictWriter(f,fieldnames=list(results[0]))
        out.writeheader()
        out.writerows(results)
    print('Audited order-preserving loss bounds for',len(results),'model and threshold pairs.')

if __name__=='__main__':
    run()
