"""Check internal hashes, promotion path and every reported paired point estimate."""
import csv,json,hashlib,math,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DEV=ROOT/'results/pulse/dev'
EV=DEV.parent/'evaluation'
def read(p):
    with p.open() as stream: return list(csv.DictReader(stream))
def check(ok,msg):
    if not ok: raise ValueError(msg)
def digest(p):
    data=json.loads(p.read_text())
    for k,w in data['hashes'].items():
        check(hashlib.sha256((ROOT/k).read_bytes()).hexdigest()==w,'Digest '+k)
    return data
def validate_dev():
    plan=digest(DEV/'plan.json')
    lock=digest(DEV/'selection.json')
    weights=lock['weights']
    history=read(DEV/'path.csv')
    names=plan['names']
    check(len(history)==len(names),'Step count')
    for i,(name,row) in enumerate(zip(names,history)):
        w=[float(row[k]) for k in names[:i+1]]
        check(row['added']==name and min(w)>=0 and abs(sum(w)-1.)<1e-12,'Simplex')
        check(float(row['upper_bound'])<1.001e-8,'Certified gap')
        if i:check(float(row['objective'])<=float(history[i-1]['objective'])+1e-11,'Progress')
    for k in names:
        check(abs(weights[k]-float(history[-1][k]))<1e-12,'Weight')
    check(lock['lead']==max(names[1:-1],key=lambda k:weights[k]),'Lead')
    print('Verified development hashes and weights.')
def validate_scores():
    rows=read(EV/'anonymous.csv')
    check(len({r['case'] for r in rows})==len(rows),'Duplicate')
    raw=read(EV/'scores.csv')
    methods={r['model'] for r in raw if r['model']!='unavailable'}
    for r in rows:
        for name in methods:
            check(1>=float(r[name+'4'])>=float(r[name+'5'])>=float(r[name+'6'])>=0,'Probability')
        check(1>=int(r['y4'])>=int(r['y5'])>=int(r['y6'])>=0,'Label')
    ll={}
    for s in raw:
        j=s['k']
        name=s['model']
        def active(r):
            if not (s['subset'] in ['pooled',r['region']] or
                    (s['subset']=='disjoint' and r['disjoint']=='True')): return False
            if s['task']=='any': return True
            if r['below'+j]!='True': return False
            return s['task']=='cross' or r['below4']=='False'
        keep=[r for r in rows if active(r)]
        check(len(keep)==int(s['n']),'Sample')
        if not keep: continue
        y=[int(r['y'+j]) for r in keep]
        p=[float(r[name+j]) for r in keep]
        q=[min(max(v,1e-6),1-1e-6) for v in p]
        loss=math.fsum(-math.log(v) if b else -math.log1p(-v) for b,v in zip(y,q))/len(p)
        bs=math.fsum((b-v)**2 for b,v in zip(y,p))/len(p)
        check(sum(y)==int(s['hits']),'Hits')
        for x,t in [(loss,s['loss']),(bs,s['brier']),(math.fsum(p),s['expected'])]:
            check(math.isclose(x,float(t),rel_tol=1e-10,abs_tol=1e-12),'Score')
        ll[s['subset'],s['task'],j,name]=loss
    pairs=read(EV/'comparisons.csv')
    for s in pairs:
        key=s['subset'],s['task'],s['k']
        reference=ll[key+(s['reference'],)]
        check(math.isclose(reference/ll[key+('model',)],float(s['factor']),rel_tol=1e-10),'Ratio')
    for s in read(EV/'equal_networks.csv'):
        v=[loss for (place,task,k,method),loss in ll.items() if place not in ('pooled','disjoint')
           and (task,k,method)==(s['task'],s['k'],s['model'])]
        check(len(v)==int(s['networks']) and math.isclose(sum(v)/len(v),float(s['loss']),rel_tol=1e-10),'Macro')
    print('Verified',len(rows),'forecast rows,',len(ll),'scores and',len(pairs),'contrasts.')
if __name__=='__main__':
    if '--scores-only' not in sys.argv: validate_dev()
    if (EV/'anonymous.csv').exists(): validate_scores()
