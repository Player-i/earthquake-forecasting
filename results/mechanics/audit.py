"""Standalone check of locked predictions, screening and reported scores using only Python."""
import csv,json,math,hashlib
from pathlib import Path
out=Path(__file__).resolve().parent
root=out.parents[1]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open() as f: return list(csv.DictReader(f))
def table(n): return read(out/(n+'.csv'))
assert sha(out/'freeze.json')=='fbf461cf4f9eda949c760916980ea81aaa5fe462b8eae9f612a51fa5df86c0be'
for manifest in ['plan','weights','freeze','sensitivity']:
    for p,h in json.loads((out/(manifest+'.json')).read_bytes())['hashes'].items():
        assert sha(root/p)==h,p
exposure={r['id'] for r in table('exclusions')}
scores={(r['panel'],r['model']):r for r in table('scores')}
for name in ['new','issued']:
    x=table(name+'_forecasts')
    y=table(name+'_outcomes')
    blind=table(name+'_sensitivity')
    assert len(x)==len(y)==len(blind)==len({r['id'] for r in x})
    for r,t,a in zip(x,y,blind):
        assert r['id']==t['id']==a['id'] and t['y'] in ['0','1']
        if name=='new': assert r['id'] not in exposure
        assert int(r['t1'])-int(r['t0'])==7*86400000
        r.update(t);r.update(a)
    if name=='issued': panels={'issued':x}
    else: panels={'pooled':x,'2017-21':[r for r in x if int(r['ms_time'])<1640995200000],
                  '2024':[r for r in x if int(r['ms_time'])>=1704067200000]}
    for panel,rows in panels.items():
        for (key,m),score in scores.items():
            if key!=panel: continue
            n=len(rows)
            assert n==int(score['n']) and sum(int(r['y']) for r in rows)==int(score['events'])
            vals=[];brier=[]
            for r in rows:
                p=min(1-1e-6,max(1e-6,float(r[m])))
                vals.append(-math.log(p) if r['y']=='1' else -math.log1p(-p))
                brier.append((float(r[m])-int(r['y']))**2)
            assert abs(sum(vals)/n-float(score['loss']))<1e-12
            assert abs(sum(brier)/n-float(score['brier']))<1e-12
        print(panel,n,'mean loss',scores[panel,'selected']['loss'])
for r in table('comparisons'):
    a,b=[float(scores[r['panel'],r[k]]['loss']) for k in ('model','reference')]
    assert abs(1-a/b-float(r['reduction']))<1e-12
    assert (a<=b/100)==(r['success']=='True')
print('Integrity and point estimates verified')
