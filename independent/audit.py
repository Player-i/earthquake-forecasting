"""Offline point-score checks against bundled case records, using the standard library."""
import csv
import math
import json
from hashlib import sha256
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/'results'
A=ROOT/'independent'
T=ROOT/'training_week'


def require(condition):
    if not condition:
        raise ValueError('Independent arithmetic mismatch')


def table(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def close(a,b):
    require(abs(float(a)-float(b))<1e-12)


def lp(y,p):
    p=min(1-1e-6,max(float(p),1e-6))
    return math.log(p) if int(y) else math.log1p(-p)


def alaska():
    b=(A/'frozen.json').read_bytes()
    doc=json.loads(b)
    report=json.loads((A/'verification.json').read_bytes())
    require(sha256(b).hexdigest()==report['forecast_lock']=='b6896bd77f38f496941375d0637c8cc8f710a12deefb31c729c1b4176bc97a8e')
    require(report['agreed'] and report['primary']['y']==report['crosscheck']['y'])
    y=report['primary']['y']
    f=(A/'source/1792235834421.json').read_bytes()
    require(sha256(f).hexdigest()==report['issued_product'])
    week,=[w for w in json.loads(f)['forecast'] if w['label']=='1 Week']
    require((week['timeStart'],week['timeEnd'])==(doc['start'],doc['end']))
    ref,=[b['probability'] for b in week['bins'] if b['magnitude']==4]
    old=json.loads((ROOT/'chron/autumn.json').read_bytes())['issues'][0]
    require(old['vid']==doc['vid'] and doc['last_training_available']<=doc['cat_end']<doc['excluded_final_cutoff'])
    close(old['binary4'],doc['models']['round25_binary'])
    close(old['selected4'],doc['models']['round29_selected'])
    rows=table(A/'alaska.csv')
    require(len(rows)==5)
    for r in rows:
        p=dict(USGS=ref,**doc['models'])[r['model']]
        close(r['p4'],p)
        close(r['gain'],math.exp(lp(y,p)-lp(y,ref)))
        close(r['brier'],(y-p)**2)
    print('Alaska frozen predictions and five rows verified')


def check_panel(pred,obs,base,rows):
    y={r['id']:int(r['y4']) for r in obs}
    require(len(pred)==len(y)==len(obs) and {r['id'] for r in pred}==set(y))
    require(len(base)==len(y))
    g=[]
    loss=[]
    for row in pred:
        k=row['id']
        p=float(row['candidate'])
        g.append(lp(y[k],p)-lp(y[k],base[k]))
        loss.append((p-y[k])**2)
    close(rows['gain'],math.exp(math.fsum(g)/len(g)))
    close(rows['brier'],math.fsum(loss)/len(g))
    close(rows['drop_best'],math.exp((math.fsum(g)-max(g))/(len(g)-1)))
    print('Checked',len(g),'paired forecasts, gain',rows['gain'])


def audit():
    alaska()
    preds=table(T/'predictions.csv')
    labels=table(T/'labels.csv')
    require(sha256((T/'recipe.json').read_bytes()).hexdigest()=='89e7c7c552e4b80c16fca0287f97c858e35884b6fbcfeaf70180a84a0f34785f')
    candidate,=[r for r in table(T/'scores.csv') if r['model']=='candidate']
    check_panel(preds,labels,{r['id']:r['p0'] for r in preds},candidate)
    weekly=table(T/'historical_predictions.csv')
    h=table(ROOT/'chron/cases.csv')
    early=set(r['id'] for r in table(T/'issues.csv'))
    prior=set(r['id'] for r in h)
    tests=set(r['id'] for r in json.loads((ROOT/'chron/autumn.json').read_bytes())['issues'])
    require(early.isdisjoint(prior) and tests.isdisjoint(early|prior))
    for tag,split in [('all',None),('earlier','dev'),('later','test')]:
        p=[r for r in weekly if not split or r['split']==split]
        z=[r for r in h if not split or r['split']==split]
        c,=[r for r in table(T/'historical_scores.csv') if r['panel']==tag and r['model']=='candidate']
        check_panel(p,z,{r['id']:r['USGS'] for r in z},c)
        upper=math.exp(-math.fsum(lp(r['y4'],r['USGS']) for r in z)/len(z))
        close(upper,c['ceiling'])
        require(upper<1.5)


if __name__=='__main__':
    audit()
