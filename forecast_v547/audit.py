"""Standalone audit of frozen V5.47 original probability ratios by Gauss-Jacobi integration."""
import csv, gzip, hashlib, math, json, sys
from pathlib import Path

import numpy as np
from scipy.special import roots_jacobi, betaln

DAY = 86400000

def digest(path, expected):
    b = path.read_bytes()
    if hashlib.sha256(b).hexdigest() != expected:
        raise ValueError(path)
    return b


def probabilities(times, n4, cutoff, start, mc, length):
    # With a=r*A and b=h*B, change coordinates to u=b/(a+b)
    # and v=a+b. The likelihood's radial integral is a Gamma moment.
    # The angular integral is a weighted polynomial of degree k.
    recent = np.array([t+.05 for t in times if t>cutoff-2*length])
    n, k = len(times), len(recent)
    r = 2+math.log((cutoff+.05)/.05)
    h = 35+2*length
    w = math.log((start+.05+length)/(start+.05))
    a = n+.25
    x,weights = roots_jacobi(k//2+1, a-k-1, -.9)
    u = (x+1)/2
    weights = weights/weights.sum()
    ratio = math.exp(betaln(.1, a-k)-betaln(.1, a))

    def local_integral(q):
        R,H = r+w*q,h+length*q
        return ((35/H)**.1 * (r/R)**a * ratio *
                (weights @ np.prod(1-u[:,None]+u[:,None]*recent*R/H,axis=1)))
    e = local_integral(0)
    q4 = (n4+.1+10**(min(4,max(3,mc))-4))/(n+2)
    def model(q):
        no_base=(r/(r+q*w))**a
        no_local=local_integral(q)
        return 1-(no_base+no_local)/(1+e),1-no_local/e,1-no_base
    return np.array([model(1),model(q4)]).T


def load(row,raw):
    root=raw/row['update_time']
    f=json.loads(digest(root/'forecast.json',row['forecast_sha256']))
    d=json.loads(digest(root/'forecast_data.json',row['data_sha256']))
    start,end=int(row['t0']),int(row['t1'])
    cat=d['catalog']
    assert cat['ForecastCatalog']==45001
    origin=d['mainshock']['mainshock_time']
    cutoff=d['results']['catalog_end_time']
    assert cutoff<=f['creationTime']<=int(row['update_time'])<=int(row['index_time'])<start
    assert cutoff<=d['creation_time_millis']<=int(row['update_time'])
    times=[]
    n4=0
    for mt in cat['mag_time_list'][:cat['eqk_count']]:
        dat,mag=divmod(mt,32768)
        t=dat%(2**46)-2**45
        assert t<=cutoff
        if t-origin>=3 and mag>=16384+2950:
            times.append((t-origin)/DAY)
            n4+=int(mag>=16384+3950)
    obs={x['magnitude']:x['count'] for x in f['observations']}
    assert [len(times),n4]==[obs[3],obs[4]]
    win,=[b for b in f['forecast'] if b['label']=='1 Month']
    assert win['timeStart']==start and win['timeEnd']==end
    usgs={b['magnitude']:b['probability'] for b in win['bins']}
    args=times,n4,(cutoff-origin)/DAY,(start-origin)/DAY,f['model']['parameters']['Mcat'],(end-start)/DAY
    return np.vstack((probabilities(*args),[usgs[3],usgs[4]])),args


def audit(raw,data):
    manifest=Path('results/v5.47/manifest.csv')
    rows=list(csv.DictReader(digest(manifest,'4b12de4870e2fd235f71afd2fadc9131c26c9b78abb516a0ff047a30a007e6f9').decode().splitlines()))
    locked={r['vid']:r for r in rows if r['status']=='ok'}
    assert len(locked)==len(rows)==147
    forecasts,inputs=zip(*(load(r,raw) for r in rows))
    p3,p4=np.stack(forecasts).transpose(2,0,1)
    mass=np.clip(np.stack([1-p3,p3-p4,p4],axis=-1),1e-6,None)
    mass/=mass.sum(axis=2,keepdims=True)
    truth={}
    archive=data/'scored.csv.gz'
    digest(archive,'4e1738d2ca43030d7c89bac0de1a52dd09d0eed7fa6100a04812d0cd51fcda2e')
    with gzip.open(archive,'rt') as f:
        for v in csv.DictReader(f):
            if v['vid'] not in locked or v['kind']!='issued' or v['label']!='1 Month' or v['above_main']!='False': continue
            m=float(v['mag'])
            if m not in (3,4): continue
            r=locked[v['vid']]
            assert v['t0']==r['t0'] and v['t1']==r['t1'] and v['complete']=='True'
            key=(r['vid'],m)
            assert key not in truth
            truth[key]=int(float(v['N'])>0)
    y=np.array([truth[v,3]+truth[v,4] for v in locked])
    ll=np.log(mass[np.arange(len(rows)),:,y])
    print('windows, hits, M4',len(y),sum(y>0),sum(y==2))
    for label,i in [('V5.47',0),('always_local',1),('V5.29',2)]:
        print(label,'vs USGS, V5.29',np.exp((ll[:,i:i+1]-ll[:,[3,2]]).mean(axis=0)).tolist())
    return forecasts,inputs

if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
