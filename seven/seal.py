"""Bind data prefixes, fitted parameters and unchanged scoring code before assessment."""
from .io import *
from .fit import UNIQUE
from . import statistics

def files():
    names=['__init__.py','PROTOCOL.md','sources.sha256','io.py','partition.py','fit.py',
           'geo.py','design.py','train.py','statistics.py','score.py','seal.py']
    frozen=[HERE/n for n in names]
    frozen+=[ROOT/n for n in ['requirements.txt','etasfast/build.sh','seven/run.sh','forecast_v4/npp/npp.py','forecast_v4/npp/npp.c',
        'stockman/catalog.py','stockman/calibrate.py','stockman/model.py','stockman/panel.py']]
    for path,pattern in [('etasfast/csrc','*.c'),('etasfast/csrc','*.h'),('etasfast/etasfast','*.py')]:
        frozen+=sorted((ROOT/path).glob(pattern))
    frozen+=[DEV/n for n in ['inputs.json','scores.csv','comparisons.csv','targets.csv','blocks.csv']]
    for n,c in UNIQUE:
        for t in ['val','test']:
            stamp=key(n,c,t)
            frozen+=[DEV/folder/(stamp+'.json') for folder in ('fits','corrections')]
    return frozen
def validate():
    rec=meta(DEV/'inputs.json')
    for n in NAMES:
        for f,k in [('events.csv','sha256'),('config.json','config'),('polygon.npy','polygon')]:
            need(sha(paths(n)/f)==rec[n][k],n+' changed prefix')
        need(calendar(n)==rec[n]['calendar'],'Calendar change')
    for n,c in UNIQUE:
        for t in ['val','test']:
            fit=meta(DEV/'fits'/(key(n,c,t)+'.json'))
            stop=calendar(n)[2 if t=='val' else 3]
            need(fit['stop']==stop and fit['convergence']<.001,'Bad fit')
            models=meta(DEV/'corrections'/(key(n,c,t)+'.json'))
            for k in ['3','4']:
                need(models[k]['n']==fit['n'+k] and models[k]['trees']==400,'Changed tree recipe')
                need(sha(BASE/'models'/(key(n,c,t)+'_'+k+'.pkl'))==models[k]['model_sha256'],'Tree drift')
def verify():
    lock=meta(DEV/'lock.json')
    for key,h in lock['hashes'].items(): need(sha(ROOT/key)==h,'Frozen input changed '+key)
    for n,info in meta(DEV/'inputs.json').items():
        for path,key in [('polygon.npy','polygon'),('config.json','config')]:
            need(sha(paths(n)/path)==info[key],'Changed geography or dates')
def seal():
    validate()
    if not (DEV/'lock.json').exists():
        need(not (BASE/'held').exists() and not EVAL.exists(),'Test data already materialized')
    write(DEV/'lock.json',dict(revision=REV,hashes={str(p.relative_to(ROOT)):sha(p) for p in files()}))
    verify()
    print('Locked SHA256',sha(DEV/'lock.json'))
if __name__=='__main__':seal()
