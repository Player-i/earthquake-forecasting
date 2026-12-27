from globalbench.catalog import ROOT,OUT as OLD,check,sha,load,DAY,epoch
from globalbench.search import loss,pins
from pathlib import Path
import json
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=ROOT/'results/mechanics'
OUT.mkdir(parents=True,exist_ok=True)

def save(name,value):
    data=(value.to_csv(index=False) if isinstance(value,pd.DataFrame) else json.dumps(value,indent=2,allow_nan=False)+'\n').encode()
    p=OUT/name
    if not p.exists():
        with p.open('xb') as f: f.write(data)
    check(p.read_bytes()==data,'Refuse to replace '+str(p))

def read(name):
    return pd.read_csv(OUT/name,float_precision='round_trip')

def verify(name):
    a=json.loads((OUT/name).read_bytes())
    for s,h in a['hashes'].items():
        check(sha(ROOT/s)==h,'Invalid checksum '+s)
    return a

def weights():
    verify('plan.json')
    return verify('weights.json')['weights']

def merge(a,b):
    x=a.merge(b,on='id',how='left',validate='one_to_one')
    check(x.id.tolist()==a.id.tolist() and not x.isna().any().any(),'Alignment')
    return x
