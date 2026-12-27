import json

import numpy as np
import pandas as pd
import pytest
from . import audit,alaska
from training_week import study
from training_week.catalog import DAY,CUT,LAST

R=dict(start=1_600_000_000_000,end=1_600_000_000_000+7*DAY,reg_lat=0,reg_lon=180,
       radius=10,min_depth=-5,max_depth=700,aliases=['a','alias'])


def test_arithmetic():
    audit.audit()


@pytest.mark.parametrize('field,value,expected',[
    (0,R['start']-1,False),(0,R['end'],False),(0,R['end']-1,True),
    (1,.11,False),(2,-179.99,True),(3,-5,True),(3,700,True),(3,701,False),
    (4,3.94999,False),(4,3.95,True),(5,{'new','alias'},False)])
def test_thresholds(field,value,expected):
    entry=[R['start'],0,180,1,4,{'new'}]
    entry[field]=value
    assert bool(alaska.hit(R,entry))==expected


@pytest.mark.parametrize('fault',['immature','short','duplicate','no_mainshock'])
def test_invalid(fault):
    clock=R['end']+28*DAY
    row=(alaska.AK,R['start'],0,180,1,4,{alaska.AK},'earthquake')
    rows=[] if fault=='no_mainshock' else [row,row] if fault=='duplicate' else [row]
    with pytest.raises(ValueError):
        alaska.verify(R,rows,clock-int(fault=='immature'),R['start']+int(fault=='short'),R['end'])


def test_frozen_training_proposals():
    # Keep the original, hash-locked study.verify() intact for exact replay.
    # NumPy's vector math can round differently across CPU instruction sets.
    plan = study.OUT / 'plan.json'
    assert study.digest(plan) == '8b7d193a650bc27d0b2e1982eca6146cb76ae29dc75de168117a5852876e7b39'
    for name, expected in json.loads(plan.read_bytes())['hashes'].items():
        assert study.digest(study.HERE.parent / name) == expected, name
    x = study.inputs()
    saved = pd.read_csv(study.OUT / 'proposals.csv', float_precision='round_trip')
    assert saved.id.equals(x.id)
    np.testing.assert_allclose(study.matrix(x).values, saved[study.NAMES].values,
                               atol=8 * np.finfo(float).eps, rtol=0, equal_nan=False, strict=True)


def test_training_boundary():
    x=study.inputs()
    z=study.matrix(x).values
    tr=x.split.isin(study.YEARS)
    v=x.split=='validation'
    assert x.t1[tr].max()+28*DAY<=CUT<=x.t0[v].min()
    assert x.t1[v].max()<=LAST
    assert set(x.id[tr]).isdisjoint(x.id[v])
    assert not {'id','y4','split','USGS','lat','lon'}.intersection(study.FIELDS)
    with pytest.raises(ValueError):
        study.choose(z,x.split.values,np.zeros(len(x)))


def test_two_year_guard():
    x=np.full((12,len(study.NAMES)),.5)
    y=np.arange(12)%2
    year=np.repeat(study.YEARS,6)
    x[:6,1]=.1+.8*y[:6]
    assert study.choose(x,year,y)[0][0]==1
    x[6,1]=.1
    assert study.choose(x,year,y)[0][0]==1
    x[6:,1]=.1+.8*y[6:]
    weights,_=study.choose(x,year,y)
    assert weights[1]>0 and weights[0]>=.125 and sum(weights)==1
