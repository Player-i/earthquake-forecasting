"""Adversarial checks of the data boundary and the selection rule."""
from pathlib import Path
import numpy as np
import pytest
from . import search as s
from .cohort import load, DAY, stamp
from .evaluate import original


def test_blinded_proposals_and_clocks():
    train=load('train.csv')
    assert set(train.year)=={2014,2015,2016,2022,2023}
    assert not {'id','year','t0','cat_end','lon','lat','USGS','y4','y'}&set(s.FIELDS)
    for yr in s.YEARS:
        fit,val=s.fold(train,yr)
        assert fit.t1.max()+28*DAY<=stamp(f'{yr}-01-01')<=val.cat_end.min()
        m=train.t1+28*DAY>stamp(f'{yr}-01-01')
        altered=train.copy()
        altered.loc[m,'y']=1-altered.loc[m,'y']
        f2,v2=s.fold(altered,yr)
        a=s.matrix(fit,val.head(5))
        b=s.matrix(f2,v2.head(5))
        np.testing.assert_array_equal(a,b)


def test_historical_inputs():
    x=original()
    assert len(x)==47 and x.has_day1.sum()==22
    assert x.loc[x.has_day1==0,['d1_3','d1_4']].eq(0).all().all()
    for key,val in [('n4',1e9),('d1_3',-1),('n3',0),('learned',np.nan)]:
        with pytest.raises(ValueError):
            s.check_features(x.assign(**{key:val}))


def test_trim_and_years():
    n=80
    years=np.repeat(s.YEARS,n//4)
    y=np.arange(n)%2
    z=np.full((n,len(s.NAMES)),.5)
    z[0,1]=.02
    z[:40,2]=np.where(y[:40],.9,.1)
    w,_=s.choose(z,y,years)
    assert w[0]==1
    z[:,3]=np.where(y,.9,.1)
    w,_=s.choose(z,y,years)
    assert w[3]>.1 and w[0]>=.125 and w.sum()==pytest.approx(1)


def test_validation_guard():
    x=load('train.csv')
    with pytest.raises(ValueError):
        s.matrix(x.assign(year=2025),x.head())
    with pytest.raises(ValueError):
        s.matrix(x.assign(t1=stamp('2025-01-01')),x.head())
    with pytest.raises(ValueError):
        s.choose(np.zeros((4,13)),np.array([0,1,0,1]),np.array([2015,2016,2022,2025]))


def test_standalone_predictions_and_missing_history():
    x=original()
    a=s.forecast(x)
    b=s.forecast(x.assign(has_day1=0,d1_3=0,d1_4=0))
    np.testing.assert_allclose(a[x.has_day1==0],b[x.has_day1==0],rtol=0,atol=1e-13)
    for i in [0,9,22,35,46]:
        np.testing.assert_allclose(a[i],s.forecast(x.iloc[[i]])[0],rtol=0,atol=1e-11)


def test_export_matches_every_forecast():
    from .portable import predict, PARAMS
    import json
    assert PARAMS==json.loads((s.OUT/'coefficients.json').read_text())
    for data,answer in [(load('test.csv'),load('validation.csv')),(original(),load('issued.csv')),
                        (load('train.csv'),None)]:
        if answer is not None:
            assert data.id.equals(answer.id)
            expected=answer.candidate.values
            np.testing.assert_array_equal(expected,answer.no_first_day)
        else:
            expected=s.forecast(data)
        actual=[predict(**r) for r in data[['learned','n3','n4','mag','age','start']].to_dict('records')]
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-12)
    for k,v in dict(learned=np.nan,n3=0,n4=5,n4_fractional=.5,mag=3.9,age=2.1,start=2.).items():
        opts=dict(learned=.4,n3=4,n4=1,mag=5.2,age=2.,start=2.01)
        opts[k.split('_')[0]]=v
        with pytest.raises(ValueError):
            predict(**opts)
