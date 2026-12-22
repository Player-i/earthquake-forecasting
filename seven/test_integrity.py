"""Synthetic falsification checks for temporal, target and integration boundaries."""
import numpy as np
import pandas as pd
import pytest
from . import geo
from .design import Base,matrix,design
from .partition import recover
from .io import write
from stockman.panel import RECT,snap

def synthetic(last):
    fields=dict(t=np.array([1.,1.1,1.8,2.,2.,2.4])[:last],
                m=np.array([2.6,3.3,4.4,6.8,2.7,5.1])[:last],
                la=np.array([34.1,34.2,34.3,34.4,34.5,34.6])[:last],
                lo=np.full(last,-117.2),mc=2.5,area=geo.area(RECT),poly_xy=RECT)
    par=dict(log10_mu=-6.,log10_k0=-2.,a=1.5,omega=.1,gamma=1.,rho=.6,
             log10_c=-2.,log10_tau=3.,log10_d=-.5)
    return Base(fields,params=par,m_ref=2.45)

def test_query_does_not_depend_on_equal_time_or_suffix():
    full,past=synthetic(6),synthetic(3)
    q=np.array([[2.,34.4,-117.2],[1.95,34.21,-117.34]])
    pd.testing.assert_frame_equal(matrix(full,q),matrix(past,q))
    np.testing.assert_allclose(geo.cells(full,*q.T),geo.cells(past,*q.T))
    np.testing.assert_allclose(full.expected_region([1.8,2]),past.expected_region([1.8,2]))
    np.testing.assert_array_equal(full.sample(1.8,2.,20,np.random.default_rng(43),12),
                                  past.sample(1.8,2.,20,np.random.default_rng(43),12))

def test_accounting():
    b=synthetic(6)
    ids,q,cell,mass,mat=design(b,np.array([1.,1.7,2.2,4.,9.]),1.)
    assert ids.tolist()==[1,2,3,5]
    np.testing.assert_allclose(cell,geo.cells(b,q[:,0],snap(q[:,1]),snap(q[:,2])),rtol=1e-9)
    assert mass[-1]>0
    for k in [3,4]:
        X,I=mat[k]
        # Suppress the auxiliary column to recover the full uncalibrated rate.
        a=np.ones(X.shape[1]);a[1]=0
        np.testing.assert_allclose(X@a,cell[b.m[ids]>=k],rtol=1e-9)
        np.testing.assert_allclose(I@a,mass,rtol=1e-9)
    np.testing.assert_allclose(b.expected_region([1.,9.]).sum(),mass.sum())

@pytest.mark.parametrize('n',['SCEDC_20','WHITE_06','SaltonSea_10','SanJac_10','ComCat_25'])
def test_dejitter_prefix(n):
    xy=np.array([[-117.4,34.3],[-117.2,34.4],[-117.4,34.3]])
    raw=xy.copy()
    raw[[0,2]]+=np.random.RandomState(42).uniform(-.0025,.0025,(2,2))
    frame=pd.DataFrame(raw,columns=['longitude','latitude'])
    np.testing.assert_allclose(recover(frame.iloc[:2],n),xy[:2],atol=1e-12)
    np.testing.assert_allclose(recover(frame,n),xy,atol=1e-12)

def test_write_once(tmp_path):
    path=tmp_path/'immutable'
    write(path,b'definition')
    write(path,b'definition')
    with pytest.raises(ValueError):write(path,b'new settings')
