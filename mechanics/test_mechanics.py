import unittest
import numpy as np
import pandas as pd
from .fields import basis,planes,gps,kelvin,outer,INPUT
from .common import read,merge,load,epoch,check
from .model import proposals

class Mechanics(unittest.TestCase):
    def test_enu(self):
        n,s=planes(np.array([0.,90.]),np.array([90.,45.]),np.array([0.,90.]))
        np.testing.assert_allclose(n[0],[1,0,0],atol=1e-12)
        np.testing.assert_allclose(s[0],[0,1,0],atol=1e-12)
        np.testing.assert_allclose(s[1],[0,2**-.5,2**-.5],atol=1e-12)
        np.testing.assert_allclose((n*s).sum(1),0,atol=1e-12)
    def test_rigid_motion(self):
        lat,lon=np.meshgrid([-1.,1.],np.linspace(-10,10,6))
        a,b=lat.ravel(),(lon.ravel()+360)%360
        rot=basis(a,b)
        vec=np.cross(np.array([30.,20.,50.]),rot[:,2])
        vel=(rot@vec[...,None])[...,0]
        g=pd.DataFrame(dict(lat=a,lon=b,sigma_e=1.,sigma_n=1.,east=vel[:,0],north=vel[:,1]))
        m=gps(g,basis([0],[0]))
        self.assertEqual(m.gps_ok.iloc[0],1)
        np.testing.assert_allclose(m.iloc[:,2:].values,0,atol=1e-10)
        g['east']+=lon.ravel()*2
        self.assertGreater(gps(g,basis([0],[0])).gps_shear.iloc[0],10.)
    def test_elasticity(self):
        n,s=planes(np.array([28.]),np.array([33.]),np.array([-15.]))
        moment=(outer(n,s)+outer(s,n))*1e18
        x=np.array([55000.,-32000.,14100.])
        sig=kelvin(x[None,:],moment)[0]
        np.testing.assert_allclose(kelvin(2*x[None,:],moment)[0],sig/8)
        np.testing.assert_allclose(kelvin(-x[None,:],-moment)[0],-sig)
        def green(v):
            r=np.linalg.norm(v)
            return (2*np.eye(3)/r+np.outer(v,v)/r**3)/(12*np.pi)
        d=np.eye(3)*5
        def displacement(v):
            return -sum((green(v+h)-green(v-h))@m/10 for h,m in zip(d,moment[0].T))
        grad=np.stack([(displacement(x+h)-displacement(x-h))/10 for h in d],axis=1)
        calc=grad+grad.T+np.trace(grad)*np.eye(3)
        np.testing.assert_allclose(sig,calc,rtol=2e-6,atol=.002)
    def test_eligibility(self):
        f=merge(load('train.csv'),read('development_fields.csv'))
        self.assertEqual(f.id.nunique(),4037)
        self.assertEqual(f.loc[f.ms_time<epoch(2015),'grid_ok'].sum(),0)
        np.testing.assert_allclose(f.fm_ok,f.fm_normal+f.fm_thrust+f.fm_strike)
        self.assertTrue((abs(f.stress_signed)<=f.stress_abs+1e-10).all())
        a=read('development_availability.csv')
        self.assertEqual(a[['hanagan_points','pamir_points','daily_stations']].sum().sum(),0)
    def test_guard(self):
        x=pd.DataFrame(columns=INPUT+['y'])
        with self.assertRaises(ValueError): proposals(x,[],x,[])

if __name__=='__main__': unittest.main()
