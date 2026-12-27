import numpy as np
import pandas as pd
from .data import context,DAY,epoch,eligibility
from .controls import fit
from .forward import Q
from .evaluate import disjoint
from .search import proposal

def test_strict_context():
    times=np.array([-731,-730,-60,-30,-1,0,1])*DAY
    events=pd.DataFrame(dict(t=times,lat=0.,lon=[0.,0.,0.,2.,5.,0.,0.],mag=[8.,4.,3.,4.5,5.,7.,8.]))
    seed=pd.DataFrame([dict(ms_time=0,lat=0.,lon=0.)])
    z=context(events,seed)
    pd.testing.assert_frame_equal(z,context(events.iloc[:-2],seed))
    assert z.local3[0]==2 and z.local4[0]==1 and z.local30d[0]==0
    assert z.wide45[0]==1 and z.wide30d[0]==1 and z.netall30d[0]==2
    assert z.netall5[0]==1 and z.netall6[0]==0 and z.netall3[0]==4

def test_boundary_and_first():
    f=pd.DataFrame(dict(mag=[3.95,4.94,5.95],n4=[0,1,0],n5=[0,1,0],n6=[0,0,0]))
    assert eligibility(f).tolist()==[[False,True,True],[False,False,True],[False,False,False]]
    f=pd.DataFrame(dict(ms_time=[0,9*DAY],t1=[9*DAY,18*DAY],lat=1.,lon=2.,radius=10.))
    assert list(disjoint(f,f.iloc[:1]))==[False,True]

def test_calibration_no_batch_effect():
    x=pd.DataFrame(dict(net=np.arange(80)%8,q4=.10,q5=.01,q6=.001))
    y=np.zeros((80,3))
    y[::5,0]=1
    a=fit(x,y,x,Q,False)
    b=fit(x,y,x.iloc[[4,2]],Q,False)
    assert np.allclose(a[[4,2]],b) and np.all(a[:,:-1]>=a[:,1:])
