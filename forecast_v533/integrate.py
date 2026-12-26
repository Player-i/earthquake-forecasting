"""Paired integration rules for CENC cells, including narrow co-located triggers."""
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import shapely


@lru_cache(maxsize=1)
def _kernel():
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp)/"cells.so"
        subprocess.run(["gcc","-O3","-fno-math-errno","-fopenmp","-fPIC","-shared",
                        str(Path(__file__).with_name("cells.c")),"-o",str(so),"-lm"],check=True)
        fn = ctypes.CDLL(str(so)).integrate
    vector = np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags="C_CONTIGUOUS")
    fn.argtypes = [ctypes.c_int]*2+[vector]*9+[ctypes.c_double]*4+[vector]*4
    fn.restype = None
    return fn


def china_cells(base,t,la,lo):
    if max(np.abs(a-a.round(2)).max() for a in (la,lo,base.la,base.lo)) > 1e-10:
        raise ValueError("off-grid CENC observation")
    boxes = shapely.box(la-.005,lo-.005,la+.005,lo+.005)
    if not shapely.covers(base.dat["poly"],boxes).all():
        raise ValueError("CENC cell requires clipping")
    if len(t)!=len(la) or len(t)!=len(lo) or any(len(x)!=len(base.t) for x in
            (base.la,base.lo,base.D,base.A)) or (np.diff(base.t)<0).any():
        raise ValueError("invalid shape or time order")
    x,w = np.zeros((2,17,16))
    for k in (1,2,3,4,6,7,10,11,16):
        x[k,:k],w[k,:k] = np.polynomial.legendre.leggauss(k)
    out = np.empty((2,len(t)))
    v = [t,np.radians(la),np.radians(lo),base.t,np.radians(base.la),np.radians(base.lo),
         np.cos(np.radians(base.la)),base.A,base.D]
    _kernel()(len(t),len(base.t),*(np.ascontiguousarray(a,float) for a in v),
              base.c,base.omega,base.tau,base.rho,x.ravel(),w.ravel(),out[0],out[1])
    h = np.radians(.005)
    return out,4*6378.1**2*h*np.sin(h)*np.cos(np.radians(la))
