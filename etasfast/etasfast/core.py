"""ctypes bindings to libetasfast.so (built from csrc/etasfast.c on first import)."""
import ctypes
import os
import subprocess

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(os.path.dirname(_HERE), "csrc", "etasfast.c")
_LIB = os.path.join(_HERE, "libetasfast.so")


_HOT = os.path.join(os.path.dirname(_HERE), "csrc", "hot.c")


def _build():
    """Compile the C library (gcc with OpenMP; build.sh: pair loops vectorized, the rest strict IEEE)."""
    subprocess.run(["sh", os.path.join(os.path.dirname(_HERE), "build.sh")], check=True)


if not os.path.exists(_LIB) or os.path.getmtime(_LIB) < max(os.path.getmtime(_SRC), os.path.getmtime(_HOT)):
    _build()

lib = ctypes.CDLL(_LIB)
_d = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_i64 = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
_i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
_dnull = ctypes.c_void_p
ci, cd = ctypes.c_int, ctypes.c_double

lib.upper_gamma_ext.restype = cd
lib.upper_gamma_ext.argtypes = [cd, cd]
lib.ef_time_integral.restype = cd
lib.ef_time_integral.argtypes = [cd] * 5
lib.ef_time_integral_vec.argtypes = [ci, cd, cd, cd, _d, _d, _d]
lib.ef_build_pairs.argtypes = [ci, ci, _i64, _d, _d, _d, ci, _i64, _d, _d, cd, _i64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
lib.ef_estep.restype = cd
lib.ef_estep.argtypes = [ci, _i64, _i32, _d, _d, _d, _d, _i32, ci, _d, _d, ci, cd, cd, cd, ctypes.c_void_p, cd, _d,
                         _d, _d, _d, _d, _d, _d, _d, ctypes.POINTER(cd)]
lib.ef_pair_sums.argtypes = [ci, _i64, _d, _d, _d, _d, cd, cd, cd, _d]
# hot calls take raw pointers (ints from ndarray.ctypes.data): the callers keep every array contiguous
# float64/int and alive, and this skips ctypes' per-argument type checks (~2 us each)
_vp = ctypes.c_void_p
lib.hot_pair_sums.argtypes = [ci, _vp, _vp, _vp, _vp, _vp, cd, cd, cd, _vp]
lib.ef_estep_fast.restype = cd
lib.ef_estep_fast.argtypes = [ci, _vp, _vp, _vp, _vp, _vp, _vp, _vp, ci, _vp, _vp, ci, cd, cd, cd, _vp, cd, _vp,
                              _vp, _vp, _vp, _vp, _vp, _vp, _vp, _vp, _vp, _vp, ci, _vp, _vp]
lib.ef_rest.argtypes = [_vp, ci, _vp, _vp, cd, ci, _vp, _vp, ci, _vp, _vp, cd, cd, cd, _vp, _vp, _vp]
lib.hot_moments.argtypes = [ci, _vp, _vp, _vp, _vp, _vp, cd, cd, cd, _vp, _vp]
lib.ef_mstep.restype = cd
lib.ef_mstep.argtypes = [ci, _vp, _vp, _vp, _vp, _vp, _vp, cd, ci, _vp, _vp, ci, _vp, _vp, cd, cd, cd,
                         _vp, cd, _vp, _vp, _vp, _vp, _vp, _vp, _vp]
KM = 10   # moments per source in the series maximization step (csrc: KM)


def P(a):
    """Raw data pointer of a contiguous array."""
    return a.ctypes.data


def C(x, dtype=np.float64):
    """Contiguous array of the given dtype."""
    return np.ascontiguousarray(x, dtype=dtype)


def time_integral(c, omega, tau, start, end):
    """Integral of e^(-t/tau) (t+c)^(-1-omega) from start to end (end = inf allowed), vectorized."""
    start = np.atleast_1d(np.asarray(start, dtype=float))
    end = np.broadcast_to(np.asarray(end, dtype=float), start.shape)
    end = np.where(np.isinf(end), -1.0, end)
    out = np.empty(start.shape)
    lib.ef_time_integral_vec(start.size, c, omega, tau, C(start.ravel()), C(end.ravel()), out.ravel())
    return out
