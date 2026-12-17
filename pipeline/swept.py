"""Locate self-contacts throughout piecewise-linear mesh motion."""
import ctypes
from functools import lru_cache
import numpy as np
from base import ROOT
from native_build import shared_object


@lru_cache(maxsize=2)
def _load(tree=False):
    path=shared_object(ROOT/'pipeline/swept.cpp',ROOT/'.cache/libswept.so',
                       ['-std=c++17','-O3','-shared','-fPIC','-pthread'],stdlib=True)
    lib=ctypes.CDLL(str(path))
    test=lib.swept_partition if tree else lib.swept_clearance
    test.argtypes=[ctypes.c_int]*4+[ctypes.c_double]+[ctypes.c_void_p]*4
    test.restype=None
    return test


def contacts(positions,faces,intervals,split=0,margin=0.,*,tree=False):
    """Return one boolean per interval and face. Skip shared vertices.

    With split > 0 compare triangles [:split] only against [split:].
    A positive margin additionally requires separation along a tested
    axis, in the same distance units as positions. It is conservative.
    tree indexes the first partition for dense queries from the second.
    """
    if not np.isfinite(margin) or margin<0:raise ValueError('Invalid collision margin')
    p=np.ascontiguousarray(positions,dtype=np.float64)
    if p.ndim!=3 or p.shape[-1]!=3 or not np.isfinite(p).all():
        raise ValueError('Expected finite frames by vertices by 3')
    def indices(a,cols,n):
        a=np.asarray(a)
        if (a.ndim!=2 or a.shape[1]!=cols or a.dtype.kind not in 'iu' or
                n>2**30 or len(a)>2**29 or (a.size and (a.min()<0 or a.max()>=n))):
            raise ValueError('Invalid motion or mesh indices')
        return np.ascontiguousarray(a,dtype=np.int32)
    t=indices(faces,3,p.shape[1])
    if not isinstance(split,(int,np.integer)) or split<0 or (split and split>=len(t)):
        raise ValueError('Invalid motion partition')
    if tree and not split:raise ValueError('Tree requires a motion partition')
    seg=indices(intervals,2,len(p))
    mask=np.zeros((len(seg),len(t)),dtype=bool)
    if mask.size:
        _load(tree)(p.shape[1],len(t),len(seg),int(split),margin,p.ctypes.data,seg.ctypes.data,t.ctypes.data,mask.ctypes.data)
    return mask
