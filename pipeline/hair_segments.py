"""Finite segment tests against the actual exported surface, in millimetres."""
import ctypes as ct
from functools import lru_cache
import hashlib
from pathlib import Path
from weakref import finalize

import numpy as np
from base import ROOT
from native_build import shared_object


@lru_cache(maxsize=1)
def _load():
    src=Path(__file__).with_suffix('.cpp')
    key=hashlib.sha256(src.with_name('projector.cpp').read_bytes()+src.read_bytes()).hexdigest()[:14]
    output=ROOT/'.cache'/('libhair-'+key+'.so')
    flags=['-std=c++17','-O3','-shared','-pthread','-fPIC']
    lib=ct.CDLL(str(shared_object(src,output,flags,stdlib=True)))
    ptr=ct.c_void_p
    lib.prepare.argtypes=[ct.c_int,ptr,ptr]
    lib.prepare.restype=ptr
    lib.release.argtypes=[ptr]
    lib.release.restype=None
    lib.hair_hits.argtypes=[ptr,ct.c_int,ptr,ptr,ct.c_float,ptr,ptr]
    lib.hair_hits.restype=None
    lib.hair_curves.argtypes=[ptr,ct.c_int,ct.c_int,ptr,ct.c_float,ptr,ptr]
    lib.hair_curves.restype=None
    lib.hair_curve_motion.argtypes=[ptr,ct.c_int,ct.c_int,ptr,ptr,ptr,ptr]
    lib.hair_curve_motion.restype=None
    lib.hair_sweep.argtypes=[ptr,ct.c_int,ptr,ptr,ptr,ptr,ptr]
    lib.hair_sweep.restype=None
    lib.hair_pose.argtypes=[ptr,ct.c_int,ct.c_int]+[ptr]*9
    lib.hair_pose.restype=None
    return lib


class Surface:
    def __init__(self,v,tri):
        v=np.ascontiguousarray(v,'f')
        tri=np.ascontiguousarray(tri,'i')
        if (v.ndim!=2 or v.shape[1]!=3 or tri.ndim!=2 or tri.shape[1]!=3 or
            not tri.size or tri.min()<0 or tri.max()>=len(v) or not np.isfinite(v).all()):
            raise ValueError('Invalid collision mesh')
        lib=_load()
        self.ptr=lib.prepare(len(tri),v.ctypes.data,tri.ctypes.data)
        self.cleanup=finalize(self,lib.release,self.ptr)

    def test(self,a,b,skip=0.):
        """Return first triangle (-1 for clear) and fractional distance along each segment."""
        a=np.ascontiguousarray(a,'f')
        b=np.ascontiguousarray(b,'f')
        if (a.shape!=b.shape or a.ndim<1 or a.shape[-1]!=3 or skip<0 or
            not np.isfinite(a).all() or not np.isfinite(b).all()):
            raise ValueError('Invalid segment coordinates')
        hits=np.empty(a.shape[:-1],'i')
        fractions=np.empty(hits.shape,'f')
        _load().hair_hits(self.ptr,hits.size,a.ctypes.data,b.ctypes.data,skip,
                          hits.ctypes.data,fractions.ctypes.data)
        return hits,fractions

    def trace(self,p,root_skip=.01):
        """Ignore only the first ten microns where the fibre touches its root triangle."""
        return self.trace_diagonal(p,p,root_skip)

    def curves(self,p,root_skip=.01):
        """Return first triangle and parameter per uniform Catmull-Rom span.

        The curve uses extrapolated endpoints. Only the first span can
        ignore contact within root_skip millimetres of the attachment.
        """
        p=np.ascontiguousarray(p,'f')
        if (p.ndim!=3 or p.shape[-1]!=3 or p.shape[1]<2 or p.size//3>2**31-1 or
                not np.isfinite(p).all() or not np.isfinite(root_skip) or root_skip<0):
            raise ValueError('Invalid cubic strand coordinates')
        hits=np.empty((len(p),p.shape[1]-1),'i')
        time=np.empty(hits.shape,'f')
        _load().hair_curves(self.ptr,len(p),p.shape[1],p.ctypes.data,root_skip,
                            hits.ctypes.data,time.ctypes.data)
        return hits,time

    def curve_motion(self,p,amplitude,wind):
        """Bound each moving cubic. Apply the result to all four contributing controls."""
        p=np.ascontiguousarray(p,'f')
        amplitude=np.ascontiguousarray(amplitude,'f')
        wind=np.ascontiguousarray(wind,'f')
        if (p.ndim!=3 or p.shape[-1]!=3 or p.shape[1]<2 or p.size//3>2**31-1 or
                amplitude.shape!=p.shape[:2] or wind.shape!=(3,) or np.any(amplitude<0) or
                not all(np.isfinite(a).all() for a in (p,amplitude,wind))):
            raise ValueError('Invalid cubic strand motion')
        safe=np.empty((len(p),p.shape[1]-1),'f')
        _load().hair_curve_motion(self.ptr,len(p),p.shape[1],p.ctypes.data,
                                  amplitude.ctypes.data,wind.ctypes.data,safe.ctypes.data)
        return safe

    def trace_diagonal(self,p,q,root_skip=.01):
        hits=self.test(p[:,:-1],q[:,1:])[0]
        if root_skip and len(p):
            hits[:,0]=self.test(p[:,0],q[:,1],root_skip)[0]
        return hits

    def sweep(self,a,b,da,db=None):
        """Bound each moving segment. The optional fourth corner distinguishes triangles."""
        coords=[np.ascontiguousarray(v,'f') for v in ([a,b,da] if db is None else [a,b,da,db])]
        shape=coords[0].shape
        if (not shape or shape[-1]!=3 or
                any(v.shape!=shape or not np.isfinite(v).all() for v in coords)):
            raise ValueError('Invalid swept segment geometry')
        out=np.empty(shape[:-1],'f')
        args=[x.ctypes.data for x in coords]
        if db is None:args.append(None)
        _load().hair_sweep(self.ptr,out.size,*args,out.ctypes.data)
        return out


class PosedStrands:
    """Reusable native buffers for the three wind bases and moving face links."""
    def __init__(self,tri,points,links,wave,wind):
        self.tri=np.ascontiguousarray(tri,'i')
        self.points=np.ascontiguousarray(points,'f')
        self.links=np.ascontiguousarray(links,'H')
        self.wave=np.ascontiguousarray(wave,'f')
        self.wind=np.ascontiguousarray(wind,'f')
        p=self.points
        if (p.ndim!=3 or not p.size or p.shape[1]<2 or p.shape[2]!=3 or p.size>2**30 or
                self.tri.ndim!=2 or self.tri.shape[1]!=3 or not self.tri.size or self.tri.min()<0 or
                self.links.shape!=(*p.shape[:2],4) or self.links[:,:,0].max()>=len(self.tri) or
                self.wave.shape!=p.shape or self.wind.shape!=(3,) or
                not all(np.isfinite(a).all() for a in (p,self.wave,self.wind))):
            raise ValueError('Invalid strand animation data')
        self.vertices=int(self.tri.max())+1

    def trace(self,surface,offset,drive):
        delta=np.ascontiguousarray(offset,'f')
        load=np.ascontiguousarray(drive,'f')
        if (delta.ndim!=2 or delta.shape[1]!=3 or len(delta)<self.vertices or
                load.shape!=(3,) or not np.isfinite(delta).all() or not np.isfinite(load).all()):
            raise ValueError('Invalid strand pose')
        hits=np.empty(len(self.points),'i')
        roots=np.empty((len(hits),3),'f')
        arrays=(self.points,self.links,self.tri,delta,self.wave,self.wind,load,hits,roots)
        _load().hair_pose(surface.ptr,*self.points.shape[:2],*(x.ctypes.data for x in arrays))
        return hits,roots


def subdivide(p,n):
    """Uniform Catmull-Rom with extrapolated endpoints, as used by the Blender groom."""
    if n==1:return p
    prev=np.concatenate((2*p[:,:1]-p[:,1:2],p[:,:-2]),axis=1)
    after=np.concatenate((p[:,2:],2*p[:,-1:]-p[:,-2:-1]),axis=1)
    a=p[:,:-1]
    b=p[:,1:]
    out=np.empty((len(p),a.shape[1]*n+1,3),'f')
    for j in range(n):
        t=j/n
        out[:,j:-1:n]=a+.5*t*((b-prev)+t*((2*prev-5*a+4*b-after)+t*(-prev+3*a-3*b+after)))
    out[:,-1]=p[:,-1]
    return out


def lift_tangents(s,p,indices):
    """Keep Catmull-Rom launch tangents on the outer side of the root plane.

    Near-tangent skin motion can reverse the initial derivative even if a
    linear test at quarter steps sees no intersection. Limit just the normal
    component of point 1. Preserve the follicle, comb direction and length
    of the free portion of the lock.
    """
    from base import unit
    a,b,c=s.v[s.tri[indices]].transpose(1,0,2)
    normal=unit(np.cross(b-a,c-a))
    origin=p[:,0]
    d=p[:,1]-origin
    # A rise of 6% leaves about 3.4 degrees at the skin. Account for
    # the curvature of an extrapolated Catmull-Rom endpoint as well.
    rise=np.sum(normal*d,axis=1)
    need=.06*np.linalg.norm(d,axis=1)
    curvature=np.sum(normal*(p[:,2]-origin-2*d),axis=1)
    # The first span divided by t is d - .5*t*(1-t)*(p2-2*p1+p0).
    # The maximum inward bend is at t=.5. Lifting p1 also reduces it.
    amount=need+.125*np.maximum(0.,curvature)-rise
    ids=np.flatnonzero(amount>0)
    if len(ids):
        fixed=p[ids]
        fixed[:,1]+=normal[ids]*amount[ids,None]
        resolve(s,fixed)
        p[ids]=fixed
    return len(ids)


def resolve(s,p,sub=4):
    """Repair chords and interpolated curve segments. Pin the first point exactly."""
    if not hasattr(s,'collider'):return
    from scipy.ndimage import gaussian_filter1d
    from base import unit,ramp
    ids=np.arange(len(p))
    for attempt in range(10):
        q=p[ids]
        hit=s.collider.trace(subdivide(q,sub))
        bad=(hit>=0).reshape(len(q),-1,sub).any(-1)
        if sub>1:
            bad|=s.collider.trace(q)>=0
            if not bad.any():bad|=s.collider.curves(q)[0]>=0
        if not bad.any():return
        active=bad.any(1)
        ids=ids[active]
        q=q[active]
        seg=bad[active]
        move=np.zeros(q.shape[:2],bool)
        move[:,1:]|=seg
        move[:,1:-1]|=seg[:,1:]
        # Permit a pinna to bulge beyond the radial chart. At the nape, the
        # exit direction is near horizontal and follows the neck.
        center=q[move]
        normal=center-s.center
        normal[:,1]*=ramp(-96,-47,center[:,1])
        front,back,top,radius=s.ears.at(center[:,0])
        side=((abs(center[:,0])>radius-24)&(center[:,2]>back-8)&
              (center[:,2]<front+8)&(center[:,1]<top+9)&(center[:,1]>top-70))
        normal[side,1:]*=.12
        normal=unit(normal)
        inside,f=s.collider.test(center+normal*42,center)
        d=np.where(inside>=0,(1.-f)*42,0)+.56+.36*attempt
        push=np.zeros_like(q)
        push[move]=normal*d[:,None]
        blend=gaussian_filter1d(push,.72,axis=1,mode='nearest')
        push[~move]=blend[~move]
        push[:,0]=0
        p[ids]+=push
    raise ValueError(f'Could not clear {len(ids)} curve paths on the fitted head')
