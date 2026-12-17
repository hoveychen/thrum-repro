"""Recover a feathered leading edge from the portrait at physical scale."""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import unit,ramp
from raster import sample
from hair_reconstruction import portrait,front,outline
from hair_orientation import image_field,line


def edge_observation(s):
    if not hasattr(s,'observed_edge'):
        s.observed_edge=observe(s)
    return s.observed_edge


def density_factor(s,p):
    """Reduce coverage at exposed skin, including the edges of a part."""
    data=edge_observation(s)
    if data is None:return 1.
    _,gap,confidence,extra=data[0](p)
    return 1.-confidence*.95*(1-ramp(-5.3,9.,gap-5.8*extra))


def observe(s):
    """Distinguish a visible forehead from hair hanging over the eyes."""
    im,mask,center,scale,_=portrait(s,s.source)
    if mask is None or s.photo.get('observedForehead',0)<15:return
    angles,outer,inside=outline(mask,center,scale,s.ipd)
    reach=(outer-inside>.19*s.ipd)&(inside>.64*s.ipd)&(inside<1.53*s.ipd)
    reach&=abs(angles)<1.32
    if reach.sum()<30:return
    # Regularize across a narrow wisp, preserving changes of slope at the part.
    inside=np.interp(angles,angles[reach],inside[reach])
    inside=gaussian_filter1d(inside,1.3)
    ray=np.stack((np.sin(angles),np.cos(angles)),axis=1)
    source=np.array([0.,.13*s.ipd])
    offsets=np.arange(-12.,19.,1.)
    xy=source+ray[:,None]*(inside[:,None]+offsets)[...,None]
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    patch=sample(cv2.GaussianBlur(gray,(0,0),scale*1.1),center+xy*[scale,-scale])
    skin=patch[:,:4].mean(1)
    # A light, translucent region (especially at a part) needs additional
    # separation between the leading fine hairs and the dense mass behind them.
    base=np.percentile(patch[:,18:],22,axis=1)
    light=np.clip((patch[:,14:21].mean(1)-base)/np.maximum(45.,skin-base),0.,1.)
    extra=gaussian_filter1d(ramp(.06,.48,light)*ramp(22.,71.,skin-base),2.)
    valid=gaussian_filter1d(reach.astype(float),4.)
    def measure(p):
        loc=front(p)-source
        angle=np.arctan2(loc[...,0],loc[...,1])
        radial=unit(loc)
        distance=np.linalg.norm(loc,axis=-1)-np.interp(angle,angles,inside)
        visible=np.interp(angle,angles,valid)*ramp(.19,.62,(p[...,2]-s.center[2])/s.ipd)
        return radial,distance,visible,np.interp(angle,angles,extra)
    # The direction at exposed skin is unstable. Read from a short
    # distance inside the observed mass using the original portrait.
    k=4.2/scale
    size=tuple(np.maximum(2,np.rint(np.array(mask.shape[::-1])*k)).astype(int))
    resized=cv2.resize(im,size,interpolation=cv2.INTER_AREA)
    solid=cv2.resize(mask.astype('f'),size,interpolation=cv2.INTER_LINEAR)
    field=image_field(resized[:,:,::-1],solid)
    def read(q):
        return sample(field,(center+q*[scale,-scale])*k)
    return measure,read


def fine_roots(s,roots,read,measurement,rng,count):
    """Lift short strokes from portrait space onto the actual head surface."""
    radial,distance,_,part=measurement(roots)
    n=len(roots)
    t=np.linspace(0,1,count)
    origin=front(roots)
    # Resolve the sign ambiguity using growth toward the observed hair
    # and a second sample of the same line inside the lock.
    start=origin+radial*np.maximum(0,4.-distance)[:,None]
    axis=read(start)
    d=line(axis)*[1.,-1.]
    d*=np.where(np.sum(d*radial,axis=1)>=0,1.,-1.)[:,None]
    trace=np.empty((n,count,3))
    trace[:,0]=roots
    scale=rng.uniform(.64,1.28,n)
    length=(26.+9.*part+11.*ramp(-4.,5.,distance))*scale
    delta=length[:,None]/(count-1)
    angle=rng.normal(.0,.28,n)
    arch=rng.uniform(.6,3.8,n)
    direction=unit(d+radial*(.51+part*.44)[:,None])
    for j in range(1,count):
        prev=trace[:,j-1]
        q=front(prev)+radial*np.maximum(0,4.-distance-length*t[j])[:,None]
        axis=read(q)
        d=line(axis)*[1.,-1.]
        d*=np.where(np.sum(d*direction,axis=1)>0,1.,-1.)[:,None]
        strength=np.linalg.norm(axis,axis=1)
        direction=unit(direction+.106*d*strength[:,None]+.007*radial)
        twist=angle*np.cos(4*t[j])
        xy=direction+twist[:,None]*direction[:,::-1]*[1,-1]
        normal=s.normal(prev)
        z=-np.sum(normal[:,:2]*xy,axis=1)/np.maximum(.28,normal[:,2])
        candidate=prev+unit(np.c_[xy,z])*delta
        surface=s.surface(unit((candidate-s.center)/s.axes))
        trace[:,j]=surface+s.normal(surface)*(arch*np.sin(t[j]*2.73))[:,None]
    return gaussian_filter1d(trace,.95,axis=1,mode='nearest')


def fit_forehead(s,paths,roots,thin,free,stats,rng):
    """Distribute bundles across a transition band while preserving every attachment."""
    observations=edge_observation(s)
    if observations is None:return
    measure,read=observations
    radial,dist,valid,extra=measure(paths)
    n,m,_=paths.shape
    arclength=np.cumsum(np.c_[np.zeros(n),np.linalg.norm(np.diff(paths,axis=1),axis=2)],axis=1)
    # A soft lower bound avoids piling displaced strands on the same line.
    # Deeper pigmented fibres appear first where the source is opaque.
    rank=rng.uniform(.0,1.,(n,1))
    depth=1.6+5.1*rank+extra*6.-1.8*thin[:,None]
    weight=ramp(-16.,-8.,dist)*valid*ramp(0,14,arclength)*(~free)[:,None]
    push=2.8*np.logaddexp(0.,(depth-dist)/2.8)
    shift=radial*(weight*push)[...,None]
    paths[:,:,:2]+=gaussian_filter1d(shift,1.46,axis=1,mode='nearest')
    _,d,w,extra=measure(roots)
    active=(w>.35)&(d<7.)&~free
    choose=active&(rng.random(n)<(.9*ramp(7.,-.5,d)+.12)*w)
    if choose.any():
        paths[choose]=fine_roots(s,roots[choose],read,measure,rng,m)
        thin[choose]=True
    stats['frontalTransition']=dict(leadingGuides=int(choose.sum()),nearEdge=int(active.sum()),
                                     displacedGuides=int((np.max(push*weight,axis=1)>1.).sum()))
