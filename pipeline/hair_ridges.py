"""Extract thin curved lines that escape the mass in a hair-only view.

Distances use millimetres. Keep the 2D observations separate from 3D fitting
so that a rejected match remains available for diagnosis.
"""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import unit,ramp
from raster import sample
from hair_orientation import gradients,line,blur


@dataclass
class Stroke:
    xy: np.ndarray
    support: np.ndarray
    clearance: np.ndarray
    length: float
    width: float

    @property
    def score(self):
        return self.length*(.16+np.mean(self.support)**.66)


def distance(mask,k):
    inside=mask.astype(np.uint8)
    return (cv2.distanceTransform(1-inside,cv2.DIST_L2,5)-
            cv2.distanceTransform(inside,cv2.DIST_L2,5))/k


def matte(rgb,k):
    """Estimate a normalized alpha and bulk silhouette on the white sheet."""
    val=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('f')
    white=np.percentile(val,97.)
    dark=val[val<white-46.]
    base=np.percentile(dark,32.) if len(dark) else 0.
    alpha=np.clip((white-val)/max(45.,white-base),0.,1.15).astype('f')
    smooth=blur(alpha,max(.85,1.66*k))
    solid=smooth>.474
    r=max(1,round(1.64*k))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
    solid=cv2.morphologyEx(solid.astype('uint8'),cv2.MORPH_OPEN,kernel)
    return alpha,distance(solid,k)


def analyze(alpha,sdf,k):
    """Contrast across the local unoriented tangent, including pale hairs."""
    field=gradients(alpha*230.,sdf>-4.,scales=(.65,1.43),noise=1.1)
    peak=blur(alpha,.58)
    d=line(field)
    normal=d[...,::-1]*[1,-1]
    y,x=np.nonzero((sdf>-3.)&(alpha>.012))
    xy=np.c_[x,y]
    ridge=np.zeros_like(alpha)
    if not len(xy):return ridge,field
    normal=normal[y,x]
    gain=np.zeros(len(xy),'f')
    for radius in (.53,1.17,2.38):
        off=normal*(k*radius)
        a=sample(peak,xy+off)
        b=sample(peak,xy-off)
        # One bright flank is an edge. Require both sides to fall off.
        energy=peak[y,x]-(.79*np.maximum(a,b)+.105*(a+b))
        gain=np.maximum(gain,energy/(1.+.18*radius))
    ridge[y,x]=gain*np.minimum(1.,np.linalg.norm(field[y,x],axis=1)*1.62)
    return ridge,field


def seeds(ridge,field,sdf,k):
    y,x=np.nonzero((sdf>1.16)&(ridge>.018))
    if not len(x):return np.empty((0,2))
    loc=np.c_[x,y]
    d=line(field[y,x])
    n=d[:,::-1]*[1,-1]
    # Subpixel nonmaximum suppression followed by one strong seed per cell.
    l=sample(ridge,loc-n*.92)
    r=sample(ridge,loc+n*.92)
    a=ridge[y,x]
    keep=(a>l)&(a>=r)
    loc=loc+.5*n*((r-l)/np.maximum(.001,2*a-l-r))[:,None]
    cell=np.floor(loc[keep]/(k*2.35)).astype(int)
    rank=np.argsort(-a[keep],kind='stable')
    _,unique=np.unique(cell[rank],axis=0,return_index=True)
    return loc[keep][rank[np.sort(unique)[:4000]]]


def march(start,heading,image,k):
    """Bidirectional ridge following with bounded curvature and short gaps.

    Run all seeds in parallel and look across the predicted tangent before
    accepting each step. Around crossings retain the incoming direction.
    """
    step=.76*k
    n=len(start)
    size=round(132./.76)
    trace=np.empty((n,size,2),'f')
    steps=np.zeros(n,int)
    gap=np.zeros(n,int)
    active=np.arange(n)
    offsets=np.linspace(-.71,.71,9)
    bias=np.exp(-.5*(offsets/.41)**2)
    h,w=image.shape[:2]
    p=start.copy()
    d=heading.copy()
    for j in range(size):
        if not len(active):break
        i=active
        u=d[i]
        prediction=p[i]+step*u
        across=u[:,::-1]*[1,-1]
        q=prediction[:,None]+across[:,None]*offsets[None,:,None]*k
        val=sample(image,q)
        tangent=line(val[:,:,1:3])
        dot=np.sum(tangent*u[:,None],axis=-1)
        weight=val[:,:,0]*np.maximum(.04,abs(dot)**3)*bias
        strength=weight.max(1)
        weight=weight**2
        wsum=weight.sum(1)
        off=weight@offsets/np.maximum(wsum,.00024)
        new=prediction+across*np.clip(off,-.38,.38)[:,None]*k
        axis=line(np.einsum('ij,ijk->ik',weight,val[:,:,1:3]))
        axis*=np.where(np.sum(axis*u,axis=1)<0,-1.,1.)[:,None]
        confid=ramp(.009,.058,strength)
        tangent=unit(new-p[i])
        d[i]=unit(.49*u+.31*tangent+.38*axis*confid[:,None])
        p[i]=new
        trace[i,j]=new
        steps[i]+=1
        gap[i]=np.where(strength>.010,0,gap[i]+1)
        valid=(gap[i]<=4)&(val[:,4,3]>-1.6)
        valid&=(new[:,0]>2.)&(new[:,0]<w-3)&(new[:,1]>2.)&(new[:,1]<h-3)
        if j>16:valid&=np.linalg.norm(new-start[i],axis=1)>2.*k
        active=i[valid]
    return trace,steps-np.maximum(0,gap-1)


def extract(alpha,sdf,k):
    """Trace in both directions. Require an attachment, reject duplicates."""
    ridge,field=analyze(alpha,sdf,k)
    origin=seeds(ridge,field,sdf,k)
    if not len(origin):return []
    image=np.dstack((ridge,field,sdf)).astype('f')
    directions=line(sample(field,origin))
    left,a=march(origin,-directions,image,k)
    right,b=march(origin,directions,image,k)
    idx=np.flatnonzero(a+b>=10)
    if not len(idx):return []
    curves=[np.concatenate((left[i,:a[i]][::-1],origin[i:i+1],right[i,:b[i]])) for i in idx]
    sizes=np.cumsum([len(x) for x in curves])
    xy=np.concatenate(curves)
    # Estimate optical width after subtracting the diffuse background
    # beneath each line. Keep wide solid locks out of the wisp pass.
    normal=unit(np.gradient(xy,axis=0))[:,::-1]*[1,-1]
    across=xy[:,None]+normal[:,None]*k*np.linspace(-1.6,1.6,13)[None,:,None]
    values=sample(alpha,across)
    width=np.maximum(0.,values[:,1:-1]-.5*(values[:,:1]+values[:,-1:])).sum(1)*(3.2/12.)
    detail=sample(image,xy)
    readings=np.split(np.c_[detail[:,0],detail[:,3],width],sizes[:-1])
    candidates=[]
    for p,r in zip(curves,readings):
        if r[-1,1]<r[0,1]:p,r=p[::-1],r[::-1]
        q,dist,w=r.T
        outside=dist>1.
        if (dist[0]>4.6 or dist.max()<2.4 or outside.sum()<8 or
            (q[outside]>.011).mean()<.61 or np.mean(q[outside])<.017):continue
        support=np.median(w[outside])
        if support<.012:continue
        length=.76*outside.sum()
        candidates.append(Stroke(p,q,dist,length,float(support)))
    # Greedy set cover in the image. Overlap at an attachment or crossing
    # is expected. Two seeds on the same line should not double its opacity.
    mask=np.zeros(alpha.shape,'uint8')
    results=[]
    for s in sorted(candidates,key=lambda x:-x.score):
        p=np.rint(s.xy).astype('i')
        q=p[s.clearance>1.]
        seen=mask[q[:,1],q[:,0]]>0
        if seen.mean()>.47 or (~seen).sum()<7:continue
        cv2.polylines(mask,[p],False,255,max(1,round(k*.64)))
        s.xy=gaussian_filter1d(s.xy,1.84,axis=0,mode='nearest')
        results.append(s)
    return results


def view_strokes(view):
    k=float(np.mean(view.scale))
    alpha,sdf=matte(view.color,k)
    return extract(alpha,sdf,k),sdf
