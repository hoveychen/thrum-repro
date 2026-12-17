"""Preserve curvature if the portrait and yaw cameras disagree on height.

A front silhouette fixes the top point. Many different sagittal curves
produce that point, including an artificial plateau. Use the shape of the
two side views relative to their own apex. The cameras themselves stay
fixed, including for the final error report.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import ramp
from chin_pad import sagittal
from multifit import Surface,N
from raster import raster


def support(line,step=1.):
    """Length of the central arc within two millimetres of its summit."""
    summit=int(line.argmax())
    low=line<=line[summit]-2.
    a=np.flatnonzero(low[:summit])
    b=np.flatnonzero(low[summit+1:])
    if not len(a) or not len(b):return None
    return (summit+b[0]-a[-1])*step


def profile(fit,cam,s,x):
    if not cam.use or cam.mask is None or abs(cam.r[0,2])<.995:return
    base=cam.project(np.array([[0.,fit.eye_y,fit.eye_z]]))[0,:2]
    z=(np.arange(N)-base[0])/(-cam.r[0,2]*cam.px)
    i=np.argsort(z)
    model=raster(cam.project(s.v),s.tri,N)[0]>=0
    pair=[]
    for mask in (cam.mask,model):
        if not mask.any() or mask[:4].any():return
        height=(base[1]-mask.argmax(0))/cam.px
        height[~mask.any(0)]=-99
        pair.append(np.interp(x,z[i],height[i]))
    return np.asarray(pair)


def refine(fit,views):
    if any(key not in views for key in ('west','east')):return {}
    s=Surface(fit)
    step=.45
    x=np.arange(-45.,231.,step)
    lines=[profile(fit,views[k],s,x) for k in ('west','east')]
    if any(item is None for item in lines):return {}
    lines=gaussian_filter1d(np.asarray(lines),3./step,axis=2)
    ref,cur=lines.mean(0)
    width=support(ref,step)
    span=support(cur,step)
    if not width or not span or not 19.<width<83.:return {}
    bias=ref.max()-cur.max()
    stats=dict(accepted=False,referenceSpanMm=width,beforeSpanMm=span,heightOffsetMm=bias)
    if span<1.24*width or abs(bias)>9.:return stats
    center=np.average(x,weights=ramp(ref.max()-1.6,ref.max(),ref))
    region=abs(x-center)<width
    if np.mean(abs(lines[0,0,region]-lines[1,0,region]))>2.65:return stats
    # Fit a vertical field in the original cage *through* subdivision. A
    # change based on raw control heights alone gets averaged away here.
    xx,y,z=((s.base-[0,fit.eye_y,fit.eye_z])*100.).T
    peak=cur.max()
    wide=np.clip(width,35.,54.)
    gate=ramp(peak-36.,peak-12.,y)*ramp(wide,wide*.16,abs(xx))
    idx=np.flatnonzero(gate>.001)
    if len(idx)<6:return stats
    nodes=np.arange(-42.,183.,18.)
    B=np.zeros((len(z),len(nodes)))
    B[idx]=np.exp(-.5*((-z[idx,None]-nodes[None,:])/14.)**2)
    B[idx]*=gate[idx,None]/B[idx].sum(1,keepdims=True)
    b=s.stencil@B
    xyz=((s.v-[0,fit.eye_y,fit.eye_z])*100.)[:,[0,2,1]]
    band=np.clip(1.16*width,37.,59.)
    sel=abs(x-center)<band+19.
    goal=ref[sel]-bias+np.clip(bias*.52,-2.16,2.16)
    t=s.edges[(xyz[s.edges,2]>peak-56.).all(1)]
    if not len(t):return stats
    current,i,j,w=sagittal(xyz,t,-x[sel])
    valid=(w>=0.)&(w<=1.)
    weight=ramp(band+14.,band-18.,abs(x[sel]-center))*valid*ramp(peak-30.,peak-12.,current)
    if weight.sum()<16:return stats
    A=((1-w[:,None])*b[i]+w[:,None]*b[j])*np.sqrt(weight[:,None])
    target=(goal-current)*np.sqrt(weight)
    I=np.eye(len(nodes))
    D=np.diff(I,n=2,axis=0)
    g=np.linalg.solve(.18*I+.075*D.T@D+A.T@A,A.T@target)
    delta=np.clip(.94*(B@g),-5.,5.)
    trial=xyz.copy()
    trial[:,2]+=s.stencil@delta
    proposed=sagittal(trial,t,-x[sel])[0]
    after=support(proposed,step)
    p,q=s.faces.ravel(),np.roll(s.faces,1,1).ravel()
    length=np.linalg.norm(s.base[p]-s.base[q],axis=1)*100
    safe=np.all(abs(delta[p]-delta[q])<=.29*length+1.e-6)
    if (safe and after and abs(after-width)+.5<abs(span-width)
            and np.sum(weight*abs(proposed-goal))<np.sum(weight*abs(current-goal))):
        fit.v[s.ids,1]+=delta*.01
        stats.update(accepted=True,afterSpanMm=after,peakOffsetMm=np.max(abs(delta)))
    return stats
