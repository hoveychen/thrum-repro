"""Register the closed-eye photograph to the lash roots of the *posed* lid.

A face landmark overlaps a broad band of dark lashes. It does not say where
the lashes leave the skin. Trace that edge in the blink image, then attach
it to the corresponding closed mesh loop before baking the eyelid atlas.
All distances below are model millimetres, positive Y upwards.
"""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import ramp
from canthus import path
from orbital import RINGS
from palpebral import chart
from raster import sample


def lash_edge(study,photo,x,sign):
    upper,lower,_=RINGS[int(sign>0)]
    points=np.asarray(study['landmarks'])
    def curve(ids):
        a,b=points[ids].T
        ix=np.argsort(a*sign)
        return np.interp(x,a[ix]*sign,b[ix])
    prior=.65*curve(upper)+.35*curve(lower)
    M=np.asarray(study['matrix'])
    t=np.linspace(-2.6,2.6,81)
    y=prior[:,None]+t
    def lum(height):
        xy=np.stack((np.broadcast_to(x[:,None]*sign,y.shape),y+height),-1)
        return sample(photo,(xy-M[2])@np.linalg.inv(M[:2])).astype('f')@[.213,.715,.072]
    # The upper margin has brighter skin above it, dark shafts below it
    # and a persistent edge even where a single lash interrupts the gradient.
    gradient=(lum(.25)-lum(-.25))*.76+(lum(.70)-lum(-.46))*.35
    score=gaussian_filter1d(np.tanh(gradient/57.),.96,axis=0)
    idx=path(1.55*score-.105*t*t,t)
    confidence=score[np.arange(len(x)),idx].clip(0,1)
    estimate=prior+t[idx]
    return gaussian_filter1d(estimate,1.3),confidence


def align_closed(fit,center,closed,layer,up,merge):
    """Move both lid arcs together, preserving their common piecewise seam."""
    from raster import read
    if 'blink' not in fit.studies:return
    pose=fit.studies['blink']
    photo=read(fit.d/pose['source'])
    sign=int(np.sign(center[0]))
    x0=abs(center[0])*100.
    y0=(center[1]-fit.eye_y)*100.
    row=closed[6,up]
    ix=np.argsort(row[:,0])
    x=np.linspace(row[ix[0],0],row[ix[-1],0],129)
    target,confidence=lash_edge(pose,photo,x+x0,sign)
    diff=target-y0-np.interp(x,row[ix,0],row[ix,1])
    weight=ramp(.12,.67,confidence)*ramp(16.,10.,abs(x))
    correction=gaussian_filter1d(np.clip(diff,-1.12,1.66)*weight,4.27)*.833
    dy=np.interp(closed[:,:,0],x,correction)*ramp(21.,8.,layer)
    # Earlier compression leaves two sampling intervals at the ends of
    # the inferior arc. Evaluate the displacement on the upper polyline
    # and reuse its interpolated value on those extra contact samples.
    dy[0]=merge(dy[0,up,None])[:,0]
    closed[:,:,1]+=dy
    closed[:,:,2]+=.172*dy


class BlinkPlate:
    def __init__(self,fit,mesh,photo):
        self.M=np.array(fit.studies['blink']['matrix'])
        self.inv=np.linalg.inv(self.M[:2])
        self.origin=np.array([0,fit.eye_y])
        self.photo=photo
        self.blur=cv2.GaussianBlur(photo,(0,0),.43/np.linalg.norm(self.M[0]))
        self.curves={}
        self.report={}
        for center,_,ring in fit.eyes:
            sign=int(np.sign(center[0]))
            side='Left' if sign==1 else 'Right'
            roots=chart(mesh,ring,center,0)[6,:27]
            closed=mesh.v[roots]+mesh.shapes['eyeBlink'+side][roots]
            xx,yy=((closed[:,:2]-self.origin)*[sign*100.,100.]).T
            ix=np.argsort(xx)
            x=np.linspace(xx.min(),xx.max(),129)
            root=np.interp(x,xx[ix],yy[ix])
            edge,confidence=lash_edge(fit.studies['blink'],photo,x,sign)
            self.curves[sign]=(x,root,edge)
            take=confidence>.25
            self.report[side]=dict(support=round(float(take.mean()),3),
                shiftMm=round(float(np.median(abs(root[take]-edge[take]))) if take.any() else 0.,3))

    def project(self,posed):
        xy=(posed[:,:2]-self.origin)*100.
        q=xy.copy()
        lower=np.zeros(len(q))
        for sign,(x,root,edge) in self.curves.items():
            idx=np.flatnonzero((abs(xy[:,1])<20.)&(sign*xy[:,0]>x[0]-7.)&(sign*xy[:,0]<x[-1]+7.))
            if not len(idx):continue
            u=sign*xy[idx,0]
            seam=np.interp(u,x,root)
            delta=np.interp(u,x,edge)-seam
            vertical=xy[idx,1]-seam
            blend=ramp(x[0]-3.4,x[0]+1.5,u)*ramp(x[-1]+3.6,x[-1]-.5,u)
            q[idx,1]+=delta*ramp(11.5,1.8,abs(vertical))*blend
            lower[idx]=blend*ramp(.14,-.46,vertical)*ramp(-4.3,-1.47,vertical)
        pixels=(q-self.M[2])@self.inv
        rgb=sample(self.photo,pixels,cv2.INTER_CUBIC).astype('f')
        # Retain low-frequency occlusion in the lower lid while removing
        # individual downward-pointing strands supplied by the live geometry.
        mask=lower>.001
        if mask.any():
            base=sample(self.blur,pixels[mask]).astype('f')
            rgb[mask]+=(base-rgb[mask])*lower[mask,None]*.96
        return rgb

def pressure_arc(fit,mesh,key,shape,photo):
    """Fit the closed margin of a hard squeeze from its own observation.

    Move both parts of the contact line together. The lower arc has four
    extra segments. Matching each corresponding point in 3D keeps that
    piecewise-linear seal during interpolation into and out of a blink.
    """
    report={}
    for center,_,ring in fit.eyes:
        sign=int(np.sign(center[0]))
        side='Left' if sign==1 else 'Right'
        ids=chart(mesh,ring,center,0)
        if ids.shape[1]!=56:continue
        pos=shape[ids]
        up=np.arange(27)
        low=np.r_[0,np.arange(1,26)+2,30]
        x=pos[6,up,0]*sign
        y=pos[6,up,1]
        ix=np.argsort(x)
        sx=np.linspace(x.min(),x.max(),157)
        at=np.interp(sx,x[ix],y[ix])
        target,confidence=lash_edge(fit.studies[key],photo,sx,sign)
        use=(confidence>.33)&(abs(sx-abs(center[0])*100)<11.75)
        if not np.any(use):continue
        error=target-at
        pull=ramp(.21,.59,confidence)*np.clip(error,-1.7,1.7)
        offset=gaussian_filter1d(pull,5.4)
        rel=pos[:,:,0]*sign-abs(center[0])*100.
        shift=np.interp(pos[:,:,0]*sign,sx,offset)
        layer=np.arange(len(ids))[:,None]
        # Fade towards the ends of the slit and across the orbital bone.
        # Rotate slightly outwards as the margin rolls over the globe.
        dy=shift*ramp(15.6,10.7,abs(rel))*ramp(21.,6.,layer)*.94
        dy[0]=np.r_[dy[0,up],np.interp(np.arange(29,0,-1),low,dy[0,up])]
        delta=np.zeros_like(mesh.v)
        delta[ids,1]=dy*.01
        delta[ids,2]=dy*.00186
        mesh.shapes['__squeeze'+side]=delta
        after=target-np.interp(sx,x[ix],(y+dy[6,up])[ix])
        report[side]=dict(beforeMm=round(float(np.median(abs(error[use]))),4),
                          afterMm=round(float(np.median(abs(after[use]))),4),
                          movementMm=round(float(np.mean(dy[6,up])),4),
                          coverage=round(float(np.mean(use)),3))
    return report
