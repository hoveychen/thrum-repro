"""Calibrate skin on the orbital rim without copying the eye or its shadow.

A pore, a vessel and a shaded lid fold can all be dark in a photograph.
Estimate how much contrast the posed surface already produces under the
capture light before transferring additional pigment or expression relief.
Use a little more than the native pitch of a 2K full-head portrait.
"""
import numpy as np
import cv2
from base import unit,ramp,normals
from raster import read,sample,interp,raster
from orbital import X
from orbital_landmarks import pigment
from light_response import illuminate,display,LUMA,capture

PITCH=8.
WIDTH,HEIGHT=1088,448
ORIGIN=np.float32([WIDTH/2-.5,22.*PITCH-.5])


def pixels(v):
    return v[:,:2]*np.float32([PITCH,-PITCH])+ORIGIN


def smooth(a,s):
    return cv2.GaussianBlur(a.astype('f'),(0,0),PITCH*s,borderType=cv2.BORDER_REPLICATE)


def supported(a,mask,s):
    mass=smooth(mask,s)
    out=smooth(a*mask[:,:,None],s)
    if out.ndim==2:out=out[:,:,None]
    return out/np.maximum(.0005,mass[:,:,None]),mass


def skin_zone(fit,key,points):
    """Contact, skin around the rims and skin toward the cheek, in model mm."""
    x,y,z=points.T
    u=abs(x)-fit.cfg.get('pupilSpanMm',62.5)*.5
    upper,lower=np.zeros(len(y)),np.zeros(len(y))
    for side,which in [('Left',x>0),('Right',x<=0)]:
        curves=fit.eyeTraces.get((key,side),fit.eyeTraces['neutral',side])[0]
        upper[which],lower[which]=[np.interp(u[which],X,v) for v in curves]
    dist=np.maximum(y-upper,lower-y)
    end=ramp(11.9,16.3,abs(u))
    gate=ramp(.72,2.1,dist)
    gate+=end*(1.-gate)
    gate*=ramp(12.,20.,abs(x))*ramp(62.,51.,abs(x))*ramp(-43.,-20.,z)
    gate*=ramp(-28.,-16.,y)*ramp(15.,8.7,y)
    return gate.astype('f')


def frame(fit,key,shape,tri,chart,normal,tangent,signs,skin,slope,orm):
    """Evaluate the same posed positions, normal frame and physical camera as the bake."""
    study=fit.studies[key]
    M=np.asarray(study['matrix']).T*np.float32([[PITCH],[-PITCH]])
    M[:,2]+=ORIGIN
    ref=cv2.warpAffine(read(fit.d/study['source']),M,(WIDTH,HEIGHT),flags=cv2.INTER_CUBIC)
    idx,bar,z=raster(np.c_[pixels(shape),shape[:,2]],tri,WIDTH,HEIGHT)
    use=idx>=0
    def prop(v):
        return interp(v.astype('f'),tri,idx[use],bar[use])
    p=prop(shape)
    coords=prop(chart)
    def maps(a):return sample(a,coords*np.array(a.shape[:2][::-1])-.5).astype('f')
    ns=unit(prop(normal))
    t=prop(tangent)
    t=unit(t-ns*(ns*t).sum(1,keepdims=True))
    bit=-np.cross(ns,t)*prop(signs[:,None])
    material=maps(orm)
    d=maps(slope)
    nd=unit(ns*d[:,2:]+.84*(t*d[:,:1]+bit*d[:,1:2]))
    dye=maps(skin)
    diffuse,spec=illuminate(ns,nd,dye,material[:,1]/255.,side=capture(fit)['side'])
    seen=display(diffuse+spec)
    deriv=((display(diffuse*1.14+spec)-seen)@LUMA)/np.maximum(.5,.061*(dye@LUMA))
    influence=skin_zone(fit,key,p)
    influence*=ramp(.16,.56,ns[:,2])*ramp(.0,.63,1.-pigment(fit,key,p))
    influence*=ramp(15.,52.,ref[use]@LUMA)*ramp(250.,222.,ref[use]@LUMA)
    def projected(v):
        image=np.zeros((*idx.shape,*v.shape[1:]),'f')
        image[use]=v
        return image
    return ref.astype('f'),projected(seen),projected(deriv),projected(influence),z


def residual(photo,seen,derivative,support):
    # Reject broad, one-sided gradients. Preserve the signed local difference
    # at the lid fold and let pressure move it away from its resting UV.
    error=photo-seen
    lum=error@LUMA
    light=np.clip(lum/np.clip(derivative,.65,1.43),-60.,51.)
    chroma=np.clip(error-lum[:,:,None],-28.,27.)
    delta=light[:,:,None]+chroma
    fine,m=supported(delta,support,.184)
    small,_=supported(delta,support,.83)
    mid,_=supported(delta,support,2.65)
    broad,both=supported(delta,support,4.85)
    paired=.5*(broad+broad[:,::-1])
    paired*=ramp(.08,.51,np.minimum(both,both[:,::-1]))[:,:,None]
    local=.90*(fine-small)+.95*(small-mid)+.68*(mid-broad)
    # Large shifts due to an unusually bright or shadowed side cannot
    # override what both sides of the face agree on.
    offset=local+np.clip(paired,-19.,21.)*.72
    return np.clip(offset,-37.,34.)*(support*ramp(.09,.5,m))[:,:,None]


def balance(fit,mesh,albedo,normal,orm,angular=None,confidence=None):
    """Transfer local signed material error once on the neutral UV, pre-export."""
    if not getattr(fit,'eyeTraces',None):return
    p,uv,ns,t,signs,tri,_=mesh.frame()
    p=(p-[0.,fit.eye_y,fit.eye_z])*100.
    chart=np.c_[uv[:,0],1.-uv[:,1]]
    photo,seen,slope,gate,z=frame(fit,'neutral',p,tri,chart,ns,t,signs,albedo,normal,orm)
    delta=residual(photo,seen,slope,gate)
    N=len(albedo)
    xyz=np.c_[chart*N-.5,np.ones(len(p))]
    keep=(abs(p[:,0])<69.)&(p[:,1]<25.)&(p[:,1]>-38.)&(p[:,2]>-51.)
    faces=tri[keep[tri].any(1)]
    if not len(faces):return
    lo=np.floor(xyz[faces,:2].min((0,1))).astype(int).clip(0,N)
    hi=np.ceil(xyz[faces,:2].max((0,1))).astype(int).clip(0,N)
    idx,bar,_=raster(xyz-[*lo,0],faces,*(hi-lo+1))
    yy,xx=np.where(idx>=0)
    pts=interp(p,faces,idx[yy,xx],bar[yy,xx])
    xy=pixels(pts)
    vis=ramp(1.48,.27,sample(z,xy)-pts[:,2])*ramp(-44.,-23.,pts[:,2])
    gain=sample(delta,xy,cv2.INTER_CUBIC)*vis[:,None]
    iy=yy+lo[1];ix=xx+lo[0]
    albedo[iy,ix]=np.clip(albedo[iy,ix]+gain,1.,255.)
    if angular is None or confidence is None:return
    # Reuse the same surface coordinates for the independent view check.
    from socket_glare import recover
    roi=np.s_[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
    support=np.zeros_like(idx,'f')
    direction=unit(interp(ns,faces,idx[yy,xx],bar[yy,xx]))
    gate=skin_zone(fit,'neutral',pts)*ramp(.04,.44,direction[:,2])
    support[yy,xx]=gate*ramp(.15,.55,np.min(confidence[iy,ix],axis=1))
    correction,_=recover(albedo[roi],angular[roi],support,N/3072.)
    albedo[roi]+=correction



class Motion:
    """Residual pressure once the cheek has reached its measured expression."""
    def __init__(self,mesh,out):
        self.skin=read(out/'skin.jpg')
        self.orm=read(out/'orm.png')
        self.slope=read(out/'normal.jpg').astype('f')/127.5-1.
        _,uv,_,self.t,self.signs,self.tri,_=mesh.frame()
        self.chart=np.c_[uv[:,0],1.-uv[:,1]]

    def measure(self,fit,key,shape,point):
        n=normals(shape,self.tri)
        photo,seen,slope,gate,z=frame(fit,key,shape,self.tri,self.chart,n,self.t,self.signs,
                                       self.skin,self.slope,self.orm)
        # Log-domain cancellation gives a positive signal on a fold that
        # relaxes in the new pose, even if it is dark in the resting skin.
        lum=photo@LUMA
        base=seen@LUMA
        error=np.log((lum+27.)/(base+27.))[:,:,None]
        fine,_=supported(error,gate,.214)
        narrow,_=supported(error,gate,.73)
        indent,_=supported(error,gate,2.4)
        broad,_=supported(error,gate,5.25)
        delta=(.91*(fine-narrow)+.92*(narrow-indent)+.53*(indent-broad))[:,:,0]
        # Response of the estimated BRDF to log irradiance. Values near
        # zero indicate either a specular core or an unreliable silhouette.
        strength=np.clip(.88*(base+27.)/np.maximum(base*slope,27.),.65,1.6)
        profile=np.dstack([np.clip(delta*strength,-.34,.26),gate]).astype('f')
        xy=pixels(point)
        value,confidence=sample(profile,xy).T
        x,y,d=point.T
        confidence*=ramp(1.71,.19,sample(z,xy)-d)
        confidence*=ramp(-24.,-13.,y)*ramp(8.,-.6,y)*ramp(14.,21.,abs(x))
        return value,confidence

