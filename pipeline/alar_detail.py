"""Recover the sub-millimetre texture of the alar wing and upper lip.

Use the same frontal projection and signed wall depth as the aperture fit.
Keep photographic shading out of the passage and out of the texture filters.
"""
import numpy as np
import cv2
from base import unit,ramp
from bake import blur
from raster import read,raster,sample

def pore_plate(fit):
    """Separate the visible nose from the dark cavity before band filtering."""
    from nasal import RIM,pair
    import nostril_fit as nf
    source=read(fit.d/'front.png')
    px=fit.scale/100.
    mid=fit.pixels(fit.v[[7086]])[0]
    origin=np.maximum(np.int32([fit.center[0]-44.*px,mid[1]-32.*px]),0)
    x,y=origin
    photo=source[y:y+round(64*px),x:x+round(88*px)]
    if min(photo.shape[:2])<4:return
    visible=np.ones(photo.shape[:2],'f')
    for s in (-1,1):
        p=fit.v[pair(RIM,s)].mean(axis=0)
        centre=fit.pixels(p[None])[0]-origin
        A=np.c_[np.eye(2)*(nf.RATE/px),nf.CENTRE-centre*nf.RATE/px]
        patch=cv2.warpAffine(photo,A,(nf.WIDTH,nf.HEIGHT),flags=cv2.INTER_CUBIC)
        result=nf.aperture(patch)
        if result is None:continue
        region,_=result
        mask=cv2.warpAffine(region.astype('f'),cv2.invertAffineTransform(A),photo.shape[1::-1])
        visible*=ramp(.32,.016,mask)
    return origin,bands(photo,visible,px)

def bands(photo,visible,px):
    """Band-pass in image space before stretching the field onto the mesh."""
    visible=visible.astype('f')
    rgb=photo.astype('f')
    L=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    # Reject a broad dark aperture even when no compact component is
    # available. Isolated hairs retain support from their neighbours.
    low=blur(L,2.4*px)
    visible*=ramp(.32,.57,blur(L,.24*px)/np.maximum(28,low))
    mean=lambda a,r:blur(a*visible,r*px)/np.maximum(.025,blur(visible,r*px))
    smooth=mean(L,.22)
    mid=mean(L,.79)
    base=mean(L,2.38)
    fine=L-smooth
    middle=smooth-mid
    tone=np.clip(mid-base,-26,20)
    gain=np.clip((base+17.)/(mid+17.),.9,1.22)
    # Attenuate a wide flash or shadow running along the rim, but
    # retain granularity where the capture resolves individual fibres.
    activity=blur(abs(fine),px*.74)
    texture=ramp(.96,4.76,activity)
    high=np.clip(gain*((1.98+.43*texture)*fine+(.50+.93*texture)*middle),-58.,76.)
    gate=ramp(.44,.974,blur(visible,.71*px))*visible
    return np.stack([high,tone,base,gate],2)

def restore(fit,v,tri,p,norm,box,ok,d,dist,skin,normal):
    """Recover pigment and slopes on the visible exterior of the alar rim."""
    n=len(skin)
    wing=fit.v[7086]
    side=abs(p[:,0])/max(.077,abs(wing[0]))
    h=p[:,1]-wing[1]
    region=ramp(.18,.48,side)*ramp(2.15,1.24,side)
    region*=ramp(-.168,-.086,h)*ramp(.181,.064,h)
    region=np.maximum(region,ramp(7.5,1.8,dist))
    # Articulation can reveal the lower alar rim. Use only visible
    # texels from the neutral, and fade to tissue inside the nostril.
    active=region>.001
    g=region[active]
    if not active.any():return
    patches=pore_plate(fit)
    if patches is None:return
    origin,plate=patches
    xy=fit.pixels(p[active])-origin
    _,_,z=raster(np.c_[fit.pixels(v)-origin,v[:,2]],tri,*plate.shape[1::-1])
    offset=sample(z,xy)-p[active,2]
    g*=ramp(.19,.73,norm[active,2])*ramp(.019,.003,offset)
    hi,mid,base,gate=sample(plate,xy).T
    g*=gate
    slots=np.zeros_like(ok)
    slots[ok]=active
    patch=skin[box]
    L=cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY)
    # Estimate the old spectrum without leaking the interior colour
    # onto the outer surface or creating a halo at the depth edge.
    outer=np.zeros_like(L)
    outer[ok]=ramp(.245,.061,d)
    avg=lambda k:blur(L*outer,k*n/3072.)/np.maximum(.05,blur(outer,k*n/3072.))
    mean=avg(5.1)
    low=avg(18.3)
    g*=ramp(.19,.035,d[active])
    idetail=(L-mean)[slots]
    # Retain low-energy falloff toward the sill and alar crease. Match
    # local tone to its own neighbourhood to exclude the side of the key.
    cavity=ramp(4.2,.35,dist[active])*ramp(.25,-.48,norm[active,1])
    wide=np.clip((base-low[slots])*.36,-15.,3.)
    new=hi-idetail+.16*(mid-(mean-low)[slots])+cavity*(wide-5.)
    patch[slots]+=g[:,None]*np.clip(new,-57.,71.)[:,None]
    # Convert the change in microrelief into the same OpenGL tangents.
    band=np.zeros_like(L)
    band[slots]=g*(hi-idetail)
    band-=blur(band,2.1*n/3072.)
    N=normal[box]
    for i in [0,1]:
        gradient=cv2.Sobel(band,cv2.CV_32F,1-i,i,ksize=3)/8.
        N[:,:,i][slots]-=.0082*np.clip(gradient[slots],-12,12)
    N[slots]=unit(N[slots])
