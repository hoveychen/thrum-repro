"""Keep unsupported material out of the continuous neck colour field.

A camera strip used to bridge occluded surfaces is not registered to
individual hairs. Sample those from the fitted scan or the calibrated
growth observations. The same camera can still supply nearby bare skin.
"""
import cv2
import numpy as np
from base import ramp
from bake import blur
from beard_signal import texture,PITCH
from throat_detail import LUMA
from raster import sample

# These are the physical half-widths of the existing cylindrical maps.
# Use the identical map and derivative during projection and grain recovery.
WIDTH=dict(west=.437,east=.437,face=.18,back=.516)


def ordinate(zone,key,offset):
    return zone['focus']+zone['span']*np.tanh(offset/WIDTH[key])


def vertical_support(zone,key,rows):
    """Source millimetres per surface millimetre in the vertical direction."""
    reach=zone['span']/WIDTH[key]/zone['scale']
    relative=(rows-zone['focus'])/zone['span']
    # Use the same sampling limits as the calibrated flow test.
    return ramp(.14,.61,reach*(1.-relative**2))


def fringe(strength):
    """Include isolated ends up to the edge of a resolved patch."""
    r=int(np.ceil(2.*PITCH))
    area=cv2.dilate(strength,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1)))
    return ramp(.03,.33,blur(area,1.6*PITCH))


def conflict(photo,valid,ppm,uv,base):
    """Find visible hair in front of skin on a different physical surface.

    The semantic mask can include a beard hanging below the chin. Sample
    the actual photograph rather than applying a fixed cutoff in height.
    A shadow without ridges or matching stubble on the aligned surface
    needs no correction. Suppress both contrast and borrowed slope.
    """
    if not len(uv):return np.zeros(0,'f')
    low=np.maximum(0,np.floor(uv.min(0)-12*ppm).astype(int))
    high=np.ceil(uv.max(0)+12*ppm).astype(int)
    window=np.s_[low[1]:high[1],low[0]:high[0]]
    crop=photo[window]
    h,w=crop.shape[:2]
    size=tuple(np.maximum(1,np.rint([w*PITCH/ppm,h*PITCH/ppm])).astype(int))
    p=cv2.resize(crop,size,interpolation=cv2.INTER_AREA)
    mask=cv2.resize(valid[window].astype('B'),size,interpolation=cv2.INTER_NEAREST)>0
    if not mask.any():return np.zeros(len(uv),'f')
    light=p@LUMA
    ref=float(np.median(light[mask]))
    data=texture(p,mask,mask,ref,floor=.48)
    if not data['components']:return np.zeros(len(uv),'f')
    xy=(uv+.5-low)*size/[w,h]-.5
    fibres=sample(fringe(data['weight']),xy)
    local=sample(blur(light,1.3*PITCH),xy)
    ratio=(local+12.)/(base@LUMA+12.)
    # Estimate the exposure shift on unaffected locations. If nearly
    # all of the neck is covered we cannot estimate an offset.
    clear=fibres==0.
    gain=np.median(ratio[clear]) if clear.sum()>=len(uv)*.1 else 1.
    ratio=ratio/max(.01,gain)
    return fibres*ramp(.86,.5,np.minimum(ratio,1./ratio))


def unsuitable(photo,tone,ppm):
    """Measure disagreement with skin in the colour-corrected neck plate."""
    h,w=photo.shape[:2]
    p=cv2.resize(photo,(max(1,round(w*PITCH/ppm)),max(1,round(h*PITCH/ppm))),
                 interpolation=cv2.INTER_AREA)
    rgb=blur(p.astype('f'),1.2*PITCH)
    tone=np.float32(tone)
    shade=(rgb@LUMA)/max(1.,tone@LUMA)
    chroma=np.linalg.norm(rgb-tone*shade[...,None],axis=-1)
    # After light removal allow an exposure offset, as for the native
    # shirt test. Also reject repeated bright and dark filament ridges.
    # An entire strip can be covered in hair so it cannot set its own
    # reference for bare skin. Use the detector's minimum noise floor.
    light=np.abs((rgb-tone)@LUMA)
    miss=np.maximum(ramp(14.,34.,chroma),ramp(30.,69.,light))
    data=texture(p,np.ones(shade.shape,bool),miss<.01,tone@LUMA,floor=.48)
    loose=np.maximum(miss,data['weight'])
    if not loose.any():return np.zeros((h,w),'f')
    # Include the fringe around each patch. Stray hairs outside a dense
    # bundle have no dominant direction and should not become a neck band.
    return cv2.resize(fringe(loose),(w,h))


class Collar:
    def __init__(self):
        self.grain=None
        self.span=0.

    def plate(self,photo,zone,tone,posterior=False,*,key=None):
        """Fourth channel records recovered pixels separately from colour."""
        h,w=photo.shape[:2]
        rgba=np.dstack((photo,np.zeros((h,w),'B')))
        if zone['missing']:return rgba
        ppm=zone['scale']*w*.01
        # Include the entire footprint of the cylindrical sampling chart
        # and a margin for the direction and neighbourhood operations.
        x=float(zone['mid'])
        a=max(0,int(w*(x-zone['scale']*.62)))
        b=min(w,int(w*(x+zone['scale']*.62)))
        t=max(0,int(h*(zone['focus']-zone['span']-.17*zone['scale'])))
        region=np.s_[t:,a:b]
        patch=photo[region]
        mask=unsuitable(patch,tone,ppm)
        rgb=patch.astype('f')
        if posterior:
            # Stay within the observed nape. Keep only the high band of
            # the largest uninterrupted patch, with its real texel pitch.
            good=mask==0.
            good[[0,-1]]=False
            good[:,[0,-1]]=False
            distance=cv2.distanceTransform(good.astype('B'),cv2.DIST_L2,5)
            y,x=np.unravel_index(distance.argmax(),distance.shape)
            radius=int(.68*distance[y,x])
            if radius>6*ppm:
                luma=rgb@LUMA
                grain=luma-blur(luma,.47*ppm)
                self.grain=grain[y-radius:y+radius,x-radius:x+radius].copy()
                self.span=len(self.grain)/ppm
        if mask.any():
            # Normalised convolution from trusted neighbours. When none of
            # the plate is usable, continue the measured skin colour.
            good=(1-mask)[...,None]
            low=blur(rgb*good,4*ppm)
            reach=blur(good[:,:,0],4*ppm)[:,:,None].clip(0,1)
            filled=(low+tone*.20)/(reach+.20)
            rgb=rgb*good+mask[...,None]*filled
        if key and self.grain is not None:
            # Near a cropped neckline one row of otherwise valid skin
            # covers many millimetres of throat. The pigment can survive
            # downsampling. Replace its high band at the true pitch.
            seen=vertical_support(zone,key,(np.arange(t,h)+.5)/h)[:,None]
            rgb+=(blur(rgb.astype('f'),.47*ppm)-rgb)*(1.-seen[:,:,None])
            mask=1.-seen*(1.-mask)
        rgba[region][:,:,:3]=np.rint(rgb).clip(0,255).astype('B')
        rgba[region][:,:,3]=np.rint(mask*255.).astype('B')
        return rgba

    def colour(self,rgba,p,n):
        """Sample the measured microtexture in tangent planes at true scale.

        Projecting a neck ring onto a horizontal surface would stretch
        it to a line. Use the same physical sample on both UV islands.
        """
        rgb=rgba[:,:3].copy()
        if self.grain is None:return rgb
        i=np.flatnonzero(rgba[:,3]>0.)
        if not len(i):return rgb
        q=p[i]*100./self.span
        weight=n[i]**4
        weight/=np.maximum(1.e-6,np.sqrt((weight**2).sum(1)))[:,None]
        fine=np.zeros(len(i),'f')
        for k,axes in enumerate(((2,1),(0,2),(0,1))):
            uv=np.abs((q[:,axes]+k*.5)%2.-1.)
            fine+=sample(self.grain,uv*len(self.grain)-.5)*weight[:,k]
        rgb[i]+=fine.clip(-12.,12.)[:,None]*(rgba[i,3:]/255.)
        return rgb
