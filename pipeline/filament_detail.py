"""Preserve resolved pale filaments on a minified, obliquely viewed cheek.

Apply a line detector to the registered UV *before* generating mip levels.
Only a bright narrow response with darker neighbours on both sides and
support along the same axis can contribute. No procedural strokes.
"""
import cv2
import numpy as np
from base import ramp
from bake import blur
from raster import read


def oriented(signal,scale):
    """Sample a bright ridge at several orientations over a constant length."""
    strongest=np.zeros_like(signal)
    for t in np.arange(8)*np.pi/8:
        x,y=np.cos(t),np.sin(t)
        A=np.array([-3.0,-1.6,0.,1.6,3.])*scale
        W=np.array([.119,.235,.292,.235,.119])
        # Linear interpolation of a steered filter avoids a directional
        # preference for the axes or the diagonals of the texture.
        def line(off):
            u,v=A*x-y*off*scale,A*y+x*off*scale
            r=int(np.ceil(5*scale))+1
            q=np.zeros((r*2+1,r*2+1),'f')
            i,j=np.floor([u,v]).astype(int)
            for a in range(2):
                for b in range(2):
                    np.add.at(q,(r+j+b,r+i+a),W*(1.-abs(u-i-a))*(1.-abs(v-j-b)))
            return cv2.filter2D(signal,-1,q)
        along=line(0.)
        outside=np.maximum(line(-2.41),line(2.41))
        match=np.minimum(along-.16*outside,.64*(along-outside))
        strongest=np.maximum(strongest,match)
    return strongest


def resolve(fit,skin,valid):
    from follicles import support
    strength=support(fit)
    if strength<.001:return
    guide=read(fit.d/'scan/whiskers.png')[:,:,0].astype('f')/255.
    zone=guide*valid
    h,w=zone.shape
    scale=w/3072.
    # An additional macro photograph supplies the central upper and lower
    # lip. Keep that strip and the corners outside this oblique band.
    lateral=abs((np.arange(w,dtype='f')+.5)/w-.5)
    zone*=ramp(.052,.126,lateral)*ramp(.231,.184,lateral)
    if zone.max()<.05:return
    yy,xx=np.where(zone>.001)
    roi=np.s_[max(0,yy.min()-32):yy.max()+33,max(0,xx.min()-32):xx.max()+33]
    gate=zone[roi]*strength
    tone=skin[roi]
    L=cv2.cvtColor(tone,cv2.COLOR_RGB2GRAY)
    soft=blur(L,2.53*scale)
    high=L-soft
    ridge=oriented(high,scale)
    core=ramp(5.3,25.,ridge)
    energy=blur(np.maximum(0.,ridge-5.),10.*scale)
    active=gate*ramp(.168,1.52,energy)
    # A narrow highlight may be considerably smaller than one screen
    # pixel. Give its antialiased footprint a cooler neutral shoulder.
    positive=core*np.maximum(0.,high+3.)
    positive=np.clip(positive+.57*blur(positive,.69*scale),0.,72.)
    contrast=(positive*1.72+np.minimum(high,0.)*.83)*active
    centre=blur(contrast,13.7*scale)
    change=contrast-centre-.036*soft*active
    tint=np.maximum(0.,change)
    color=change[:,:,None]+tint[:,:,None]*[-.183,.112,.265]-active[:,:,None]*[6.1,1.85,.59]
    return roi,color,change


def preserve(fit,skin,valid):
    result=resolve(fit,skin,valid)
    if result is None:return
    roi,color,_=result
    # The static PBR albedo should read in the side cameras as well.
    skin[roi]+=.209*color


def pack(fit,atlas,folder):
    """Reuse the red channel beyond the extent of the brow field.

    Seal the boundary to neutral grey. There is still just one four-zone
    wrinkle sampler. Legacy builds have no second row in the pose atlas.
    """
    from follicles import support
    n=len(atlas)
    y=int(np.ceil(n*.58))
    atlas[y:,:,0]=128
    if support(fit)<.001 or not (folder/'skin.jpg').exists():return
    skin=read(folder/'skin.jpg').astype('f')
    valid=read(fit.d/'scan/valid.png')[:,:,0]>128
    result=resolve(fit,skin,valid)
    if result is None:return
    roi,_,detail=result
    patch=np.zeros(valid.shape,'f')
    patch[roi]=detail
    resampled=cv2.resize(patch,(n,n),interpolation=cv2.INTER_AREA)
    weight=ramp(.584,.601,(np.arange(y,n)[:,None]+.5)/n)
    atlas[y:,:,0]=np.clip(np.rint(128+1.53*weight*resampled[y:]),2,254).astype('B')


