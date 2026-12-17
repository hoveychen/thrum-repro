"""Expression-specific, signed crease heights at the moving lower lid.

Compute the smile and laugh at their own deformed positions. The pigment
change is measured relative to adjacent skin and the same UV in neutral.
This keeps broad portrait lighting and fixed folds out of the relief.
"""
import numpy as np
import cv2
from base import ramp
from raster import read,sample,interp


def band(fit,key):
    record=fit.studies[key]
    M=np.asarray(record['matrix'])
    nfile=fit.d/'performance'/(key+'-normal.png') if key!='neutral' else fit.d/'normal.png'
    file=fit.d/record['source']
    rgb=read(file)
    lum=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('f')
    px=1./np.linalg.norm(M[0])
    def low(image,w):return cv2.GaussianBlur(image,(0,0),px*w)
    # A trough runs along the crease while shorter frequencies belong to
    # the epidermis. Use both photometric contrast and the local divergence.
    log=np.log(33.+lum)
    shade=low(log,.28)-low(log,2.1)
    if nfile.is_file():
        n=low(read(nfile).astype('f')/127.5-1.,.32)
        nx,ny,nz=n.transpose(2,0,1)
        # Camera X is red-inverted. Row directions are downwards.
        divergence=-(np.gradient(nx,axis=1)+np.gradient(ny,axis=0))*px
        relative=np.clip(divergence-low(divergence,1.9),-.75,.66)
        shade=shade+.237*relative*ramp(.36,.73,nz)
    return shade,np.linalg.inv(M[:2]),M[2]


class OrbitalFolds:
    def __init__(self,fit,mesh,vi):
        from articulation import pose_weights,normalised
        self.fields=[]
        for key in ('neutral','full','laugh'):
            if key not in fit.studies:continue
            w=pose_weights()[key]
            posed=mesh.v+sum(d*w[k] for k,d in mesh.shapes.items() if k in w)
            coords=normalised(fit,posed)[vi,:2]
            image,A,b=band(fit,key)
            self.fields.append((image,(coords-b)@A))

    def apply(self,signal,x,y,z,f,hit,bar,gain):
        if len(self.fields)!=3:return
        # Three broad zones overlap, but stop before the wet rim and iris.
        lower=ramp(.051,.086,-y)*ramp(.348,.239,-y)*ramp(.249,.126,abs(x-.327))
        corner=ramp(.373,.473,x)*ramp(.653,.564,x)*ramp(.165,.042,abs(y+.054))
        under=ramp(.144,.209,-y)*ramp(.329,.231,-y)*ramp(.071,.182,x)*ramp(.574,.451,x)
        area=np.maximum(np.maximum(lower,corner),.61*under)*ramp(-.372,-.165,z)
        ok=area>1.e-4
        if not ok.any():return
        fixed,smile,laugh=[sample(image,interp(uv,f,hit[ok],bar[ok])) for image,uv in self.fields]
        happy=smile*.53+laugh*1.04-.726*fixed
        wide=np.clip(happy,-.42,.34)
        action=gain*area[ok]
        amp=np.where(wide<0.,1.29,.94)
        # Medium-width compression is shared between cheek and eye actions.
        # The green field remains available when the mouth is held still.
        signal[ok,1]*=1.-.67*area[ok]
        signal[ok,1]+=action*np.clip(1.09*(laugh-.46*fixed),-.4,.31)
        signal[ok,3]+=action*(amp*wide-.016)

