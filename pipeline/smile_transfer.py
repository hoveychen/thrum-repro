"""Bounds for inferred smiles from a registered open-mouth observation.

A stretch is a different action. It can rule out an implausibly large
excursion, but cannot specify a smile. Only limit a prediction which
exceeds both tracks of the subject's own margin, allowing for alignment
error. Everything stays in the pupil frame, in mm.
"""
import numpy as np
from base import ramp


def support(studies,library):
    if not all(k in studies for k in ('neutral','stretch')):return
    rest,action=(studies[k] for k in ('neutral','stretch'))
    if rest.get('prior') or action.get('prior'):return
    m,opened=rest['mouth'],action['mouth']
    paired=opened.get('pairedEnamel') or {}
    reliability=paired.get('confidence')
    error=action.get('alignmentMm')
    # Use the same evidence floor as the paired incisor and arch fits.
    if (reliability is None or reliability<.62 or error is None or 'cornerInsetMm' not in opened or
            not np.isfinite([reliability,error]).all() or error<0.):return
    # Compare homologous tracks. The neutral skin folds and the inner
    # corners in an exposed cavity use different landmark columns.
    def track(pose):
        p=np.asarray(pose['landmarks'])
        return np.array([p[291,0]-p[61,0],p[308,0]-p[78,0],p[13,1]])
    width,inner,lip=track(action)-track(rest)
    if not np.isfinite([width,inner,lip]).all():return
    if min(width,inner)<=2.*error or lip<=error:return
    # The macro and its parent must agree on the position of the arch.
    # Require the band of enamel below the centre of the upper lip.
    band=paired.get('bands',{}).get('maxilla',{}).get('yMm')
    if np.shape(band)!=(2,) or not np.isfinite(band).all():return
    top,bottom=band
    rim=np.mean(np.asarray(m['lips'])[1:3],axis=0)
    upper=np.asarray(opened['lips'][1])
    if not bottom<top<=upper[20]+error:return
    measured=np.median((upper-rim)[18:23])
    if not np.isfinite(measured) or measured<=error:return
    # Use the larger supported excursion plus one registration error per
    # endpoint. The prior can retain the entire action when these agree.
    travel=max(width,inner)+2.*error
    lift=max(lip,measured)+error
    ref=library['full']['lips'][1][20]
    if not np.isfinite(ref) or ref<=0:return
    return dict(widthMm=float(m['width']+travel),upperRatio=float(min(1.,lift/ref)),
                confidence=float(min(1.,reliability)))


def limit(bounds,width,b,c,rim):
    if bounds is None:return width,b,c
    confidence=bounds['confidence']
    width-=confidence*max(0.,width-bounds['widthMm'])
    excess=confidence*(1.-bounds['upperRatio'])*max(0.,b[20]-rim[20])
    if excess<=0:return width,b,c
    # Lower both corners with the upper lip. Leave the lower cushion and
    # the jaw at their fitted heights. The two margins must meet only once.
    sides=ramp(.36,.92,np.abs(np.linspace(-1.,1.,len(b))))
    return width,b-excess,np.minimum(c-excess*sides,b-excess)
