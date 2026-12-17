"""Calibrate the posterior occlusal plane with the visible oblique smile.

Lower teeth are partially obscured by the lips. In a frontal study their
upper border alone cannot distinguish jaw rotation, the rise of the arch
and the biting edges of individual teeth. Use the fixed maxillary row,
registered to the nearest central incisor independently in each camera.
"""
import numpy as np
from base import ramp
from raster import raster
from returns import get


def section(fit,teeth,key):
    """Measure relative vertical error in model mm per visible near crown."""
    obs=get(fit,key,'oblique')
    if not obs:return
    labels,A,B,R,_=obs
    h,w=labels.shape
    # The upper row is rigid. Preserve the observed roll and remove each
    # camera's translational bias. Do not compare absolute pixel heights.
    if abs(np.linalg.det(A))<1e-8 or abs(R[1,1])<.94:return
    origin=[0,fit.eye_y,fit.eye_z]
    tile=(teeth.uv*[8,-4]+[0,4]).astype(int)
    index=tile[:,1]*7+tile[:,0]
    tri=teeth.f[index[teeth.f[:,0]]<14]
    v=((teeth.v-origin)*100.)@R.T
    v[:,:2]=(v[:,:2]-B)@np.linalg.inv(A)
    hit,_,_=raster(v,tri,w,h)
    real=labels==7
    model=hit>=0
    xx=np.arange(w)
    visible=model.any(0)&(real.sum(0)*abs(A[1,1])>.83)
    measured=h-1-real[::-1].argmax(0)
    simulated=h-1-model[::-1].argmax(0)
    crown=index[tri[hit[simulated,xx],0]]
    residual=(measured-simulated)*A[1,1]/R[1,1]
    near=7 if R[2,0]>0 else 0
    central=visible&(crown==near)
    if central.sum()*abs(A[0,0])<2.8:return
    offset=float(np.median(residual[central]))
    residual-=offset
    noise=float(np.median(abs(residual[central])))
    if noise>.91 or abs(offset)>5.:return
    rows=[]
    for i in range(2,6):
        use=visible&(crown==near+i)
        span=use.sum()*abs(A[0,0])
        if span<1.6:continue
        err=float(np.median(residual[use]))
        mad=float(np.median(abs(residual[use]-err)))
        if mad>1.16 or abs(err)>3.45:continue
        # The parameter is applied along the arch. Estimate its leverage
        # from this tooth's actual centre, independent of atlas width.
        x=abs(teeth.v[index==near+i,0].mean()-fit.dental_origin[0])*100
        influence=.776*ramp(7.5,23.,x)
        if influence<.29:continue
        support=min(1.,span/4.)/(1.+(mad/.62)**2+(noise/.52)**2)
        # Canine tip height varies considerably. Prefer the cheek teeth.
        support*=(.33,1.,1.,.51)[i-2]
        rows.append(dict(crown=i+1,errorMm=err,madMm=mad,widthMm=float(span),
                         leverage=float(influence),support=float(support)))
    if rows:return dict(first=near,pose=key,offsetMm=offset,noiseMm=noise,rows=rows)


def solve(prior,studies):
    """Require independent poses before moving both arches together."""
    evidence=[s for s in studies if s and any(r['crown']>=4 for r in s['rows'])]
    if len(evidence)<2:return prior
    x,y,w=np.asarray([(r['leverage'],r['errorMm'],r['support'])
                      for s in evidence for r in s['rows']]).T
    if w.sum()<.8:return prior
    # A weak prior represents uncertainty in perspective and mask borders.
    # This robust scalar solve leaves the per-tooth bite constraints intact.
    scale=0.
    for _ in range(8):
        q=w/np.hypot(1.,(x*scale-y)/.65)
        scale=float((q*x)@y/((q*x)@x+.16))
    return float(np.clip(prior+np.clip(scale,-2.,2.),.38,3.35))


def calibrate(fit,teeth):
    prior=fit.cfg['dentition']['biteRise']
    samples=[section(fit,teeth,k) for k in ('full','gentle','laugh') if k in fit.studies]
    result=solve(prior,samples)
    return dict(frontPriorMm=prior,riseMm=result,observations=[s for s in samples if s])


def anchors(fit,teeth):
    """Provide angular evidence to the same constrained crown fit as the front."""
    records=[]
    for key in ('full','gentle','laugh'):
        if key not in fit.studies:continue
        obs=section(fit,teeth,key)
        if obs is None:continue
        for row in obs['rows']:
            i=obs['first']+row['crown']-1
            r=row['errorMm']
            if abs(r)>2.95:continue
            # The near crown is observed. Weakly transfer to its opposite,
            # since rise is mainly an arch-level property. Residuals are
            # registered to the central crown, whose location is determined
            # by the more reliable frontal studies.
            w=row['support']
            if key=='gentle':w*=.79
            if key=='laugh':w*=.77
            records.extend(((i,r,w),((i+7)%14,r,.58*w)))
    return records

