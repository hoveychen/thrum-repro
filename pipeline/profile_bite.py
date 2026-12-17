"""Calibrate a near-closed smile using the teeth visible from the side.

The vertical overlap at the front does not determine the gap at the canine.
Measure the silhouette of both rows in the lateral capture, keeping the lip
and exposed background out of the samples. The bite solver uses these as
soft observations. Geometry, including the hidden molars, stays rigid.
"""
import numpy as np
from base import triangles,ramp
from raster import raster


def gap(labels,mm):
    """Robust clearance in columns containing both upper and lower enamel."""
    if not 0.<mm<.4:return
    top=labels==7
    bottom=labels==3
    visible=np.flatnonzero(top.sum(0)*mm>1.3)
    if not len(visible):return
    x=(np.arange(labels.shape[1])-visible[0])*mm
    upper=labels.shape[0]-1-top[::-1].argmax(0)
    lower=bottom.argmax(0)
    ok=(top.sum(0)*mm>.96)&(bottom.sum(0)*mm>.27)
    ok&=(x>3.18)&(x<14.2)&(lower>upper)
    if ok.sum()*mm<3.12:return
    clear=(lower[ok]-upper[ok]-1)*mm
    # A deep interproximal notch does not represent jaw opening.
    high=np.quantile(clear,.87)
    support=ramp(3.12,6.4,len(clear)*mm)*ramp(5.3,1.66,high)
    opening=.74*np.mean(np.minimum(clear,high))+.26*np.median(clear)
    return dict(observedMm=float(opening),widthMm=len(clear)*mm,confidence=float(support))


def observations(fit):
    from returns import get
    contact={}
    for key,pose in fit.studies.items():
        data=pose.get('mouth',{})
        upper=data.get('upperEdge')
        lower=data.get('lowerTip')
        if upper is None or lower is None or not -.52<=upper-lower<1.6:continue
        side=get(fit,key,'profile')
        if side is None:continue
        seg,M,_,R,_=side
        if abs(R[2,0])<.9:continue
        result=gap(seg,float(np.linalg.norm(M[0])))
        if result is None or result['confidence']<.35:continue
        result['confidence']*=ramp(.42,.85,data.get('confidence',0.))
        if result['confidence']>.32:contact[key]=result
    return contact


def project(p,tri,lower,R):
    # Local dental frame. Shared clipping and pitch for both rigid rows.
    rate=14.
    uv=(p@R.T)*[rate,-rate,1.]+[162.,228.,0.]
    hit,_,_=raster(uv,tri,660,527)
    label=np.where(hit>=0,np.where(lower[tri[hit,0]],3,7),0)
    return gap(label,1./rate)


def refine(fit,teeth,poses,contact):
    """Change jaw excursion only when independent frontal and lateral cues agree."""
    from dentition import jaw_delta
    from returns import get
    p=(teeth.v-fit.dental_origin)*100.
    tri=triangles(teeth.f)
    lower=np.linalg.norm(teeth.shapes['jawOpen'],axis=1)>1.e-6
    revised=dict(poses)
    for key,row in contact.items():
        tag='__'+key
        if tag not in poses:continue
        R=get(fit,key,'profile')[3]
        command,amount=poses[tag]
        if not .001<amount<.184:continue
        def predict(val):
            posed=p.copy()
            posed[lower]+=jaw_delta(fit,p[lower],val)
            view=project(posed,tri,lower,R)
            return view and view['observedMm']
        grid=np.linspace(0.,amount,9)
        values=[predict(x) for x in grid]
        if any(v is None for v in values):continue
        before=values[-1]
        observed=row['observedMm']
        if before<=observed+.048:continue
        guide=np.maximum.accumulate(values)
        target=np.interp(observed,guide,grid)
        weight=.975*row['confidence']
        new=float(amount+weight*(target-amount))
        after=predict(new)
        if after is None or abs(after-observed)>=abs(before-observed):continue
        row.update(beforeMm=before,afterMm=after,restMm=values[0],
                   initial=amount,excursion=new)
        revised[tag]=(command,new)
    return revised
