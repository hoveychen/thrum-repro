"""Close residual frontal gaps only where the photograph supports contact.

A very small overbite can hide the lower incisor contour, even though
two or more neighbouring teeth are visible. Test the projected *dense*
rows at nearby rigid jaw excursions. Preserve measurements made in profile
and reject adjustments when the source has a matching dark opening.
"""
import numpy as np
from base import triangles,ramp
from raster import raster
from crown_study import face_patch


def refine(fit,teeth,poses,profile):
    from dentition import jaw_delta
    revised=dict(poses)
    record={}
    p=(teeth.v-fit.dental_origin)*100.
    t=triangles(teeth.f)
    low=np.linalg.norm(teeth.shapes['jawOpen'],axis=1)>1.e-6
    origin=(fit.dental_origin-[0.,fit.eye_y,fit.eye_z])*100.
    rate=14
    w,h=38*rate,16*rate
    def project(xyz,mandible):
        v=xyz*[rate,-rate,1]+[w/2,h/2,0.]
        faces=t[low[t[:,0]]==mandible]
        return raster(v,faces,w,h)[0]>=0
    upper=project(p,False)
    x=(np.arange(w)-w*.5+.5)/rate+origin[0]
    y=(h*.5-np.arange(h)-.5)/rate+origin[1]
    incisor=upper.any(0)
    edge=y[h-1-upper[::-1].argmax(0)]
    full=fit.studies.get('full',{}).get('mouth',{})
    for tag,(command,amount) in poses.items():
        key=tag[2:]
        if key in profile or not .009<amount<.12:continue
        shot=fit.studies[key]
        m=shot['mouth']
        if m.get('upperEdge') is None or m.get('exposure',0.)<3.6:continue
        if m['confidence']<.62:continue
        active=full if m.get('lowerTip') is None and key=='gentle' else m
        if active.get('upperEdge') is None or active.get('lowerTip') is None:continue
        if not -.95<active['upperEdge']-active['lowerTip']<.78:continue
        grid=np.linspace(m['left'],m['right'],41)
        high,bottom=[np.interp(x,grid,c) for c in m['lips'][1:3]]
        inside=(y[:,None]<high-.24)&(y[:,None]>bottom+.08)&(abs(x)<.46*m['width'])
        band=incisor&inside&(y[:,None]<edge+.05)&(y[:,None]>edge-2.85)&~upper
        sample=inside&upper
        if band.sum()<rate**2 or sample.sum()<20*rate**2:continue
        rgb=face_patch(fit,shot,x,y)
        luma=rgb@np.array([.213,.715,.072])
        tone=np.percentile(luma[sample],66.)
        # Treat deep shadow as an unknown. Priors keep the motion close
        # to the lower incisor estimate in inconclusive frames.
        bright=ramp(.155,.47,luma/max(42.,tone))
        def evaluate(value):
            v=p.copy()
            v[low]+=jaw_delta(fit,p[low],value)
            cover=project(v,True)
            missing=np.sum(bright[band&~cover])
            excess=np.sum((1.-bright)[band&cover])
            return float((missing+.76*excess)/rate**2)
        values=np.linspace(max(.001,amount-.072),amount,13)
        error=np.array([evaluate(x) for x in values])
        scores=error+24*(amount-values)+520*(amount-values)**2
        i=int(np.argmin(scores))
        if error[-1]-error[i]<1.1:continue
        best=float(amount+(values[i]-amount)*min(m['confidence'],.97))
        actual=evaluate(best)
        if actual>=error[-1]:continue
        revised[tag]=(command,best)
        record[key]=dict(initial=amount,excursion=best,initialPenalty=error[-1],penalty=actual)
    return revised,record
