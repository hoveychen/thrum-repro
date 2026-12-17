"""Compact head-local lip traces for secondary shadowing in a real-time material.
Coordinates are in pre-skin object space. No camera, photograph or light is baked in.
"""
from articulation import both
from conform import UPPER,LOWER
from base import triangles
import numpy as np
from scipy.ndimage import gaussian_filter1d


def contact_contrast(mouth):
    """Measure the shadow at a closed seal relative to adjacent tissue.

    The centre and flanks can differ substantially. Keep only robust ratios
    in the asset. A parted, faint or misregistered line cannot steer shading.
    """
    seam=mouth.get('seam')
    if not seam or abs(mouth.get('aperture',99.))>1.:return None
    a,b=mouth['left'],mouth['right']
    if not 22.<b-a<88.:return None
    x,w,c=[np.array(seam[k],float) for k in ('x','weight','contrast')]
    u=abs(2.*x-a-b)/(b-a)
    stable=(w>.35)&np.isfinite(c)&(c>=.16)&(c<=1.)
    values=[]
    for zone in (u<.36,(u>=.36)&(u<=.75)):
        sample=c[zone&stable]
        if len(sample)<max(12,.55*zone.sum()):return None
        med=np.median(sample)
        if np.median(abs(sample-med))>.18:return None
        values.append(round(float(med),4))
    return [*values,round(.5*(b-a),4)]


def tongue_shade(fit):
    """Compare the turned edges with the wet centre in open views.

    Require visible, bilateral support in the parent and save only relative
    values. The renderer decides which flank faces the current key.
    """
    from crown_study import face_patch
    studies=getattr(fit,'studies',None) or {}
    result={}
    for name in ('stretch','jaw','laugh'):
        record=studies.get(name)
        if not record or not record.get('source'):continue
        mouth=record['mouth']
        if mouth.get('aperture',0)<8:continue
        rows=mouth.get('regions',{}).get('tongue',[])
        if not len(rows):
            blade=mouth.get('pairedEnamel',{}).get('blade')
            if not blade:continue
            rows=blade['rows']
        rows=np.asarray(rows)
        if rows.ndim!=2 or len(rows)<12 or rows.shape[1]!=3 or not np.isfinite(rows).all():continue
        x,hi,lo=rows.T
        if not np.all(np.diff(x)>0.) or x[0]>-14 or x[-1]<14:continue
        s=np.arange(-16.,16.12,.2)
        y=np.arange(np.max(hi),np.min(lo),-.125)
        if not 28<len(y)<340:continue
        top=np.interp(s,x,hi)
        base=np.interp(s,x,lo)
        pos=np.searchsorted(x,s).clip(1,len(x)-1)
        support=(x[pos]-x[pos-1]<3.2)&(s>x[0])&(s<x[-1])&(top-base>1.3)
        visible=support&(y[:,None]>base+.38)&(y[:,None]<top-.38)
        rgb=face_patch(fit,record,s,y).astype(float)
        luma=rgb@np.array([.213,.715,.072])
        values=[]
        for zone in (abs(s)<5.4,s<-13.5,s>13.5):
            seen=visible&zone
            if (seen.any(0).sum()<6 or seen.sum()<115):break
            patch=rgb[seen]
            c=np.median(patch,axis=0)
            if c[0]-c[1]<min(9.,max(2.,.25*c[0])) or c[1]-c[2]>20:break
            values.append(float(np.median(luma[seen])))
        if len(values)!=3 or not 31.<values[0]<157:continue
        result[name]=np.sort(np.clip(np.array(values[1:])/values[0],.18,1.88))
    if not result:return
    bright=[result[k] for k in ('stretch','laugh') if k in result]
    roll=np.median(bright,axis=0) if bright else [1.,1.]
    return np.r_[roll,result.get('jaw',[1.,1.])].round(4).tolist()


def traces(fit,shapes,teeth,ground,scale,head=None):
    if head is None:
        up,lo=both(UPPER),both(LOWER)
        points=fit.v
    else:
        # Measure the wet line *after* deformation transfer, subdivision
        # and fitting. All levels share these knots and shape weights.
        from lip_seal import wet_margins
        up,lo=wet_margins()
        points=head.v
        shapes=head.shapes
    ids=np.r_[up,lo]
    base=fit.dental_origin
    x,y,z=((teeth.v-base)*100).T
    upper=np.linalg.norm(teeth.shapes['jawOpen'],axis=1)<.00001
    at=np.arange(-40,40.5,2.5)
    line=np.array([min([10.,*y[upper&(abs(x-u)<1.9)]]) for u in at])
    def flat(a):return np.round(a.flatten()*100,4).tolist()
    from crown_study import enamel_light
    from character_fit import value
    exposure=value(fit,'teeth.lowerLight') or enamel_light(fit)
    studies=getattr(fit,'studies',None) or {}
    pair=studies.get('stretch',{}).get('mouth',{}).get('pairedEnamel',{})
    return dict(lowerLight=exposure,coveredLight=value(fit,'teeth.coveredLight',.81),
                contactContrast=contact_contrast(studies.get('neutral',{}).get('mouth',{})),
                singleRowLight='mandible' in pair.get('bands',{}),
                lowerOpen=value(fit,'teeth.lowerOpen',.872),
                tongueLight=value(fit,'tongue.relativeLight',[.39,.45]),
                tongueShade=tongue_shade(fit),
                cleft=value(fit,'tongue.dorsalLine',[0.,1.24,.15]),
                originMeters=((base-ground)*scale).round(8).tolist(),unit=100/scale,split=len(up),
                rest=flat(points[ids]-base),deltas={k:flat(t[ids]) for k,t in shapes.items() if abs(t[ids]).max()>1.e-6},
                incisors=gaussian_filter1d(line,.57).round(3).tolist())

