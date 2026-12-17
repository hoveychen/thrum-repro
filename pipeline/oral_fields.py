"""Calibrate local surface observations inside the mouth.
All distances below are in template mm. A macro camera does not measure the
thickness of an incisor, the unseen side of a molar, or a tongue's underside.
Limit evidence to the visible surface and bound its effect on the prior.
"""
from functools import lru_cache
import numpy as np
from pathlib import Path
import cv2,json
from base import unit,ramp
from raster import read,sample
from multifit import depth_axis
from oral_capture import SETS

@lru_cache(maxsize=6)
def fields(d,key):
    p=d/'performance'
    n=p/(key+'-normal.png')
    if not n.is_file():return None
    scale=(2048,2048) if key=='arches' or key.startswith(('lips-','rim-')) else None
    def load(f):
        a=read(f)
        return cv2.resize(a,scale,interpolation=cv2.INTER_AREA) if scale and a.shape[:2]!=scale else a
    normal=unit((load(n).astype('f')/127.5-1)*np.float32([-1,1,1]))
    z=p/(key+'-depth.png')
    depth=depth_axis(load(z)) if z.is_file() else None
    return normal,depth

def panel(fit,k):
    n=next(i for i,group in enumerate(SETS) if k in group)
    key='lips-'+str(n)
    target=fields(fit.d,key)
    if target is None:return
    q=json.loads((fit.d/'performance'/(key+'.json')).read_text())[k]
    x,y,r,b=q['cell'];X,Y,W,H=q['box']
    M=np.array(fit.studies[k].get('mouthMatrix',fit.studies[k]['matrix']))
    # Pixel centres in the uncropped source frame and the 2 x 3 field grid.
    scale=np.array([(r-x)/(W-X),(b-y)/(H-Y)])
    def project(p):
        src=(p[:,:2]-M[2])@np.linalg.inv(M[:2])
        return (src-[X,Y]+.5)*scale+[x-.5,y-.5]
    return (*target,project)

def estimate_relief(source,box,size,lower=False):
    """Fit convex relief from signed normal slopes, checking the same patch
    against relative depth. Fit and remove camera tilt independently per crop.
    """
    if source is None or box is None:return
    normal,depth=source
    a,b,c,d=box
    w,h=size
    y,x=np.mgrid[-.72:.72:34j,-.77:.77:36j]
    ok=x*x+y*y<.735**2
    x=x[ok];y=y[ok]
    px=(a+c)*.5+x*(c-a)*.5
    py=(b+d)*.5-y*(d-b)*.5
    if lower:py=1023-py
    pixels=np.c_[px,py]
    vec=sample(normal,pixels)
    keep=(vec[:,2]>.5)
    if keep.sum()<90:return
    v=vec[keep]
    x=x[keep];y=y[keep]
    slopes=v[:,:2]/v[:,2:3]
    J=np.c_[x,y,np.ones_like(x)]
    coeff=np.linalg.lstsq(J,slopes,rcond=None)[0]
    for _ in range(3):
        diff=J@coeff-slopes
        trust=1/(1+(diff**2).sum(1)/.034)
        coeff=np.linalg.lstsq(J*trust[:,None],slopes*trust[:,None],rcond=None)[0]
    curvature=np.clip([abs(coeff[0,0])*w*.25,abs(coeff[1,1])*h*.25],[.38,.19],[1.73,1.1])
    support=np.clip(trust.mean()*len(v)/len(ok),.05,.95)
    depth_support=0.
    if depth is not None:
        z=sample(depth,pixels)[keep]
        q=x*x*curvature[0]+y*y*curvature[1]
        z-=J@np.linalg.lstsq(J,z,rcond=None)[0]
        q-=J@np.linalg.lstsq(J,q,rcond=None)[0]
        depth_support=float(np.clip(abs(q@z)/max(1.e-7,np.linalg.norm(q)*np.linalg.norm(z)),0,1))
        if depth_support>.25:
            # Convert the relative field using the normal fit, with the
            # opposite depth convention allowed for individual predictions.
            z*=q@z/max(1.e-7,z@z)
            K=np.c_[x*x,y*y,J]
            dz=np.linalg.lstsq(K,z,rcond=None)[0][:2]
            curvature+=.37*depth_support*np.clip(dz-curvature,-.5,.5)
    return dict(sag=curvature.tolist(),depthAgreement=depth_support,weight=float(support*(.6+.4*depth_support)))

def priors(fit,poses,dental):
    from enamel import measure
    from occlusal import front_shapes
    top=measure(fit)
    other=front_shapes(fit)
    macro=fields(fit.d,'mouth-study')
    frontal=fields(fit.d,'arches')
    relief={}
    for lower in (False,True):
        sizes=np.array(dental['lower' if lower else 'upper'])
        for side in (-1,1):
            for i in range(3):
                samples=[]
                if not lower and (side,i) in top and top[side,i].get('source')=='mouth-study':
                    samples.append(estimate_relief(macro,top[side,i]['box'],sizes[:,i]))
                if (side,i,lower) in other:
                    samples.append(estimate_relief(frontal,other[side,i,lower]['box'],sizes[:,i],lower))
                samples=[q for q in samples if q]
                if not samples:continue
                key=('L' if lower else 'U')+('L' if side>0 else 'R')+str(i+1)
                w=np.array([q['weight'] for q in samples])
                prior=np.array([.92,.47 if i<2 else .81])
                x=np.array([q['sag'] for q in samples])
                value=(prior*.45+(w@x))/(.45+w.sum())
                relief[key]=dict(sag=value,samples=samples)
    # Estimate the rise of the posterior bite plane from measured lower
    # incisal edges, removing the opening-dependent hinge component.
    pitch=[];widths=[];tongue=[]
    for k in ('full','laugh','stretch','A','E','jaw'):
        m=poses[k]['mouth']
        r=m.get('regions',{})
        if m['confidence']<.38:continue
        if 'mandible' in r:
            x,y,_=np.array(r['mandible']).T
            x=abs(x-np.mean([m['left'],m['right']]))
            rim=(x>13.7)&(x<21)
            if rim.sum()>=2 and (x<5).any():
                rise=y[rim]-np.median(y[x<5])
                degree=np.clip((m['aperture']-9.)/102.,0,.218)
                drop=degree*(.033*x[rim]**2)
                pitch.append(np.median((rise-drop)/np.maximum(.3,ramp(7,22,x[rim]))))
        if 'maxilla' in r:
            x,y,_=np.array(r['maxilla']).T
            if m['width']>58 and k!='E':widths.append(np.ptp(x)+1.2)
        if 'tongue' in r and k in ('laugh','stretch','jaw','A'):
            x,y,b=np.array(r['tongue']).T
            if len(x)>5:tongue.append([np.ptp(x),np.median((y-b)[abs(x)<6])])
    rise=np.clip(.71*np.median(pitch)+.25 if pitch else 1.32,.42,2.46)
    width=np.median(widths) if widths else 50.
    tongue=np.nanmedian(tongue,axis=0) if tongue else [31.,9.]
    return {'enamel':relief,'rise':float(rise),'width':float(np.clip(width,44,55)),
            'tongue':[float(np.clip(tongue[0],22,40)),float(np.clip(tongue[1],5.,15.))]}

