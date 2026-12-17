"""Calibrate iris scale, colour and pupil from the two exposed eye windows."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from raster import read,sample
from base import ramp

def measure(rgb,origin,scale,prior):
    # Radial samples at model pitch. The white highlight and superior lid
    # are poor indicators. Seek matching transitions on both sides.
    angles=np.arange(128)*np.pi/64.
    ray=np.c_[np.cos(angles),np.sin(angles)]
    dist=np.arange(.0,8.35,.055)
    def values(center):
        xy=center+(dist[None,:,None]*ray[:,None,:])*scale
        return sample(rgb,xy).astype('f')
    def edge(center,r0,inner):
        q=values(center)
        l=q@np.float32([.26,.62,.12])
        light=gaussian_filter1d(l,1.65,axis=1)
        slope=gaussian_filter1d(light,2,axis=1,order=1)
        # Reject angular samples crossing catchlights or the eyelid.
        if inner:
            region=(dist>1.15)&(dist<3.48)
            mask=(l[:,region].max(1)<159.)&(ray[:,1]>-.74)
            score=slope/(1.+.008*light)
            width=.59
        else:
            region=(dist>4.65)&(dist<6.83)
            mask=(abs(ray[:,1])<.63)
            score=slope
            width=.61
        merit=score*np.exp(-.32*((dist-r0)/width)**2)
        merit[:,~region]=-1.e4
        j=np.argmax(merit,axis=1)
        strength=score[np.arange(len(ray)),j]
        # Fit a circle to the edge, with damping if a short arc is visible.
        w=ramp(.71,3.8,strength)*mask
        if w.sum()<11:return center,r0,0.
        A=np.c_[ray,np.ones(len(ray))]
        delta=np.zeros(3)
        for _ in range(5):
            residual=dist[j]-r0-A@delta
            wt=w/(1.+(residual/.34)**2)
            delta=np.linalg.solve(A.T@(wt[:,None]*A)+np.diag([2.,3.,1.4]),A.T@(wt*(dist[j]-r0)))
        return center+scale*np.clip(delta[:2],-.58,.58),r0+np.clip(delta[2],-.73,.73),float(wt.sum()/np.sum(mask))
    center=np.array(origin,dtype=float)
    iris=prior
    for _ in range(2):center,iris,qa=edge(center,iris,False)
    pupil=iris*.341
    axis=center.copy()
    for _ in range(2):axis,pupil,qb=edge(axis,pupil,True)
    swatch=values(center)
    use=(ray[:,1:2]>-.27)&(ray[:,1:2]<.67)&(dist>max(pupil+.47,iris*.47))&(dist<iris*.84)
    patch=swatch[use]
    rgb50=np.median(patch,axis=0)
    # Estimate how much of a fill panel is visible through the hood. Only
    # its area is retained. The renderer recomputes the reflection direction.
    x,y=origin
    pad=int(np.ceil(5.*scale))
    gy,gx=np.mgrid[round(y)-pad:round(y)+pad,round(x)-pad:round(x)+pad]
    dx=(gx-x)/scale
    dy=(gy-y)/scale
    region=(dx*dx+dy*dy<(.753*iris)**2)&(dy<-.24)
    region&=(gx>=0)&(gy>=0)&(gx<rgb.shape[1])&(gy<rgb.shape[0])
    light=rgb[gy[region],gx[region]]@np.float32([.26,.62,.12])
    strength=ramp(98.,136.,light)
    highlight=[round(float(strength[dx[region]*s>0].sum()/scale**2),4) for s in (-1,1)]
    return dict(radiusMm=round(iris,4),pupilMm=round(pupil,4),
               irisOffsetMm=np.round((center-origin)/scale*[1.,-1.],4).tolist(),
               pupilOffsetMm=np.round((axis-origin)/scale*[1.,-1.],4).tolist(),
               irisColor=rgb50.astype(int).tolist(),highlightMm2=highlight,support=[round(qa,3),round(qb,3)])


def profile(fit):
    src=read(fit.d/'front.png')
    result={}
    for i,side in ((468,'Right'),(473,'Left')):
        prior=float(np.clip(np.ptp(fit.pts[i+1:i+5,0])*50./fit.scale,5.3,6.4))
        result[side]=measure(src,fit.pts[i],fit.scale/100.,prior)
    return result

def metrics(fit):
    eyes=list(profile(fit).values())
    def both(key):
        return np.array([s[key] for s in eyes])
    quality=both('support')
    r=both('radiusMm')
    pupil=both('pupilMm')
    valid=quality[:,0]>.24
    radii=np.where(valid,r,5.83)
    pup=np.where(quality[:,1]>.22,pupil,radii*.34)
    pigment=both('irisColor')
    # Preserve vergence. Use only a shared displacement from the two
    # pupils so noisy asymmetric marks cannot produce a divergent gaze.
    centers=both('irisOffsetMm')*.72+both('pupilOffsetMm')*.28
    offset=(centers*valid[:,None]).sum(0)/max(1,sum(valid))
    offset*=ramp(1.75,.55,np.abs(np.diff(centers,axis=0)[0]))
    # The centre of the visible pupil need not coincide with the outer
    # limbal circle. A shared, confidence-weighted residual avoids treating
    # an upper-lid shadow on one eye as a change in convergence.
    decentre=both('pupilOffsetMm')-both('irisOffsetMm')
    agree=ramp(.94,.21,np.abs(np.diff(decentre,axis=0)[0]))
    bias=np.mean(decentre,0)*ramp(.18,.37,np.min(quality[:,1]))*agree
    meanRadius=np.mean([r[0] for _,r,_ in fit.eyes])*100.+1.25
    direction=np.rad2deg(np.arctan2(offset,meanRadius))
    light=np.median(both('highlightMm2'),axis=0)
    fill=np.clip(min(light)/max(1.,max(light)),0.,1.)
    return dict(fill=fill,irisRadius=np.clip(np.mean(radii),5.14,6.41),
                pupilRadius=np.clip(np.mean(pup),1.38,2.77),
                irisColor=np.median(pigment,0),
                pupilShift=np.clip(bias,[-.27,-.46],[.27,.46]),
                focus=np.clip(direction,[-1.88,-1.7],[1.88,2.9]),
                support=np.mean(quality,0))


def settings(fit):
    from character_fit import value
    def get(key,default):
        return np.asarray(value(fit,'eyes.'+key,default)).tolist()
    yaw,pitch=np.radians(get('focus',[0.,np.degrees(.016)]))
    shift=get('pupilShift',None)
    if shift is None:shift=metrics(fit)['pupilShift'].tolist()
    turns=value(fit,'eyes.expressionPitch',{})
    from ocular_response import estimate
    response=estimate(fit,get('irisRadius',5.93))
    return dict(tear=response['tear'],panel=response['panel'],sclera=response['sclera'],pitchByPose={k:round(float(np.deg2rad(p)),7) for k,p in turns.items()},
        radius=get('irisRadius',5.93),pupil=get('pupilRadius',1.96),pupilShift=shift,
        gaze=[round(float(yaw),7),round(float(pitch),7)],
        fill=get('fill',.16),color=get('irisColor',None))


def gaze_studies(fit,poses,radius):
    """Infer a small shared pitch change from the exposed iris of both eyes.

    The centre of the segmented opening itself moves as the lids close, so
    only use matched edges on either side of the iris. Keep the two eyes
    coupled and let explicit gaze controls take precedence in the player.
    """
    import cv2
    from pathlib import Path
    def track(k):
        s=poses[k]
        source=read(fit.d/s['source'])
        pitch=10.
        M=np.array(s['matrix']).T*np.array([[pitch],[-pitch]])
        M[:,2]+=[640.,200.]
        strip=cv2.warpAffine(source,M,(1280,400),flags=cv2.INTER_CUBIC)
        points=s['landmarks'][[468,473]]*[pitch,-pitch]+[640.,200.]
        observations=[measure(strip,p,pitch,radius) for p in points]
        quality=np.array([v['support'] for v in observations])
        y=np.array([v['irisOffsetMm'][1] for v in observations])+(200.-points[:,1])/pitch
        p=np.array([v['pupilOffsetMm'][1] for v in observations])+(200.-points[:,1])/pitch
        # The pupil is darker than the iris in fair eyes and harder to
        # distinguish in brown eyes. Estimate the support independently.
        w=.34*ramp(.36,.8,np.min(quality[:,1]))
        value=(1.-w)*y+w*p
        confidence=ramp(.22,.62,np.min(quality[:,0]))*ramp(1.33,.33,abs(value[1]-value[0]))
        return float(np.mean(value)),float(confidence)
    base,c=track('neutral')
    span=100*np.mean([r[0] for _,r,_ in fit.eyes])+1.25
    out={}
    for k in ('closedSmile','gentle','full','laugh','stretch','surprise','anger'):
        if k not in poses:continue
        y,w=track(k)
        delta=(y-base)*min(w,c)
        out[k]=float(np.clip(.89*np.rad2deg(np.arctan2(delta,span)),-4.85,4.85))
    return out
