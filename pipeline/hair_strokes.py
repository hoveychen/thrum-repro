"""Trace separated hairs in calibrated photographs.

Ridge positions are measured in image space before committing to a depth.
The correspondence between two views is their common height. When an
observation is missing, keep the prior instead of averaging unrelated locks.
"""
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d
from base import unit,ramp
from raster import sample
from hair_fit import eyes


def strongest_path(evidence,prior=None,step=.5):
    """Second-order dynamic programming on submillimetre horizontal samples.

    Keep position and slope in the state so a crossing doesn't easily
    divert a trace to another hair. The smoothness penalty has physical
    units. Rows descend one millimetre at a time.
    """
    if not np.isfinite(evidence).all():raise ValueError('Non-finite stroke evidence')
    h,w=evidence.shape
    slopes=np.arange(-round(1.5/step),round(1.5/step)+1)
    count=len(slopes)
    x=np.arange(w)
    source=x[None,:]-slopes[:,None]
    invalid=(source<0)|(source>=w)
    source=source.clip(0,w-1)
    bend=.28*np.abs(slopes[:,None]-slopes[None,:])**1.5*step
    cost=evidence-(prior if prior is not None else 0.)
    velocity=.084*(abs(slopes)*step)**1.43
    value=cost[0]-velocity[:,None]
    history=np.zeros((h,count,w),np.int8)
    for i in range(1,h):
        candidates=value[None]+(-bend[:,:,None])
        best=candidates.argmax(axis=1)
        history[i]=np.take_along_axis(best,source,axis=1)
        value=np.take_along_axis(candidates.max(axis=1),source,axis=1)
        value+=cost[i]-velocity[:,None]
        value[invalid]=-1.e5
    k,j=np.unravel_index(value.argmax(),value.shape)
    path=np.empty(h,int)
    for i in range(h-1,-1,-1):
        path[i]=j
        k,j=history[i,k,j],j-slopes[k]
    return path


def dark_ridges(gray,scale):
    """Prefer narrow dark valleys between brighter flanks over cheek and collar edges."""
    image=gray.astype('f')
    narrow=cv2.GaussianBlur(image,(0,0),max(.48,.16*scale))
    response=np.zeros_like(narrow)
    for r in (.64,1.42,3.8):
        offset=round(scale*r)
        smoother=cv2.GaussianBlur(image,(0,0),max(.59,offset*.28))
        a=np.roll(smoother,offset,axis=1)
        b=np.roll(smoother,-offset,axis=1)
        gain=(.8*np.minimum(a,b)+.1*(a+b))-narrow
        np.maximum(response,gain/(1.+r*.159),out=response)
    return response


def temple_observation(s,side,lower):
    """Test a line in the original portrait only near a confirmed loose lock."""
    im=cv2.imread(str(s.source/'concept.png'))
    center,span=eyes(s.source/'concept.points.json')
    k=span/s.ipd
    ahead,back,top,radius=s.ears.at(side)
    if k<.9:return
    # Anchor the test to the measured reference. Extend the search below
    # its end in case the reconstruction or the turnaround omitted the tip.
    row=np.arange(round(min(top,lower[0,1]+18.)),-2.16*s.ipd,-1.)
    x=side*np.arange(radius*.46,radius*1.46,.5)
    pixel=center+np.stack(np.broadcast_arrays(x[None,:],-row[:,None]),axis=-1)*k
    valid=(pixel>1).all(-1)&(pixel<[im.shape[1]-2,im.shape[0]-2]).all(-1)
    if not valid.any():return
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    evidence=sample(dark_ridges(gray,k),pixel)*valid
    light=sample(gray,pixel)
    # Normalize contrast to local image quality for a low-key portrait.
    score=np.maximum(0,evidence-3.)/np.maximum(39.,(light+evidence)*.6)
    # A thin lock keeps its colour as it crosses the shoulder. A fold
    # in clothing usually shares the hue of both banks of the valley.
    # Measure chroma relative to the upper sections of this actual hair.
    rgb=sample(im,pixel)
    chroma=np.ptp(rgb,axis=-1)
    source=(row[:,None]>row[0]-.67*s.ipd)&(score>.47)
    limit=np.median(chroma[source]) if source.any() else 0
    weight=np.clip(score,0.,1.35)*ramp(limit+62.,limit+17.,chroma)
    initial=np.interp(-row,-lower[:,1],lower[:,0])
    diff=abs(x[None,:]-initial[:,None])
    prior=(diff/(s.ipd*.43))**2*.118*ramp(-1.9*s.ipd,-.48*s.ipd,row[:,None])
    prior+=.13*ramp(.31*s.ipd,.02*s.ipd,abs(row-row[0]))[:,None]*(diff/(.25*s.ipd))**2
    path=strongest_path(weight,prior)
    quality=weight[np.arange(len(row)),path]
    response=gaussian_filter1d(quality,2.4)
    active=(response>.285)&(quality>.14)
    if active.sum()<30:return
    # Gaps from a shadow or crossing are acceptable only if short.
    live=np.flatnonzero(active)
    pieces=np.split(live,np.where(np.diff(live)>7)[0]+1)
    selected=max(pieces,key=lambda idx:response[idx].sum())
    if (len(selected)<28 or row[selected[0]]<top-46 or row[selected[-1]]>top-49 or
        np.mean(response[selected])<.245):return
    i0=max(0,min(selected[0]-6,int(row[0]-lower[0,1])))
    i1=min(len(row),selected[-1]+2)
    support=weight*gaussian_filter1d(weight,.84,axis=1)
    delta=abs(x[None,:]-x[path,None])
    local=support*np.exp(-.5*(delta/1.26)**2)
    mid=x[path]+np.sum((x[None,:]-x[path,None])*local,axis=1)/np.maximum(.05,local.sum(1))
    mid=gaussian_filter1d(mid,2.75,mode='nearest')
    # At the helix, the strongest edge may be the outer ear. Continue
    # the supported line into the measured temple instead of over it.
    blend=ramp(row[0]-.15*s.ipd,row[0]-.51*s.ipd,row)*ramp(.18,.58,response)
    mid=mid+(1.-blend)*(initial-mid)*ramp(row[0]-.72*s.ipd,row[0]-.31*s.ipd,row)
    # The last visible segment often gets too faint to survive the
    # confidence threshold. Test a short continuation along its tangent.
    if i1+2<len(row):
        j=max(i0,i1-11)
        slope=np.polyfit(np.arange(j,i1),mid[j:i1],1)[0]
        extra=np.arange(i1,min(i1+15,len(row)))
        terminal=mid[i1-1]+slope*(extra-i1+1)
        q=np.exp(-.5*((x[None]-terminal[:,None])/.94)**2)*weight[extra]
        valid=q.max(1)>.058
        until=np.flatnonzero(np.convolve(~valid,np.ones(4),'valid')>=4) if len(extra)>=4 else []
        e=int(until[0]) if len(until) else len(extra)
        mid[extra]=terminal
        i1+=e
    optical=.5*np.sum(np.minimum(1.,weight)*(delta<3.7),axis=1)
    return np.c_[mid,row,response,gaussian_filter1d(optical,3.)][i0:i1]


def paired_path(s,side,lower):
    """Pair a detected frontal line with the measured depth in the profile."""
    photo=temple_observation(s,side,lower)
    if photo is None:return lower[:,:3].copy(),None
    photo=photo[photo[:,1]<=lower[0,1]+2.]
    if len(photo)<23:return lower[:,:3].copy(),None
    step=photo[:,1]
    # Preserve the measured length of the dominant stroke in the identity
    # portrait. The same lock can be shorter in a generated profile.
    q=step[0]+(step-step[0])*np.ptp(lower[:,1])/np.ptp(step)
    z=np.interp(-q,-lower[:,1]+lower[0,1]-step[0],lower[:,2])
    z=gaussian_filter1d(z,3.5,mode='nearest')
    corrected=photo[:,:2]*(1.-z[:,None]/1550.)
    return np.c_[corrected,z],photo


def surrounding(s,side,photo):
    """Measure weaker curves where the identity portrait shows a loose lock.

    Use a local off-head background estimate. Bright skin, clothing and
    the dominant line can occlude a secondary strand and terminate a trace.
    """
    from hair_ridges import extract,distance
    from hair_orientation import blur
    src=s.source
    center,span=eyes(src/'concept.points.json')
    k=span/s.ipd
    ahead,back,top,radius=s.ears.at(side)
    if k<1.6:return []
    x=side*np.arange(radius*.37,radius*1.52,1./k)
    y=np.arange(top+.31*s.ipd,-2.14*s.ipd,-1./k)
    pixel=center+np.stack(np.broadcast_arrays(x[None,:],-y[:,None]),axis=-1)*k
    im=cv2.imread(str(src/'concept.png'))
    valid=(pixel>1).all(-1)&(pixel<[im.shape[1]-2,im.shape[0]-2]).all(-1)
    if not valid.any():return []
    rgb=sample(im,pixel)
    gray=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY).astype('f')
    edge=(abs(x[None])>radius*1.21)&(y[:,None]>photo[-1,1])&valid
    if edge.sum()<64:return []
    ambient=np.median(gray[edge])
    if ambient<44:return []
    chroma=np.ptp(rgb,axis=-1)
    bg=np.median(chroma[edge])
    skin=blur(chroma.astype('f'),.95*k)>bg+24
    alpha=np.clip((ambient-gray)/ambient,0.,1.).astype('f')
    solid=(blur(alpha,1.56*k)>.37)|skin|~valid
    principal=np.interp(-y,-photo[:,1],photo[:,0])
    solid|=(abs(x[None,:]-principal[:,None])<.98)&(y[:,None]<photo[0,1])&(y[:,None]>photo[-1,1])
    sdf=distance(solid,k)
    strokes=extract(alpha,sdf,k)
    lines=[]
    for stroke in strokes:
        coords=np.array([x[0],y[0]])+stroke.xy*[side/k,-1./k]
        if stroke.length<9. or stroke.clearance.max()<2.5:continue
        # The visible section can begin or end at the dominant stroke.
        # Resolve its order from the higher end when the other end is free.
        if coords[0,1]<coords[-1,1]:coords=coords[::-1].copy()
        if np.max(abs(coords[:,0]))>radius*1.44:continue
        # A brow may form a clear dark ridge against skin, but cannot
        # emerge outside the temple or descend from the pinna.
        if np.max(abs(coords[:,0]))<radius*.73:continue
        if coords[0,1]>top-5. and np.min(abs(coords[:,0]))<radius*.84:continue
        if coords[0,1]<photo[-1,1]+10:continue
        if len(coords)>9 and np.linalg.norm(coords[-1]-coords[0])<7.:continue
        lines.append((coords,stroke.width,stroke.length))
    return lines
