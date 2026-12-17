"""Recover a coherent part and locks from the original frontal exposure."""
import json

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d,maximum_filter

from base import unit,ramp
from hair_reconstruction import front,portrait
from hair_orientation import image_field,line
from raster import sample


def blur(x,s):
    return gaussian_filter1d(x,s,axis=1,mode='nearest')


def photo(s):
    image,mask,center,scale,mode=portrait(s,s.source)
    if mode not in ('mask','cropped mask') or mask is None:return
    eyes=np.asarray(json.loads((s.source/'concept.points.json').read_text())['points'])[[468,473],:2]
    right=(eyes[1]-eyes[0])/s.ipd
    if abs(right[1])>.18*right[0]:return
    size=930
    density=size/(4.8*s.ipd)
    basis=np.array([right,[right[1],-right[0]]])/density
    mat=np.c_[basis,center-basis@(np.ones(2)*size*.5)]
    def warp(frame):
        return cv2.warpAffine(frame,mat,(size,size),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    rgb=warp(image[:,:,::-1])
    area=warp(mask.astype('f'))>.73
    clear=cv2.distanceTransform(area.astype('B'),cv2.DIST_L2,5)/density
    sr=image_field(rgb,area)
    support=ramp(1.7,5.8,clear)
    # A quiet, extensive patch has more influence on a whole lock than
    # a single bright line at the silhouette or the cropped margin.
    fine=cv2.GaussianBlur(sr*support[...,None],(0,0),density*1.65)
    body=cv2.GaussianBlur(sr*support[...,None],(0,0),density*4.25)
    field=.76*fine+.24*body
    return field,clear,density,rgb


def closer(s,p,available,clear,density):
    xy=front(p)
    axis=(np.arange(len(clear))-len(clear)*.5)/density
    run=np.arange(-80.,27.,2.)*s.ipd/67.
    x,y=xy.transpose(2,0,1)
    count=0
    for side in (-1,1):
        inside=np.zeros_like(run)
        current=np.zeros_like(run)
        weight=np.zeros_like(run)
        forward=ramp(-1.37,-.53,p[...,2]/s.ipd)
        face=available[:,None]&(side*x>.57*s.ipd)&(forward>.32)
        for i,k in enumerate(run):
            group=clear[np.abs(axis-k)<2.1]
            aim=(group>1.8)&(side*axis>.52*s.ipd)
            if np.count_nonzero(aim)<150:continue
            inner=np.percentile(side*axis[np.nonzero(aim)[1]],1.35)
            here=side*x[face&(np.abs(y-k)<4.4)]
            if len(here)<3:continue
            width=np.percentile(here,5.)
            inside[i]=inner
            current[i]=width
            weight[i]=ramp(3.,16.,len(here))*ramp(27.,15.,abs(width-inner))*ramp(.59,.72,inner/s.ipd)
        diff=(current-inside).clip(-9.,14.)
        den=gaussian_filter1d(weight,2.1)
        change=gaussian_filter1d(diff*weight,2.1)/np.maximum(.34,den)
        boundary=gaussian_filter1d(current*weight,2.1)/np.maximum(.05,den)
        gap=side*x-np.interp(y,run,boundary)
        w=available[:,None]*forward*ramp(-12.,-1.,gap)*ramp(34.,11.,gap)
        amount=blur(np.interp(y,run,change,left=0,right=0)*w,1.64)*ramp(.03,.24,np.linspace(0,1,p.shape[1]))
        count+=np.count_nonzero(abs(amount).max(1)>1.)
        p[:,:,0]-=side*amount*.97
        p[:,:,2]+=amount*.78
    return int(count)


def surface(p):
    xy=front(p)
    index=np.rint(xy+220.).astype(int).clip(0,439)
    high=np.full((440,440),-480.,'f')
    i,j=index.transpose(2,0,1)
    np.maximum.at(high,(j,i),p[...,2])
    high=maximum_filter(high,9)
    # Apply the portrait only on the part facing this camera.
    return high[j,i]-p[...,2]


def outer_locks(p,available,ipd,sign,ys,width,outline,trusted):
    """Reduce only repeated overshoot of both measured edges above the ears.

    An isolated tip can be a flyaway. Count distinct carrier guides in
    physical bands, irrespective of how finely each is sampled. Translate
    a neighbourhood of a curl rather than clipping its projecting knots.
    """
    if available.sum()<3:return 0
    xy=front(p)
    x=sign*xy[...,0]
    y=xy[...,1]
    band=ipd/12.
    # Allow for the width of a lock and reject a cropped/missing mask or
    # an object well separated from the dense edge in the photograph.
    good=trusted&(abs(outline-width)<band)&(outline>.8*ipd)
    rows=np.arange(0.,ipd,band*.5)
    target=np.zeros(len(rows))
    move=np.zeros(len(rows))
    for j,k in enumerate(rows):
        area=abs(ys-k)<band*.5
        if not area.any() or good[area].mean()<.75:continue
        aim=np.median(np.maximum(outline,width)[area&good])
        target[j]=aim
        seen=(abs(y-k)<band*.5)&available[:,None]
        beyond=np.max(np.where(seen,x,-np.inf),axis=1)-aim
        # A pair of guides could just be either side of one parting.
        third=np.partition(beyond,-3)[-3]
        if third<band*.25:continue
        move[j]=min(band*1.5,np.median(beyond[beyond>=third]))
    if not move.any():return 0
    valid=target>0.
    target=np.interp(y,rows[valid],target[valid])
    move=np.interp(y,rows,gaussian_filter1d(move,1.5),left=0.,right=0.)
    depth=ramp(-band*3.,band*.35,x-target)
    weight=blur(depth*move,2.)*ramp(.03,.25,np.linspace(0,1,p.shape[1]))
    weight*=available[:,None]
    p[:,:,0]-=sign*weight*(1.-p[:,:,2]/1550.)
    return int(np.count_nonzero(weight.max(1)>.25))


def temples(s,p,locked,stats):
    from hair_edge import source
    cuts=source(s.source,contour=True)
    if not any(cuts.values()):return
    ref=photo(s)
    if ref is None:return
    _,clear,density,_=ref
    axis=(np.arange(len(clear))-len(clear)*.5)/density
    counts={}
    for sign,key in ((-1,'left'),(1,'right')):
        if cuts.get(key) is None:continue
        run,width,ok=cuts[key]
        # hair_edge uses a canonical 67 mm eye spacing and image-down Y.
        y=-run*s.ipd/67.
        x=np.max((clear>.5)*axis*sign,axis=1)
        edge=np.interp(y,axis,x,left=0.,right=0.)+.5
        counts[key]=outer_locks(p,~locked,s.ipd,sign,y,width*s.ipd/67.,edge,ok)
    if any(counts.values()):
        stats['outerLocks']=counts
        print('Side contours',counts,flush=True)


def steer(p,field,density,area,turns=7):
    original=p.copy()
    t=np.linspace(0,1,p.shape[1])
    carried=blur(area,2.26)*ramp(.043,.23,t)
    initial=np.diff(p,axis=1)
    size=np.linalg.norm(initial,axis=2,keepdims=True)
    for iteration in range(turns):
        center=.5*(p[:,1:]+p[:,:-1])
        xy=front(center)
        observation=sample(field,xy*density+len(field)*.5)
        strength=np.linalg.norm(observation,axis=2)
        direction=line(observation)
        # Plane through the camera centre and the observed tangent.
        normal=direction[...,::-1]*[1.,-1.]
        n=unit(np.concatenate((normal,(normal*xy).sum(-1,keepdims=True)/1550.),axis=2))
        d=np.diff(p,axis=1)
        target=d-n*(d*n).sum(-1,keepdims=True)
        support=ramp(.22,.6,np.linalg.norm(target,axis=2)/np.maximum(.01,size[...,0]))
        confidence=ramp(.052,.33,strength)*support
        drift=(unit(target)*size-d)*confidence[...,None]
        # Integrate only changes in tangent. Remove the low-frequency
        # component of the displacement to retain the fitted 3D volume.
        integral=np.pad(np.cumsum(drift,axis=1),((0,0),(1,0),(0,0)))
        delta=blur(integral,.71)-blur(integral,8.35)
        moved=p-original+delta*(.85*carried)[...,None]
        length=np.linalg.norm(moved,axis=2)
        limit=14.5*np.sqrt(carried)
        p[:]=original+moved*np.minimum(1.,limit/np.maximum(.001,length))[...,None]


def fair(points):
    """Keep local arclength and remove small elbows introduced by steering."""
    p=points.copy()
    t=np.linspace(0,1,p.shape[1])
    weight=ramp(.04,.18,t)[None,1:-1,None]
    for _ in range(10):
        a,b=p[:,1:-1]-p[:,:-2],p[:,2:]-p[:,1:-1]
        left=np.linalg.norm(a,axis=2,keepdims=True)
        right=np.linalg.norm(b,axis=2,keepdims=True)
        kink=1.-(unit(a)*unit(b)).sum(2,keepdims=True)
        balance=abs(left-right)/np.maximum(.01,left+right)
        strength=np.maximum(ramp(.043,.235,kink),ramp(.36,.75,balance))
        p[:,1:-1]+=(b-a)*(.365*strength*weight)
    return p


def fit(s,p,locked,fine,stats):
    source=photo(s)
    if source is None:return
    field,clear,density,_=source
    available=~(locked|fine)
    start=p.copy()
    ids=np.flatnonzero(available)
    exposure=ramp(46.,10.,surface(p)[ids])
    active=exposure.max(1)>.08
    if not active.any():return
    ids=ids[active]
    piece=p[ids]
    steer(piece,field,density,exposure[active],turns=5)
    p[ids]=piece
    count=closer(s,p,available,clear,density)
    piece=p[ids]
    steer(piece,field,density,ramp(43.,8.,surface(p)[ids]),turns=4)
    p[ids]=piece
    edit=np.flatnonzero(available)
    p[edit]=fair(p[edit])
    residual=np.linalg.norm(p[edit]-start[edit],axis=2)
    stats['surfaceFlow']=dict(templeGuides=count,visible=len(ids),moved=int(np.count_nonzero(residual.max(1)>1.)),
            p90Mm=round(float(np.percentile(residual.max(1),90)),3))
    print('Portrait comb',stats['surfaceFlow'],flush=True)


def sample_tone(s,cloud):
    """Estimate a lock's pigment rank after removing the slowly varying light."""
    master=getattr(s,'master',None)
    if master is None or not getattr(s,"volume",None) or not s.volume.stats.get("surfaceFlow"):return
    g=master.points
    source=photo(s)
    if source is None:return
    field,clear,density,rgb=source
    channel=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('f')
    luma=np.log(channel+9.)
    chroma=np.ptp(rgb,axis=2)/np.maximum(19.,rgb.max(2))
    support=ramp(1.43,5.25,clear)*ramp(6.,21.,channel)*ramp(223.,145.,channel)
    def average(x,r):
        def low(y):return cv2.GaussianBlur(y,(0,0),r*density)
        return low(x*support)/np.maximum(.022,low(support))
    spec=ramp(.09,.27,average(chroma,9.)-average(chroma,.94))
    detail=average(luma,1.3)-average(luma,15.2)
    scalar=np.clip(detail/.52,-1.,1.)
    confidence=support*(1.-spec)*ramp(.072,.29,np.linalg.norm(field,axis=2))
    xy=front(g)*density+len(field)*.5
    opacity=sample(confidence,xy)
    light=sample(scalar,xy)
    samples=np.linalg.norm(np.gradient(g,axis=1),axis=2)
    weight=opacity*ramp(31.,3.,surface(g))*samples
    total=weight.sum(1)
    if np.count_nonzero(total>7.)<20:return
    rank=np.sum(light*weight,axis=1)/np.maximum(4.,total)
    ratio=ramp(4.,17.,total)
    median=np.median(rank[total>12.]) if np.any(total>12.) else 0.
    key=np.clip((rank-median)*1.84,-1.,1.)*ratio
    print('Lock tones',len(total),np.count_nonzero(abs(key)>.22),np.percentile(key,[2,98]).round(3))
    return key[cloud.ids]

def relax_surface(s,p,locked,stats):
    """Redistribute compressed samples where clearing the head bent a lock."""
    from hair_guides import sample as by_length
    angles=unit(np.diff(p,axis=1))
    cosines=(angles[:,:-1]*angles[:,1:]).sum(-1)
    ids=np.flatnonzero(~locked&(cosines.min(1)<.54))
    if not len(ids):return
    start=p[ids]
    q=start.copy()
    fraction=np.broadcast_to(np.linspace(0,1,p.shape[1]),q.shape[:2])
    for _ in range(3):
        q=by_length(q,fraction)
        q=fair(q)
        q=s.clear(q,.4,rooted=True)
    # A non-uniform sample is preferable to a sharper kink.
    axes=unit(np.diff(q,axis=1))
    improve=np.min((axes[:,:-1]*axes[:,1:]).sum(-1),axis=1)>cosines[ids].min(1)
    p[ids[improve],1:-1]=q[improve,1:-1]
    stats['surfaceFlow']['spaced']=int(improve.sum())
