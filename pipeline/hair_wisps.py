"""Use isolated side and frontal observations to recover thin hanging locks.

Coarse reconstruction can miss an entire narrow strand or join it to the
ear. This module tests for a visible opening, registers it, and pairs
measured line centres by height. Occluded ears supply no correspondence.
"""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import unit,ramp
from raster import sample,raster


def weight_map(rgb):
    return cv2.GaussianBlur((255.-rgb.mean(2)).astype('f')/255.,(0,0),1.25)


def opening(s,view,side):
    """Match the pinna and a band of upper scalp to gaps in the observed silhouette."""
    front,back,top,radius=s.ears.at(side)
    ear=s.ears.bounds[int(side>0)]
    center=ear.mean(0)
    # Work in local millimetres, with image right always toward the nape.
    def xy(p):
        return np.stack((center[2]-p[:,2],center[1]-p[:,1],p[:,0]*side),axis=1)
    width=112
    k=1.5
    points=xy(s.v)*[k,k,1]+[width//2,width//2,0]
    pin=s.tri[s.ears.pinna]
    pin=pin[(side*s.v[pin,0].mean(1)>0)]
    hit=raster(points,pin,width)[0]>=0
    dist=cv2.distanceTransform((~hit).astype('uint8'),cv2.DIST_L2,5)/k
    x=np.arange(width)-width//2
    # The upper helix and the open space immediately below it are much more
    # informative than the lobe or the cheek.
    above=ramp(16.,-7.,x[:,None]/k)
    clear=hit*above
    covered=(~hit)*ramp(1.7,5.6,dist)*ramp(14.,8.,dist)*above
    r=round(s.ipd*.58*k)
    y,z=np.mgrid[-r:width+r,-r:width+r]
    p=np.stack((y*0,center[1]-(y-width//2)/k,center[2]-(z-width//2)/k),-1)
    img=weight_map(view.color)
    observed=sample(img,view.xy(p)[0])
    solid=ramp(.048,.48,observed).astype('f')
    def vote(region):
        template=(region/region.sum()).astype('f')
        return cv2.matchTemplate(solid,template,cv2.TM_CCORR)
    occlusion=vote(clear)
    crown=vote(covered)
    shift=np.arange(-r,r+1)/k
    prior=np.hypot(shift[None,:],shift[:,None]*1.3)/s.ipd
    value=.75*crown-1.42*occlusion-.39*prior
    i,j=np.unravel_index(value.argmax(),value.shape)
    # A fully covered ear must not pull the hair away from the head.
    visible=occlusion[i,j]<.18 and crown[i,j]>.36 and prior[i,j]<.43
    # Source location minus the true ear. Convert points from the source
    # to the actor by subtracting this vector.
    offset=np.array([0.,-shift[i],-shift[j]]) if visible else np.zeros(3)
    return offset,dict(visible=bool(visible),occlusion=round(float(occlusion[i,j]),3),
                       upperCoverage=round(float(crown[i,j]),3),offsetMm=offset.round(3).tolist())


def profiles(s,views):
    return [(side,view,*opening(s,view,side)) for side,view in ((1,views[1]),(-1,views[3]))]


def remap(s,p,records):
    """Move the observed aperture and surrounding locks smoothly together in 3D."""
    result=p.copy()
    for side,_,offset,stats in records:
        if not stats['visible']:continue
        origin=s.ears.bounds[int(side>0)].mean(0)+offset
        local=p-origin
        # The cheek side of the notch and narrow hanging filaments are
        # often fused to the wrong edge. Keep their longitudinal contour.
        d=(local[:,0]/26.)**2+(np.maximum(0,local[:,1])/39.)**2+(local[:,2]/47.)**2
        w=np.exp(-.5*d)
        result-=offset*w[:,None]
    return result


def detect(s,front,profile,side,offset):
    """Pair a thin, separated side stroke with a cluster in the frontal image."""
    ahead,back,top,radius=s.ears.at(side)
    row=np.arange(top+4.,-2.25*s.ipd,-1.)
    z=np.arange(back-3.,ahead+.96*s.ipd,1.)
    pts=np.empty((len(row),len(z),3))
    pts[:,:,0]=0
    pts[:,:,1]=row[:,None]
    pts[:,:,2]=z
    darkness=sample(weight_map(profile.color),profile.xy(pts+offset)[0])
    x=np.arange(radius*.59,radius*1.35,1.)*side
    pts=np.empty((len(row),len(x),3))
    pts[:,:,0]=x
    pts[:,:,1]=row[:,None]
    pts[:,:,2]=0
    frontal=sample(weight_map(front.color),front.xy(pts)[0])
    # Detect a faint ridge with no heavy body between it and the cheek.
    trace=[]
    old=None
    for i,(y,lateral,face) in enumerate(zip(row,darkness,frontal)):
        on=lateral>.042
        starts=np.where(np.diff(np.r_[0,on.astype(int),0])==1)[0]
        ends=np.where(np.diff(np.r_[0,on.astype(int),0])==-1)[0]
        options=[]
        for a,b in zip(starts,ends):
            if a<2 or b>=len(z)-1 or b-a>28:continue
            w=lateral[a:b]
            if w.sum()<.25 or w.sum()>11.:continue
            cz=float(np.average(z[a:b],weights=w))
            if cz<ahead-24. or cz>ahead+38.:continue
            options.append((w.sum(),cz))
        if not options or face.sum()<.23:continue
        if old is not None:
            options=[(w,c) for w,c in options if abs(c-old)<10.+abs(y-trace[-1][1])*.8]
            if not options:continue
        mass,cz=max(options)
        cx=float(np.average(x,weights=face**1.8))
        trace.append((cx,y,cz,mass))
        old=cz
    if len(trace)<30:return None
    samples=np.array(trace)
    # A line must be supported by both images over most of its height.
    parts=np.split(samples,np.nonzero(np.diff(samples[:,1])<-6.)[0]+1)
    a=max(parts,key=len)
    if len(a)<30 or a[0,1]<top-45. or a[-1,1]>top-55.:return None
    tail=a[a[:,1]<top-42.]
    if np.median(tail[:,3])>5.5:return None
    return gaussian_filter1d(a,2.4,axis=0,mode='nearest')


def enter_lock(ref,roots,t):
    """Interpolate each root into a descending stroke using its actual elevation.

    An arc-length fraction alone can pull the upper part of a long lock
    away from the face. Join in millimetres and preserve the photographed
    lateral slope at the end of the transition.
    """
    height=roots[:,1,None]*(1.-t)+ref[-1,1]*t
    base=np.stack([np.interp(-height,-ref[:,1],ref[:,k]) for k in (0,2)],axis=-1)
    span=roots[:,1]-ref[0,1]
    distance=np.linalg.norm(roots-ref[0],axis=1)
    end=np.clip(np.maximum(span+4.,1.02*distance),10.,25.)
    join=roots[:,1]-end
    loc=np.column_stack([np.interp(-join,-ref[:,1],ref[:,k]) for k in (0,2)])
    after=np.column_stack([np.interp(4.-join,-ref[:,1],ref[:,k]) for k in (0,2)])
    slope=(after-loc)*.25
    a=roots[:,[0,2]]
    direction=unit(loc-a)
    lead=.68*(loc-a)+.32*direction*np.minimum(end,distance)[:,None]
    u=np.clip((roots[:,1,None]-height)/end[:,None],0.,1.)[...,None]
    path=a[:,None]+(loc-a)[:,None]*u*u*(3.-2.*u)
    path+=u*(1.-u)**2*lead[:,None]-u*u*(1.-u)*(slope*end[:,None])[:,None]
    bound=np.where(u<1.,path,base)
    return np.stack((bound[:,:,0],height,bound[:,:,1]),axis=2)


def fit_ears(s,views,paths,roots,thin,free,stats,rng,observed):
    """Respond only to confirmed openings. Replace fused dangling strips with fine guides."""
    from hair_guides import sample as arc
    from scipy.interpolate import CubicSpline
    from hair_strokes import paired_path,surrounding
    if not views:return []
    details=[]
    records=profiles(s,views)
    stats['profileEdges']=[r[-1] for r in records]
    n,m,_=paths.shape
    t=np.linspace(0,1,m)
    length=np.linalg.norm(np.diff(paths,axis=1),axis=2).sum(1)
    strength=ramp(0,23,length[:,None]*t)
    before=paths.copy()
    paths+=(remap(s,before.reshape(-1,3),records).reshape(before.shape)-before)*strength[...,None]
    for side,view,offset,report in records:
        if not report['visible']:continue
        front,back,top,radius=s.ears.at(side)
        lower=detect(s,views[0],view,side,offset)
        # When a profile contains a notch, a thick fragment crossing it
        # belongs to another layer of the reconstruction. Stop there.
        x,y,z=paths.transpose(2,0,1)
        near=(x*side>radius-.56*s.ipd)&(z>back+3)&(y<top+2.)
        cover=sample(weight_map(view.color),view.xy(paths+offset)[0])
        over=(near&(cover<.26)&(z<front+2.))
        if lower is not None:
            over|=near&(y<top-14.)&(z>back+5.)
        # Keep the contour independent of the number of samples in a guide.
        over[:,:2]=False
        k=np.where(over.any(1),over.argmax(1),m)
        active=k<m
        ratio=np.maximum(3.2/np.maximum(length,1.),(k-1.6)/(m-1))
        if active.any():
            paths[active]=arc(paths[active],np.minimum(1,ratio[active,None])*t)
        thin[active&(length*ratio<22.)]=True
        report['trimmed']=int(active.sum())
        if lower is None:continue
        # Place these guides on actual temple triangles and let them leave
        # the face in front of the ear rather than turning over the pinna.
        ref,photo=paired_path(s,side,lower)
        height=ref[:,1]
        pin=s.v[np.unique(s.tri[s.ears.pinna])]
        pin=pin[pin[:,0]*side>0]
        # A lock beyond the outer rim may turn behind the front of the
        # ear. Only the local pinna can occlude its actual projected path.
        close=np.linalg.norm(ref[:,None,:2]-pin[None,:,:2],axis=2)<6.
        closest=np.max(np.where(close,pin[:,2],-200.),axis=1)
        ref[:,2]+=gaussian_filter1d(np.maximum(0.,closest+4.7-ref[:,2]),4.)
        ref=gaussian_filter1d(ref,1.9,axis=0,mode='nearest')
        distances=np.linalg.norm(roots-ref[0],axis=1)
        scores=distances+np.maximum(0.,ref[0,2]-roots[:,2])*1.45
        scores+=np.maximum(0.,top-13.-roots[:,1])*.91
        if photo is not None:
            from hair_tails import local_transition
            report['transition']=local_transition(s,paths,roots,side,ref,free,thin)
            scores[free]=np.inf
        width=(photo if photo is not None else lower)[:,3]
        size=np.clip(np.median(width[len(width)//3:]),.22,2.95)
        budget=max(3,round(1000.*size/(s.cfg['diameterUm']*.82)))
        number=min(9,max(2,round(budget/4.)))
        chosen=np.argsort(scores)[:number]
        chosen=chosen[(distances[chosen]<28.)&~free[chosen]]
        if not len(chosen):continue
        report.update(measuredLooseLengthMm=round(float(np.ptp(height)),2),looseGuides=len(chosen),
                      portrait=photo is not None,widthMm=round(float(size),2),strandCount=budget)
        tail=arc(ref[None],t[None])[0]
        target=enter_lock(ref,roots[chosen],t)
        noise=CubicSpline(np.linspace(0,1,5),rng.normal(size=(len(chosen),5,3)),axis=1)(t)
        width=np.interp(-tail[:,1],-(photo if photo is not None else lower)[:,1],width)
        # A small common clump at the ear can spread at the finer tips.
        target+=noise*(ramp(0,.16,t)*(.19+.28*width+.52*t*t))[None,:,None]
        target=arc(target,rng.uniform(.92,1.,(len(chosen),1))*t)
        paths[chosen]=target
        thin[chosen]=True
        free[chosen]=True
        observed[chosen]=budget//len(chosen)+(np.arange(len(chosen))<budget%len(chosen))
        if photo is not None:
            lines=surrounding(s,side,photo)
            details.append((side,ref,lines,report,offset))
            report.update(photoStrokes=len(lines),guides=chosen.tolist())
    return details
