"""Register a separate hair reconstruction to a fitted character in millimetres.

This stage has no style labels. A portrait constrains the outer silhouette,
the fitted growth chart constrains the hairline, and actual triangles bound
the inside. A scan is evidence for tracing, never a deliverable wig.
"""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from base import unit, ramp
from hair_fit import eyes, polar
from hair_segments import Surface
from raster import raster, sample


def contrast_domain(x,y,ipd):
    """Region where a dark pixel can vote for scalp hair without a mask."""
    return ((np.maximum(abs(x)/ipd,y/ipd)<2.57)&(y>-.17*ipd)&
            ((np.abs(x)>.89*ipd)|(y>.57*ipd)))


def portrait(s,d):
    """Estimate a confident, solid portrait region. Abstain on ambiguous contrast."""
    origin,span=eyes(d/'concept.points.json')
    im=cv2.imread(str(d/'concept.png'))
    scale=span/s.ipd
    y,x=np.ogrid[:im.shape[0],:im.shape[1]]
    x=(x-origin[0])/scale
    y=(origin[1]-y)/scale
    if (d/'hairmask.png').is_file():
        b,g,r=cv2.split(cv2.imread(str(d/'hairmask.png')))
        labels=(b>155)&(g<105)&(r>155)
        source='mask'
    else:
        grey=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        forehead=grey[(np.abs(x)<.41*s.ipd)&(y>.52*s.ipd)&(y<.71*s.ipd)]
        if not len(forehead):
            return im,None,origin,scale,'unavailable'
        cutoff=np.clip(np.median(forehead)*.46,36.,75.)
        labels=(grey<cutoff)&contrast_domain(x,y,s.ipd)
        source='contrast'
    closed=cv2.morphologyEx(labels.astype('uint8'),cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    n,cc,stats,_=cv2.connectedComponentsWithStats(closed)
    if n==1:return im,None,origin,scale,'unavailable'
    votes=np.bincount(cc[(abs(x)<.55*s.ipd)&(y>1.16*s.ipd)&(y<2.1*s.ipd)],minlength=n)[1:]
    if not votes.any():return im,None,origin,scale,'unavailable'
    best=1+int(np.argmax(votes))
    if (stats[best,-1]<.37*span**2 or stats[best,-1]>12*span**2 or
        stats[best,0]<=1 or stats[best,0]+stats[best,2]>=im.shape[1]-1):
        return im,None,origin,scale,'unavailable'
    if stats[best,1]<=1:
        # A close portrait can still constrain both sides and the part. Only
        # an explicit semantic mask can distinguish hair from a dark backdrop.
        if source!='mask':return im,None,origin,scale,'unavailable'
        source='cropped mask'
    return im,cc==best,origin,scale,source


def front(p,focus=1550.):
    return p[...,:2]*focus/(focus-p[...,2:])


def outline(mask,origin,scale,ipd):
    """Measure continuous radial intervals from above the eyes through the crown."""
    angles=np.linspace(-1.61,1.61,233)
    radius=np.linspace(.52,2.4,371)*ipd
    q=np.stack((np.sin(angles),np.cos(angles)),1)
    xy=q[:,None,:]*radius[None,:,None]+[0,.13*ipd]
    pixels=origin+xy*[scale,-scale]
    m=sample(mask.astype('f'),pixels)
    m[(pixels[...,1]<0)|(pixels[...,1]>mask.shape[0]-1)|
      (pixels[...,0]<0)|(pixels[...,0]>mask.shape[1]-1)]=0.
    m=cv2.GaussianBlur(m,(0,0),2.65,1.36)>.53
    dist=np.max(m*radius,axis=1)
    low=np.min(np.where(m,radius,3.*ipd),axis=1)
    return angles,dist,low


def border(s,v,f):
    """Measure growth transitions along rays, ignoring tiny fronds and holes."""
    a=np.linspace(-np.pi,np.pi,632,endpoint=False)
    b=np.linspace(.16,2.49,299)
    q=polar(*np.broadcast_arrays(a[:,None],b))
    p=q*s.axes
    start=s.center+2.86*p
    stop=s.center+.54*p
    hit,t=Surface(v,f).test(start,stop)
    d=np.sum((start+(stop-start)*t[...,None]-s.surface(q))*unit(p),axis=-1)
    exists=(hit>=0)&(d>-29.)
    mask=cv2.GaussianBlur(exists.astype('f'),(0,0),3.,1.7)
    line=b[np.argmax(np.cumsum(mask-.57,axis=1),axis=1)]
    return a,mask,line


def follow_edge(s,v,f,stats):
    a,mask,line=border(s,v,f)
    desired=s.limit(a)
    err=desired-line
    measurable=(mask.max(1)>.75)&(abs(err)<.42)
    # Large overhangs contain real locks. Avoid shortening them to the
    # scalp boundary. A recessed surface does need to reach it.
    weight=measurable*ramp(-.36,-.09,err)
    diff=gaussian_filter1d(err*weight,4,mode='wrap')/np.maximum(.60,gaussian_filter1d(weight,4,mode='wrap'))
    diff=np.clip(diff,-.17,.23)
    q=unit((v-s.center)/s.axes)
    az=np.arctan2(q[:,0],q[:,2])
    pole=np.arccos(q[:,1].clip(-1,1))
    near=np.interp(az,a,gaussian_filter1d(line,3,mode='wrap'),period=2*np.pi)
    dist=np.linalg.norm((v-s.center)/s.axes,axis=1)
    change=np.interp(az,a,diff,period=2*np.pi)
    change*=np.exp(-.5*((pole-near)/.355)**2)*ramp(1.70,1.17,dist)*ramp(0,.35,pole)
    stats['boundarySamples']=int(measurable.sum())
    stats['initialEdgeGapMm']=round(float(np.median(abs(err[measurable]))*np.mean(s.axes)),2) if np.any(measurable) else None
    return s.center+s.axes*dist[:,None]*polar(az,pole+change)


def cushion(s,v,margin):
    """Smoothly carry buried material outward, preserving the relief of locks."""
    p=unit((v-s.center)/s.axes)
    ray=unit(v-s.center)
    target=s.surface(p)
    height=np.sum((v-target)*ray,axis=1)
    # Smooth max avoids flattening the tips of folds that cross the skin.
    gap=np.logaddexp(0.,(margin-height)/2.45)*2.45
    return v+ray*(gap*ramp(-43.,-23.,height))[:,None]


def follow_outline(s,d,v,f,stats):
    _,mask,origin,scale,source=portrait(s,d)
    stats['outlineSource']=source
    if mask is None:return v
    angles,target,inside=outline(mask,origin,scale,s.ipd)
    size=928
    k=size/(5.2*s.ipd)
    pos=np.c_[front(v)*[k,-k]+size*.5,v[:,2]]
    hit,_,z=raster(pos,f,size)
    # Exclude the back inside the empty face of the wig.
    _,scan,inner=outline((hit>=0)&(z>s.center[2]-s.ipd*.78),np.full(2,size*.5),k,s.ipd)
    delta=target-scan
    valid=(abs(delta)<.42*s.ipd)&(target>.79*s.ipd)&(scan>.8*s.ipd)&(target<2.39*s.ipd)
    if source=='cropped mask':
        # Never shrink the scan to the top of a photograph. Remove clipped
        # rays before smoothing. Only the visible flanks can vote.
        limit=(origin[1]/scale-.13*s.ipd)
        clipped=target*np.cos(angles)>limit-.042*s.ipd
        stats['excludedCrownRays']=int(clipped.sum())
        valid&=~clipped
    stats['outlineSamples']=int(valid.sum())
    if not valid.any():return v
    stats['initialOutlineGapMm']=round(float(np.median(abs(delta[valid]))),2)
    w=gaussian_filter1d(valid.astype('f'),4.)
    correct=gaussian_filter1d(np.where(valid,delta,0.),4.)/np.maximum(.45,w)
    correct=np.clip(correct,-.18*s.ipd,.22*s.ipd)
    xy=front(v)-[0,.13*s.ipd]
    angle=np.arctan2(xy[:,0],xy[:,1])
    radius=np.linalg.norm(xy,axis=1)
    fraction=(radius-np.interp(angle,angles,inner))/np.maximum(np.interp(angle,angles,scan-inner),.29*s.ipd)
    effect=ramp(.02,.91,fraction)*ramp(2.16,1.54,abs(angle))
    if source=='cropped mask':
        # A partial frontal outline only constrains the part of the volume
        # it can see. Keep the rear silhouette tied to its isolated scan.
        effect*=ramp(-.72,.24,(v[:,2]-s.center[2])/s.ipd)
    shift=np.interp(angle,angles,correct)*effect
    v=v.copy()
    v[:,:2]+=unit(xy)*shift[:,None]
    return v


def regularize(v,goal,sigma):
    """Interpolate sparse displacements on a physical lattice to preserve small ridges."""
    origin=v.min(0)
    spacing=sigma*.42
    p=(v-origin)/spacing
    where=np.round(p).astype(int)
    grid=np.zeros((*tuple(where.max(0)+1),4),'f')
    np.add.at(grid,tuple(where.T),np.c_[goal-v,np.ones(len(v))])
    grid=gaussian_filter(grid,(sigma/spacing,)*3+(0,),mode='constant')
    grid[:,:,:,:3]/=np.maximum(grid[:,:,:,3:],1e-6)
    return v+np.stack([map_coordinates(grid[:,:,:,i],p.T,order=1,mode='nearest') for i in range(3)],axis=1)


def register(s,d,v,f,u,rgb):
    stats={}
    raw=v
    v=regularize(v,follow_edge(s,v,f,stats),.205*s.ipd)
    v=regularize(v,cushion(s,v,3.8),.166*s.ipd)
    v=regularize(v,follow_outline(s,d,v,f,stats),.140*s.ipd)
    v=regularize(v,cushion(s,v,1.05),.13*s.ipd)
    stats['medianDisplacementMm']=round(float(np.median(np.linalg.norm(v-raw,axis=1))),2)
    return v,f,stats


def refine_forehead(s,d,p,b,prior,angles):
    """Where the portrait exposes a forehead, intersect its inner edge with the fitted skin.

    A bang crossing the brows or a strong occlusion is image coverage, not
    evidence of growth. Keep the cropped scalp observations in those regions.
    """
    _,mask,origin,scale,source=portrait(s,d)
    if mask is None:return prior
    xy=origin+front(p)*[scale,-scale]
    known=sample(mask.astype('f'),xy)
    # Start near the fitted frontal silhouette and follow the surface toward the brow.
    frontmost=ramp(.22,.46,b)
    if source=='cropped mask':
        frontmost=frontmost*ramp(0.,.04*s.ipd*scale,xy[:,:,1])
    score=np.cumsum((known-.5)*frontmost,axis=1)
    samples=np.argmax(score,axis=1)
    rows=np.arange(len(p))
    guess=b[samples]
    height=p[rows,samples,1]/s.ipd
    confidence=ramp(.47,.80,height)*ramp(1.54,1.31,height)
    confidence*=ramp(.44,.16,abs(guess-prior))*ramp(1.27,.88,abs(angles))
    confidence*=ramp(5.,33.,score[rows,samples])
    # Side studies can disagree with the frontal one about the temples. When
    # the hair is combed back the portrait shows that edge directly.
    s.temples=None
    take=s.cfg.get('temples',0.)
    if take:
        s.temples=(take*ramp(0.,.14,height)*ramp(1.54,1.31,height)*ramp(1.36,1.20,abs(angles))*
                   ramp(5.,33.,score[rows,samples])*ramp(.55,.75,abs(angles))*(guess>prior))
        s.temples=gaussian_filter1d(s.temples,2.)
        confidence=np.maximum(confidence,s.temples)
        s.photo['observedTemples']=int(np.sum(s.temples>.6))
    confidence=gaussian_filter1d(confidence,2.)
    s.photo['observedForehead']=int(np.sum(confidence>.6))
    # Place the first sparse attachments slightly ahead of the fully dark edge.
    offset=s.cfg['hairlineMm']-1.6
    delta=confidence*(guess-prior-offset/np.mean(s.axes))
    if len(angles)>2 and np.allclose(angles,-angles[::-1]):
        # A hairline is close to bilaterally symmetric. A one-sided step in
        # the portrait is usually a loose strand, head pose or the mask, and
        # the gate above can admit it on one side only. Keep each correction
        # within what the mirrored spoke also supports.
        mirror=delta[::-1]
        bound=np.where(delta*mirror>0,abs(mirror),0.)
        if s.temples is not None:
            # Uneven side studies start each temple from a different place, so
            # equal corrections would leave a notch. Match the edge itself.
            reach=np.maximum((prior+delta)[::-1]-prior,0.)*(delta>0)
            bound=np.maximum(bound,s.temples*np.minimum(1.,2*s.temples[::-1])*reach)
        delta=np.clip(delta,-bound,bound)
    return prior+delta
