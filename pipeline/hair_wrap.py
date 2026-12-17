"""Recognize and follow transverse locks at a measured constriction.

Two profiles locate the throat. To distinguish an exposed wrap from
straight gathered hair we also require a change in the measured texture
direction in a third view. All dimensions below are local to the throat.
"""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import unit,ramp
from hair_orientation import image_field
from hair_guides import sample as arc
from raster import sample


@dataclass
class Band:
    frame: np.ndarray
    indices: list
    angles: np.ndarray
    radius: np.ndarray
    axial: np.ndarray
    response: np.ndarray
    middle: np.ndarray
    extent: np.ndarray
    agreement: np.ndarray

    def position(self,center,angle,along,rise=0.):
        x,y,z=self.frame
        distance=np.interp(angle,self.angles,self.radius)+rise
        normal=np.sin(angle)[...,None]*x+np.cos(angle)[...,None]*y
        return center+distance[...,None]*normal+along[...,None]*z


def coordinates(neck,origin):
    """Build a local cross section with zero angle toward the most exposed view."""
    axis=neck.axis
    outer=neck.center[axis]>origin[axis]
    lateral=2-axis
    x=np.eye(3)[lateral]
    y=np.cross(neck.tangent,x)
    if (y[axis]>0)!=outer:y=-y
    face=(1 if outer else 3) if axis==0 else (0 if outer else 2)
    return np.stack((x,y,neck.tangent)),[face,0 if lateral==2 else 1,2 if lateral==2 else 3]


def profile(neck,source,frame,angles):
    """Estimate the radius around the section from a thin slice through the scan."""
    w=neck.width
    p=(source-neck.throat)@frame.T
    r=np.linalg.norm(p[:,:2],axis=1)
    keep=(abs(p[:,2])<w*.18)&(r>.26*w)&(r<.79*w)
    r=r[keep]
    a=np.arctan2(p[keep,0],p[keep,1])
    radius=np.full(len(angles),.5*w)
    if len(r)>28:
        for i,t in enumerate(angles):
            local=r[np.cos(a-t)>.944]
            if len(local)>3:radius[i]=np.percentile(local,48)
        radius=gaussian_filter1d(radius,len(angles)*.047)
    return np.clip(radius,.39*w,.61*w)


def observe(views,masks,neck,source):
    frame,idx=coordinates(neck,views[0].origin)
    x,y,z=frame
    w=neck.width
    angles=np.linspace(-2.6,2.6,121)
    axial=w*np.linspace(-.65,.65,81)
    radii=profile(neck,source,frame,angles)
    normal=x*np.sin(angles)[:,None]+y*np.cos(angles)[:,None]
    surface=neck.throat+normal*radii[:,None]
    grid=surface[None]+axial[:,None,None]*z
    support=[]
    weights=[]
    votes=[]
    for i in idx:
        view=views[i]
        uv,_=view.xy(grid)
        # Work only in a local crop to avoid a whole-image tensor for each
        # detected region. Ignore the outline against the background.
        start=np.maximum(0,np.floor(uv.min((0,1))-23)).astype(int)
        end=np.minimum(view.color.shape[1::-1],np.ceil(uv.max((0,1))+24)).astype(int)
        if np.any(end-start<15):return
        roi=np.s_[start[1]:end[1],start[0]:end[0]]
        inside=masks[i][roi]<-1.
        field=image_field(view.color[roi],inside)
        tangent=unit(np.gradient(uv,axis=1))
        a,b=np.moveaxis(tangent,-1,0)
        along=np.stack((a*a-b*b,2*a*b),axis=2)
        evidence=sample(field,uv-start)
        # Reject foreshortened faces when voting for a transverse direction.
        facing=view.xy(neck.throat+normal)[1]-view.xy(neck.throat[None])[1]
        weight=np.maximum(facing,0.)**3
        if weight.max()<.05:return
        weight=weight/weight.max()
        vote=np.sum(evidence*along,axis=2)
        support.append(vote@weight/weight.sum())
        weights.append(weight)
        votes.append(vote*weight)
    response=np.sum(votes,axis=0)/np.maximum(.05,np.sum(weights,axis=0))
    agreement=np.asarray(support)
    fitted=detect(axial,angles,agreement,response,w)
    if fitted is None:return
    middle,extent=fitted
    return Band(frame,idx,angles,radii,axial,response,middle,extent,agreement)


def detect(axial,angles,agreement,response,width):
    """Require a bounded transverse peak supported by two camera axes."""
    norm=axial/width
    center=np.abs(norm)<.22
    outer=np.abs(norm)>.48
    lead=agreement[0]
    side=agreement[1:].mean(0)
    if (np.mean(lead[center])<.115 or np.mean(side[center])<.025 or
            np.mean(lead[center])-np.mean(lead[outer])<.16 or
            np.mean(side[center])-np.mean(side[outer])<.12):return
    # Fit a smoothly changing band through the positive texture evidence.
    score=np.maximum(0.,response-.058)*np.exp(-.5*(norm[:,None]/.285)**2)
    score=gaussian_filter1d(score,5.3,axis=1)
    if score.sum()<1.e-6:return
    distribution=np.cumsum(score+.014*np.exp(-.5*(norm[:,None]/.16)**2),axis=0)
    distribution/=distribution[-1:]
    lo,mid,hi=[axial[np.argmax(distribution>=q,axis=0)] for q in (.115,.50,.885)]
    middle=gaussian_filter1d(.56*mid+.22*(lo+hi),6.4)
    extent=gaussian_filter1d(hi-lo,8.).clip(.16*width,.61*width)
    reliable=abs(angles)<1.72
    return tuple(np.interp(angles,angles[reliable],a[reliable]) for a in (middle,extent))


def draw(views,neck,band):
    """Project measured transverse coverage into the three supporting images."""
    import cv2
    frames=[]
    for i in band.indices:
        v=views[i]
        img=v.color.copy()
        uv=v.xy(neck.throat[None])[0][0]
        u=band.angles
        normal=np.sin(u)[:,None]*band.frame[0]+np.cos(u)[:,None]*band.frame[1]
        visible=(v.xy(neck.throat+normal)[1]-v.xy(neck.throat[None])[1])>.17
        for fraction in [-.5,0,.5]:
            p=band.position(neck.throat,u,band.middle+band.extent*fraction)
            curve=v.xy(p)[0]
            line=np.rint(curve[visible]).astype('i')
            cv2.polylines(img,[line],False,(104,245,219) if fraction==0 else (255,209,127),1,cv2.LINE_AA)
        x,y=np.clip(np.rint(uv).astype(int)-170,0,np.array(img.shape[1::-1])-340)
        frames.append(img[y:y+340,x:x+340])
    return np.hstack(frames)


def route(p,free,neck,band):
    """Continue existing locks along the supported arc and tuck their free ends.

    The hidden side is underdetermined. Use a short continuation under
    the visible hair, never a closed loop or a detached accessory.
    """
    w=neck.width
    local=(p-neck.throat)@band.frame.T
    along=local[:,:,2]
    radial=np.linalg.norm(local[:,:,:2],axis=2)
    d=np.linalg.norm(local,axis=2)
    has_cross=(d.min(1)<.64*w)&~free
    rows=np.flatnonzero(has_cross)
    if len(rows)<20:return []
    q=p[rows]
    r=radial[rows]
    angle=np.arctan2(local[rows,:,0],local[rows,:,1])
    middle=np.interp(angle,band.angles,band.middle)
    radius=np.interp(angle,band.angles,band.radius)
    width=np.interp(angle,band.angles,band.extent)
    # Reserve room for the visible outer layer while keeping the roots and
    # already formed distal turns outside this short section unchanged.
    influence=ramp(.54*w,.04*w,np.maximum(0.,abs(along[rows]-middle)-width*.46))
    influence*=ramp(1.31*w,.86*w,r)*ramp(0,5,np.arange(p.shape[1]))
    hit=np.maximum(0.,r-radius+np.minimum(.24*w,7.))
    shift=unit(local[rows,:,:2])*(hit*influence)[...,None]
    p[rows]-=gaussian_filter1d(shift,.8,axis=1,mode='nearest')@band.frame[:2]

    length=np.cumsum(np.c_[np.zeros(len(q)),np.linalg.norm(np.diff(q,axis=1),axis=2)],axis=1)
    first=np.argmax(d[rows]<.59*w,axis=1)
    length0=length[np.arange(len(q)),first]
    # Sample guide density from the bundle at this very neck.
    number=min(len(rows)//5,max(8,round(len(rows)*np.median(band.extent)/w*.19)))
    chosen=set()
    used=[]
    heading=unit(np.gradient(q,axis=1))
    for k in range(number):
        sign=1 if k%2 else -1
        fraction=(k*.6180339887498949+.5)%1.-.5
        focus=sign*.59*(1.-abs(2*fraction))
        t=band.angles*sign
        curve=(band.middle+band.extent*fraction)[::sign]
        # The path bends inward at both occlusions under the measured
        # surface. A shallow offset separates adjacent plies of the lock.
        rise=w*(.04+focus*.035-.048*abs(fraction*2.)**2)
        depth=rise-w*.24*ramp(1.86,2.60,abs(t))
        path=band.position(neck.throat,t,curve,depth)
        # Match the inward transition to a strand with compatible
        # position and direction. Leave enough distance to turn.
        target=path[0]
        distance=np.linalg.norm(q-target,axis=2)
        toward=unit(path[6]-path[0])
        cost=distance+.17*w*(1.-heading@toward)+.53*abs(length-length0[:,None]+.23*w)
        cost[(length<.45*w)|(length>length0[:,None]+.44*w)]=np.inf
        if chosen:cost[list(chosen)]=np.inf
        i,j=np.unravel_index(cost.argmin(),cost.shape)
        if cost[i,j]>1.41*w:break
        chosen.add(i)
        guide=rows[i]
        prefix=p[guide,:j+1]
        # Smooth in physical distance rather than in station number.
        tucked=neck.throat+.19*w*band.frame[2]+(path[-1]-neck.throat)*.45
        route=np.vstack((prefix,path,tucked))
        dense=arc(route[None],np.linspace(0,1,321)[None])
        blend=gaussian_filter1d(dense,3.8,axis=1,mode='nearest')
        final=arc(blend,np.linspace(0,1,p.shape[1])[None])[0]
        final[0]=p[guide,0]
        p[guide]=final
        used.append(int(guide))
    return used
