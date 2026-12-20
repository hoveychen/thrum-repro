"""Cross-view attachment of fine, separated strokes to scalp-bound paths.

An isolated line has no reliable metric depth. Solve pairs first. When
only a single view supplies a stroke, constrain the missing coordinate
locally using the observed volume and the tangent at an existing guide.
"""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from base import unit,ramp
from hair_ridges import view_strokes
from hair_volume import rotate
from hair_guides import sample as arc
from hair_projection import extrapolate
from raster import sample


@dataclass
class Ray:
    view: int
    index: int
    points: np.ndarray
    width: float
    length: float
    score: float
    clearance: float

    @property
    def axis(self):
        return 2 if self.view%2 else 0

    @property
    def depth(self):
        return 2-self.axis

    @property
    def key(self):
        return (self.view,self.index)


def rays(views):
    groups=[[],[]]
    masks=[]
    for v in views:
        strokes,mask=view_strokes(v)
        masks.append(mask)
        for i,s in enumerate(strokes):
            xy=(s.xy-v.offset)/v.scale*[1.,-1.]+rotate(v.origin,v.i)[:2]
            xy[:,0]*=[1.,-1.,-1.,1.][v.i]
            xy=arc(xy[None],np.linspace(0,1,39)[None])[0]
            groups[v.i%2].append(Ray(v.i,i,xy,s.width,s.length,s.score,float(s.clearance.max())))
    return groups,masks


def correspondence(groups,source,span):
    """Match projections without requiring identical 2D lengths.

    Orthogonal pairs share vertical motion. They also need to agree on a
    plausible departure point on the observed volume. A spare column per
    candidate gives the optimizer the option to abstain on every line.
    """
    across,side=groups
    if not across or not side:return []
    x=np.array([r.points for r in across])
    z=np.array([r.points for r in side])
    xy=x[:,:,1]
    zy=z[:,:,1]
    delta=xy[:,None,::3]-zy[None,:,::3]
    height=np.mean(np.abs(delta),axis=2)
    ai,bi=np.nonzero((height<.21*span)&(abs(delta[:,:,0])<.24*span)&(abs(delta[:,:,-1])<.29*span))
    if not len(ai):return []
    start=np.c_[x[ai,0,0],.5*(xy[ai,0]+zy[bi,0]),z[bi,0,0]]
    near=cKDTree(source).query(start,workers=3)[0]
    # Penalize pairs that see opposite sides of the head, or whose
    # height curves have different shapes after a small vertical shift.
    plane=np.array([1.,1.,-1.,-1.])
    direction_x=np.array([plane[r.view] for r in across])[ai]
    direction_z=np.array([plane[r.view] for r in side])[bi]
    behind=np.maximum(0,-start[:,0]*direction_z-.16*span)
    behind+=np.maximum(0,-(start[:,2]-np.median(source[:,2]))*direction_x-.31*span)
    structure=np.std(delta[ai,bi],axis=1)
    confidence=abs(np.log((np.array([r.width for r in across])[ai]+.042)/
                          (np.array([r.width for r in side])[bi]+.042)))
    observed=np.minimum(np.ptp(xy[ai],axis=1),np.ptp(zy[bi],axis=1))
    quality=height[ai,bi]*.45+near*.74+behind*.55+structure*.81+confidence*2.7
    quality+=.095*span*ramp(.28*span,.046*span,observed)
    cost=np.full((len(x),len(z)+len(x)),span*.22)
    cost[ai,bi]=quality
    a,b=linear_sum_assignment(cost)
    matches=[]
    for i,j in zip(a,b):
        if j>=len(z) or cost[i,j]>=.219*span:continue
        r,t=across[i],side[j]
        p=np.c_[x[i,:,0],(xy[i]+zy[j])*.5,z[j,:,0]]
        matches.append((r,t,p,float(cost[i,j])))
    return matches


class Attachments:
    """Index the existing rooted paths once in space and each projection."""
    def __init__(self,s,p,free,fine):
        self.p=p
        i,j=np.nonzero(np.broadcast_to(~free[:,None],p.shape[:2]))
        ok=j>=1
        # hug_hairline lays the first 35 mm of an edge guide on the skin.
        # A measured tail anchored there leaves the mass at the hairline
        # and hangs over bare forehead as a long, separate wisp.
        from hair_anchors import border_distance
        arc=np.cumsum(np.c_[np.zeros(len(p)),np.linalg.norm(np.diff(p,axis=1),axis=2)],axis=1)
        ok&=~((border_distance(s,p[:,0])<12.)[i]&(arc[i,j]<35.))
        self.i,self.j=i[ok],j[ok]
        self.q=p[self.i,self.j]
        self.direction=unit(self.q-p[self.i,np.maximum(0,self.j-2)])
        self.travel=np.cumsum(np.c_[np.zeros(len(p)),np.linalg.norm(np.diff(p,axis=1),axis=2)],axis=1)
        self.fine=fine[self.i]
        self.tree=cKDTree(self.q)
        self.flat=[cKDTree(self.q[:,[h,1]]) for h in (0,2)]
        self.s=s

    def choose(self,ray,target,free):
        if target is None:
            cols=[ray.axis,1]
            tree=self.flat[ray.view%2]
            trace=ray.points
        else:
            cols=[0,1,2]
            tree=self.tree
            trace=target
        dist,loc=tree.query(trace[0],k=min(128,len(self.i)))
        ok=~free[self.i[loc]]
        loc,dist=loc[ok],dist[ok]
        if not len(loc):return
        tangent=unit(trace[5]-trace[0])
        score=dist+3.15*(1.-self.direction[loc][:,cols]@tangent)+.9*(~self.fine[loc])
        score+=np.minimum(4.5,self.travel[self.i[loc],self.j[loc]]*.031)
        if target is None:
            # Favour a visible anchor. The opposing side of the scalp
            # can project to exactly the same line.
            facing=[1.,1.,-1.,-1.][ray.view]
            depth=(self.q[loc,ray.depth]-self.s.center[ray.depth])*facing
            score+=.20*np.maximum(0,-depth)+.023*(max(depth)-depth)
        k=score.argmin()
        if dist[k]>min(.29*self.s.ipd,6.+ray.length*.42):return
        idx=loc[k]
        i,j=self.i[idx],self.j[idx]
        start=self.q[idx]
        if target is None:
            target=np.zeros((len(trace),3))
            target[:,cols]=trace
            # Only propagate a measured tangent for a short arc. Beyond
            # it the inferred depth uncertainty would grow unbounded.
            length=np.cumsum(np.r_[0,np.linalg.norm(np.diff(trace,axis=0),axis=1)])
            slope=self.direction[idx,ray.depth]
            target[:,ray.depth]=start[ray.depth]+extrapolate(length,slope)
        return int(i),int(j),target


def connect(p,j,tail):
    """Use a short tangent bridge, retain the original scalp attachment."""
    m=len(p)
    before=p[:j+1]
    length=np.cumsum(np.r_[0,np.linalg.norm(np.diff(tail,axis=0),axis=1)])
    offset=before[-1]-tail[0]
    step=min(length[-1]*.50,7.+np.linalg.norm(offset)*.78)
    lifted=tail+offset*(1.-ramp(0,step,length))[:,None]
    raw=np.vstack((before,lifted[1:]))
    q=arc(raw[None],np.linspace(0,1,m)[None])[0]
    transition=len(before)-1
    dist=np.linalg.norm(q-before[transition],axis=1)
    mix=np.exp(-.5*(dist/8.)**2)
    q+=(gaussian_filter1d(q,.94,axis=0,mode='nearest')-q)*mix[:,None]
    q[0]=p[0]
    return q


def relax(paths,ids):
    """Damp tight corners at occlusions, with a consistent width in millimetres."""
    for i in ids:
        p=paths[i]
        step=np.linalg.norm(np.diff(p,axis=0),axis=1)
        length=step.sum()
        if length<4.:continue
        # Reparameterise in distance. Uniform station smoothing otherwise
        # straightens a long lock much more than a short one beside it.
        n=max(12,round(length))
        q=arc(p[None],np.linspace(0,1,n)[None])[0]
        extended=np.pad(q,((15,15),(0,0)),mode='reflect',reflect_type='odd')
        smooth=gaussian_filter1d(extended,4.25,axis=0)[15:-15]
        delta=smooth-q
        move=delta/np.maximum(1.,np.linalg.norm(delta,axis=1,keepdims=True)/1.8)
        corrected=arc((q+.86*move)[None],np.linspace(0,1,len(p))[None])[0]
        p[1:-1]=corrected[1:-1]


def local_transition(s,p,root,side,ref,free,fine):
    """Keep local guides for shorter hairs feeding a thin primary stroke.

    Where all nearby guides were reserved by measured locks, a carrier
    on the far side of the pinna would otherwise drive the short fringe.
    """
    front,back,top,radius=s.ears.at(side)
    aim=ref[0]
    distance=np.linalg.norm(root-aim,axis=1)
    near=(distance<.335*s.ipd)&(root[:,2]>front-2.)&(root[:,1]<top+12.)&~free
    if near.sum()<4:return []
    j=np.flatnonzero(near)[np.argsort(distance[near])]
    # Keep one representative for each nonoverlapping neighbourhood.
    picked=[]
    for i in j:
        if picked and np.linalg.norm(root[picked]-root[i],axis=1).min()<8.:continue
        if root[i,1]>top+2.:continue
        picked.append(int(i))
    for i in picked:
        free[i]=True
        fine[i]=True
        tail=ref[ref[:,1]<root[i,1]-2.]
        if len(tail)<6:continue
        # A local transition joins the same observed sweep. It releases
        # before the thin free tail and does not add to its optical width.
        n=max(6,np.searchsorted(-tail[:,1],-(ref[0,1]-.33*s.ipd)))
        q=np.vstack((root[i],tail[:n]))
        w=ramp(0,1,np.linspace(0,1,len(q)))[:,None]
        q+=(root[i]-tail[0])*(1.-w)
        q[0]=root[i]
        p[i]=arc(q[None],np.linspace(0,1,p.shape[1])[None])[0]
    return picked


def portrait_lines(s,p,photos,side_rays,index,observed,free,fine):
    """Place lines revealed by the portrait on the near or far side of the ear.

    Interpolate depth only within the observed profile at the appropriate
    side of the pinna. A strand emerging from behind the lobe needs a
    different 3D attachment from one splitting off a lock in front.
    """
    rng=np.random.default_rng(s.cfg['seed']+8142)
    m=p.shape[1]
    for side,ref,lines,report,offset in photos:
        front,back,top,radius=s.ears.at(side)
        bank=[x for x in side_rays if x.view==(1 if side>0 else 3)]
        rear=[x.points for x in bank if back-.57*s.ipd<x.points[0,0]<back and
              x.points[-1,1]<x.points[0,1]-12. and x.points[0,1]<top]
        behind=np.median([line[0,0] for line in rear]) if rear else back-8.
        used=[]
        chosen=[]
        for k,(xy,width,length) in enumerate(lines):
            if len(chosen)>=min(30,len(p)//47):break
            shape=arc(xy[None],np.linspace(0,1,51)[None])[0]
            start=shape[0]
            xx=np.interp(-shape[:,1],-ref[:,1],ref[:,0])
            zz=np.interp(-shape[:,1],-ref[:,1],ref[:,2])
            delta=side*(shape[:,0]-xx/(1.-zz/1550.))
            far=(start[1]<ref[0,1]-34. or
                 (start[1]<ref[0,1]-14. and np.median(delta[:8])<-2.6))
            if start[1]>top+1. and shape[-1,1]>top-8.:continue
            # One uncertain trace may not grow a new branch outside the
            # head without at least some profile support behind the ear.
            if far and not rear:continue
            if far:
                # Choose a profile with compatible visible heights.
                match=min(rear,key=lambda t:abs(t[0,1]-start[1])+.8*abs(t[-1,1]-shape[-1,1]))
                z=match[:,0]
                z=np.interp(np.linspace(0,1,len(shape)),np.linspace(0,1,len(z)),z)
                z+=rng.uniform(-4.2,4.2)
            else:
                z=zz+rng.uniform(-3.2,3.2)
            curve=np.c_[shape*(1.-z[:,None]/1550.),z]
            if used and np.min(np.median(np.linalg.norm(np.asarray(used)-curve[None],axis=-1),axis=1))<1.38:
                continue
            if far:
                # Where a section is occluded, follow the closest end of
                # a measured profile back to the main body of the hair.
                anchor=curve[0].copy()
                anchor[0]=side*min(radius*.80,abs(anchor[0]))
                anchor[1]=max(anchor[1],match[0,1])
                anchor[2]=min(behind,match[0,0])
                if np.linalg.norm(anchor-curve[0])>3:
                    prefix=np.linspace(anchor,curve[0],13,endpoint=False)
                    combined=np.vstack((prefix,curve))
                else:combined=curve
            else:
                # A line splitting at mid-height first shares the measured
                # path with the dominant lock. Suppress a false second stem.
                before=ref[ref[:,1]>curve[0,1]+3.]
                if len(before)>4:
                    gap=curve[0]-before[-1]
                    before=before+gap*ramp(0,1,np.linspace(0,1,len(before)))[:,None]
                    combined=np.vstack((before[:-1],curve))
                else:combined=curve
            source=Ray(0,k,shape,width,length,0.,0.)
            found=index.choose(source,combined,free)
            if found is None:continue
            i,j,tail=found
            if far:
                # The rear lock can emerge low down from an occluded
                # anchor. Keep the hidden section short and continuous.
                rank=np.linalg.norm(p[:,0]-tail[0],axis=1)
                rank[free]=np.inf
                if rank.min()<25.:
                    i,j=int(rank.argmin()),0
                    tail=gaussian_filter1d(tail,2.7,axis=0,mode='nearest')
            else:
                # Prefer short, genuine temple paths to long guides that
                # only pass the same projected location.
                row=p[:,0]
                rank=np.linalg.norm(row-tail[0],axis=1)
                rank+=np.maximum(0.,front-row[:,2])*2.
                rank[free]=np.inf
                if rank.min()<23.:
                    i,j=int(rank.argmin()),0
            q=connect(p[i],j,tail)
            if (np.linalg.norm(s.clear(q,.6)-q,axis=1)>5.).mean()>.26:continue
            p[i]=q
            observed[i]=int(np.clip(round(1000.*width/s.cfg['diameterUm']),1,6))
            free[i]=fine[i]=True
            used.append(curve)
            chosen.append((i,k,bool(far)))
        report['secondary']=chosen


def eye_clearance(s):
    """A lone side stroke has no measured lateral position.

    Check projections through a clear eye against both frontal images.
    Preserve foreground locks when either reference supports them.
    """
    from portrait_capture import photographic
    if not photographic(s.source):return
    from hair_reconstruction import portrait,front
    _,area,center,scale,kind=portrait(s,s.source)
    if kind not in ('mask','cropped mask'):return
    import cv2
    distance=cv2.distanceTransform((~area).astype('B'),cv2.DIST_L2,5)/scale
    def unsupported(path,view,gap):
        x,y=front(path).T/s.ipd
        inside=((abs(x)-.5)/.29)**2+(y/.19)**2<1.
        use=inside&(path[:,2]>.065*s.ipd)
        if not use.any():return False
        xy=front(path[use])*[scale,-scale]+center
        coords=view.xy(path[use])[0]
        blank=(sample(distance,xy)>.048*s.ipd)&(sample(gap,coords)>.048*s.ipd)
        return blank.sum()>=2
    return unsupported


def profile_depth(path,span,views,masks):
    """Constrain single-view tails to the visible side of the coiffure.

    The far temple can be fully covered even when the near ear is exposed.
    Search only the unobserved depth axis. Move a free tip smoothly while
    preserving the silhouette seen in the original front or rear view.
    """
    x=path[:,0]/span
    if np.min(abs(x))<.79 or np.ptp(np.sign(x))!=0:return path
    index=1 if x.mean()>0 else 3
    view=views[index]
    source=masks[index]
    phase=np.linspace(0,1,len(path))
    def errors(stack):
        gap=sample(source,view.xy(stack)[0])
        return ramp(.035,.18,gap/span)
    if np.mean(errors(path))<.23:return path
    offsets=np.linspace(-.76,.76,69)
    layer=path[None]+(span*offsets[:,None]*ramp(0,.63,phase))[...,None]*[0.,0.,1.]
    error=errors(layer).mean(1)
    cost=error+.34*abs(offsets)
    i=int(cost.argmin())
    if error[i]>.33:return None
    return layer[i]


def over_pinna(s,q,depth=14.,count=3):
    """True when a path hangs across the outer face of the ear.

    The hair-only photographs contain no ear. A lock falling from the
    temple in a profile can therefore be placed straight over the pinna,
    where it hides the ear the portrait shows uncovered. Test the box of
    the fitted ear on the side of the tip, within depth of its outer rim.
    """
    side=1. if q[-1,0]>0 else -1.
    box=s.ears.bounds[int(side>0)]
    x,y,z=np.asarray(q).T
    inside=(x*side>abs(box[:,0]).max()-depth)&(y>box[0,1])&(y<box[1,1]-4.)
    inside&=(z>box[0,2])&(z<box[1,2])
    return int(inside.sum())>=count


def fit_tails(s,p,data,views,observed,fine,free,stats,measurements=None,photos=()):
    """Continue existing guides where the photographs support distinct tips."""
    if not views:return
    groups,masks=measurements if measurements is not None else rays(views)
    occludes=eye_clearance(s)
    pairs=correspondence(groups,data[:,:3],s.ipd)
    index=Attachments(s,p,free,fine)
    portrait_lines(s,p,photos,groups[1],index,observed,free,fine)
    rejected={}
    accepted=[]
    tips=[]
    used=set()
    n=len(p)
    budget=min(round(.085*n),int(s.cfg['flyaways']*1.35*n))
    count=0
    def add(ray,other,target):
        nonlocal count
        if ray.key in used or count>=budget:return
        pair=other is not None
        if ray.axis==0 and ray.length>.46*s.ipd:
            for side,ref,_,_,offset in photos:
                if side*ray.points[0,0]<.93*s.ipd:continue
                intersects=(ray.points[:,1]<ref[0,1]+8.)&(ray.points[:,1]>ref[-1,1]-12.)
                if intersects.mean()>.62 and abs(ray.points[-1,1]-ref[-1,1])<.52*s.ipd:
                    # The concept supplied a higher quality measurement
                    # of this lock, including the depth of its profile.
                    if pair and other.points[0,0]>s.ears.at(side)[1]:used.add(other.key)
                    return 'portrait'
        # A long stroke crossing an otherwise blank view needs a second
        # observation. Sparse short flyaways can use a local depth prior.
        if not pair and (ray.length<9. or ray.clearance<3.1 or ray.score<3.4):return 'weak'
        chosen=index.choose(ray,target,free)
        if chosen is None:return 'noAnchor'
        i,j,tail=chosen
        if occludes and not pair and ray.axis==0:
            tail=profile_depth(tail,s.ipd,views,masks)
            if tail is None:return 'unsupportedProfile'
        if not pair and ray.clearance>.22*s.ipd:
            support=[]
            for view,mask in zip(views,masks):
                if view.i%2==ray.view%2:continue
                q,_=view.xy(tail)
                support.append(sample(mask,q))
            if np.mean(np.min(support,axis=0)>12.)>.50:return 'noDepth'
        if len(tips):
            error=np.linalg.norm(np.asarray(tips)-tail[None,::5],axis=2)
            if np.min(np.median(error,axis=1))<2.1:return 'duplicate'
        clear=s.clear(tail,.7)
        displacement=np.linalg.norm(clear-tail,axis=1)
        if np.mean(displacement>3.5)>.26 or np.max(displacement)>15.:return 'occluded'
        q=connect(p[i],j,clear)
        if occludes and not pair and ray.axis==2 and occludes(q,views[0],masks[0]):
            return 'unsupportedEyeCrossing'
        # Discard an abrupt reversal when the apparent attachment is
        # actually the crossing of two independent locks.
        bend=unit(np.diff(q,axis=0))
        if (bend[1:]*bend[:-1]).sum(1).min()<-.42:return 'turn'
        if over_pinna(s,q):return 'overEar'
        w=(ray.width*other.width)**.5 if pair else ray.width
        amount=round(w*1000./s.cfg['diameterUm']*(1.17 if pair else .75))
        amount=int(np.clip(amount,1,13 if pair else 4))
        p[i]=q
        free[i]=fine[i]=True
        observed[i]=amount
        tips.append(tail[::5])
        sources=[ray.key]
        if pair:sources.append(other.key)
        used.update(sources)
        # Record where the measured end leaves its carrier. Station count
        # alone would be identical for every resampled 2D observation.
        end=np.linalg.norm(np.diff(clear,axis=0),axis=1).sum()
        length=np.linalg.norm(np.diff(q,axis=0),axis=1).sum()
        release=float(np.clip(1.-end/max(.001,length),0.,1.))
        accepted.append((i,sources,round(release,4),round(w,3)))
        count+=1
    for a,b,target,cost in sorted(pairs,key=lambda t:-(t[0].score+t[1].score)):
        result=add(a,b,target)
        if result:rejected[result]=rejected.get(result,0)+1
    paired=len(accepted)
    for ray in sorted(groups[0]+groups[1],key=lambda t:-t.score):
        result=add(ray,None,None)
        if result:rejected[result]=rejected.get(result,0)+1
    stats['separateStrokes']=dict(detected=[sum(r.view==i for r in groups[i%2]) for i in range(4)],
                                  candidatePairs=len(pairs),matched=paired,anchored=count-paired,
                                  strands=int(sum(observed[a[0]] for a in accepted)),rejections=rejected,
                                  guides=accepted)
    return groups,masks
