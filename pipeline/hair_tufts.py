"""Recover narrow, dense projections that a sparse ridge detector misses.

A small lock can be opaque enough to join the main silhouette, yet too
thin for the reconstruction mesh. Open its matte at a larger physical
scale. Require agreement from opposite cameras before assigning follicles.
"""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from base import unit,ramp
from hair_guides import sample as arc
from hair_ridges import matte
from hair_sections import medial_path
from hair_volume import rotate
from raster import sample


@dataclass
class Tuft:
    points: np.ndarray
    width: np.ndarray
    area: float
    length: float
    view: int

    @property
    def axis(self):
        return 2 if self.view%2 else 0


def projections(view,span):
    k=float(np.mean(view.scale))
    alpha,_=matte(view.color,k)
    broad=cv2.GaussianBlur(alpha,(0,0),k*.86)
    solid=broad>.37
    inside=cv2.distanceTransform(solid.astype('uint8'),cv2.DIST_L2,5)/k
    width=.106*span
    if np.max(inside)<width:return []
    outside=cv2.distanceTransform((inside<width).astype('uint8'),cv2.DIST_L2,5)/k-width
    fine=((outside>.68)&solid).astype('uint8')
    _,labels,stats,_=cv2.connectedComponentsWithStats(fine)
    result=[]
    pad=int(round(k*width*1.72))
    for j,(x,y,w,h,area) in enumerate(stats[1:],1):
        a=area/k**2
        if not .0075*span**2<a<.069*span**2:continue
        origin=np.maximum(0,(x-pad,y-pad))
        roi=np.s_[origin[1]:y+h+pad,origin[0]:x+w+pad]
        mask=labels[roi]==j
        gap=outside[roi]
        depth=inside[roi]
        if np.max(gap[mask])<.145*span or np.min(gap[mask])>1.3:continue
        # The endpoints are selected independently of the direction
        # in which a lock points or where on the head it is found.
        score=np.where(mask,gap+.42*depth,-1.e6)
        tip=score.argmax()
        junction=(gap>-.83*width)&(gap<1.)
        nearest=cv2.distanceTransform((~mask).astype('uint8'),cv2.DIST_L2,5)/k
        start=np.argmax(np.where(junction,depth-1.6*nearest-.23*gap,-1.e6))
        if depth.ravel()[start]<.10*width:continue
        ids=medial_path(depth,start,tip)
        if ids is None or len(ids)<8:continue
        rows,cols=np.unravel_index(ids,mask.shape)
        raw=np.c_[cols,rows]+origin
        path=gaussian_filter1d(raw.astype(float),1.2*k,axis=0,mode='nearest')
        length=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()/k)
        if length<.16*span or length>1.15*span:continue
        uv=arc(path[None],np.linspace(0,1,39)[None])[0]
        normal=unit(np.gradient(uv,axis=0))[:,::-1]*[1,-1]
        # Integrate only the contiguous part of each cross-section. The
        # nearest mass on the far side of a white gap is another lock.
        r=np.linspace(-width,width,65)
        acuity=sample(alpha,uv[:,None]+normal[:,None]*r[None,:,None]*k)
        valid=sample(broad,uv[:,None]+normal[:,None]*r[None,:,None]*k)>.19
        valid[:,:33]=np.logical_and.accumulate(valid[:,32::-1],axis=1)[:,::-1]
        valid[:,32:]=np.logical_and.accumulate(valid[:,32:],axis=1)
        weight=valid*acuity.clip(0.,1.)
        sections=weight.sum(1)*np.mean(np.diff(r))
        offset=(weight@r)/np.maximum(.05,weight.sum(1))
        uv+=normal*gaussian_filter1d(offset,2.4)[:,None]*.7
        section=gaussian_filter1d(sections,2.1)
        if not .025*span<np.median(section)<.18*span:continue
        xy=(uv-view.offset)/view.scale*[1.,-1.]+rotate(view.origin,view.i)[:2]
        xy[:,0]*=[1.,-1.,-1.,1.][view.i]
        result.append(Tuft(xy,section,float(a),length,view.i))
    return result


def confirmed(views,span):
    proposals=[projections(v,span) for v in views]
    for i in [0,1]:
        a,b=proposals[i],proposals[i+2]
        if not a or not b:continue
        def error(p,q):
            d=np.linalg.norm(p.points-q.points,axis=1)
            return np.median(d)+.21*abs(p.length-q.length)+.054*span*abs(np.log(p.area/q.area))
        cost=np.array([[error(p,q) for q in b] for p in a])
        full=np.c_[cost,np.full((len(a),len(a)),.076*span)]
        for row,col in zip(*linear_sum_assignment(full)):
            if col<len(b) and cost[row,col]<.076*span:
                yield a[row],b[col],float(cost[row,col])


def populate(s,p,scan,views,observed,fine,free,stats):
    """Allocate a measured transverse width to several independently rooted guides."""
    from scipy.spatial import cKDTree
    from hair_tails import connect
    span=s.ipd
    diameter=s.cfg['diameterUm']*.001*.74
    rng=np.random.default_rng(s.cfg['seed']+931)
    reports=[]
    budget=int(len(p)*s.cfg['flyaways']*.25)
    for a,b,error in confirmed(views,span):
        if budget<2:break
        axis=a.axis
        depth=2-axis
        cols=[axis,1]
        plane=.5*(a.points+b.points)
        width=.5*(a.width+b.width)
        # Opposite views measure the same plane. Resolve missing depth at
        # the source, abstaining at ambiguous or unsupported attachments.
        dist=np.linalg.norm(scan[:,cols]-plane[0],axis=1)
        if dist.min()>.15*span:continue
        samples=scan[dist<dist.min()+.093*span,depth]
        if len(samples)<8:continue
        lo,d,hi=np.percentile(samples,[10,50,90])
        if hi-lo>.54*span:continue
        location=np.zeros(3)
        location[depth]=d
        location[cols]=plane[0]
        available=~free[:,None]&(np.arange(p.shape[1])>=2)
        i,j=np.nonzero(available)
        if len(i)<3:continue
        q=p[i,j]
        gap=cKDTree(q[:,cols]).query(plane)[0]
        coverage=float(np.mean(gap<np.maximum(.68,width*.40)))
        if coverage>.76:continue
        distance=np.linalg.norm(q-location,axis=1)
        direction=unit(plane[5]-plane[0])
        flow=unit(q-p[i,j-2])
        score=distance+.071*span*(1.-flow[:,cols]@direction)
        score+=np.minimum(4.,.026*np.linalg.norm(q-p[i,0],axis=1))
        rank=np.argsort(score,kind='stable')
        number=round(np.percentile(width,64)/diameter*(1.-.40*coverage))
        # Reserve a range of offsets spanning the observed section. Each
        # little group tapers with its own reach at the tip.
        count=min(budget,max(3,min(18,round(number/7))))
        chosen=[]
        release=[]
        normal=unit(np.gradient(plane,axis=0))[:,::-1]*[1,-1]
        t=np.linspace(0,1,len(plane))
        order=rng.permutation(np.linspace(-.46,.46,count))
        fractions=iter(order)
        for k in rank:
            u,v=int(i[k]),int(j[k])
            if free[u]:continue
            if len(chosen)>=count or score[k]>.262*span:break
            offset=next(fractions,None)
            if offset is None:break
            center=plane+normal*width[:,None]*(offset+.064*rng.normal())
            trace=np.zeros((len(center),3))
            trace[:,cols]=center
            # Continue a short local tangent in depth. Broaden the tip,
            # respecting measured anchor spread and the physical width.
            spread=rng.normal()*.27*width.mean()
            trace[:,depth]=q[k,depth]+(flow[k,depth]*.094*span+spread)*ramp(0,1,t)
            length=np.clip(.99-.27*abs(offset)+rng.normal(0,.075),.66,1.)
            trace=arc(trace[None],t[None]*length)[0]
            carrier=p[u,:v+1]
            # Start the visible part on the image line even if its first
            # sample is separated from the reconstructed bulk.
            advance=trace[0]-unit(trace[4]-trace[0])*min(.36*distance[k],.09*span)
            bridge=np.vstack((carrier[-1],advance,trace))
            raw=connect(p[u],v,bridge)
            if np.mean(np.linalg.norm(s.clear(raw,.6)-raw,axis=1)>2.)>.08:continue
            p[u]=raw
            free[u]=fine[u]=True
            observed[u]=int(np.clip(round(number/count),2,11))
            chosen.append(u)
            full=np.linalg.norm(np.diff(raw,axis=0),axis=1).sum()
            tip=np.linalg.norm(np.diff(bridge,axis=0),axis=1).sum()
            release.append(round(float(np.clip(1.-tip/max(.01,full),0.,1.)),4))
        if chosen:
            budget-=len(chosen)
            reports.append(dict(views=[a.view,b.view],guides=chosen,release=release,anchorMm=location.round(3).tolist(),
                                widthMm=round(float(np.median(width)),3),agreementMm=round(error,3),
                                strands=int(observed[chosen].sum()),priorCoverage=round(coverage,3)))
    stats['tufts']=reports
