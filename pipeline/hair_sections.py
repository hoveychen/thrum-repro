"""Measure necks of gathered hair in opposing projections, then fit the mass.

A compact lobe in the 3D scan only proposes a search area. The profile
silhouettes must independently show a narrower route to the scalp.
"""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.ndimage import gaussian_filter1d
from base import unit,ramp
from raster import sample


@dataclass
class Neck:
    axis: int
    center: np.ndarray
    throat: np.ndarray
    tangent: np.ndarray
    width: float
    lobe: float
    agreement: float


def medial_path(radii,first,last):
    """Shortest path favouring the middle of thick, connected regions."""
    keep=radii>0
    ii=np.arange(keep.size).reshape(keep.shape)
    routes=[]
    for a,b in ((1,0),(0,1),(1,1),(1,-1)):
        shifted=np.roll(ii,(a,b),axis=(0,1))
        ok=keep&keep.ravel()[shifted]
        if a:ok[0]=False
        if b:ok[:,0 if b>0 else -1]=False
        f,g=ii[ok],shifted[ok]
        cost=np.hypot(a,b)/np.maximum(.3,radii.ravel()[f]+radii.ravel()[g])**1.65
        routes.append((f,g,cost))
    a,b,w=[np.concatenate(x) for x in zip(*routes)]
    graph=coo_matrix((w,(a,b)),shape=(keep.size,)*2).tocsr()
    distances,previous=dijkstra(graph,directed=False,indices=first,return_predecessors=True)
    if not np.isfinite(distances[last]):return
    route=[last]
    while route[-1]!=first:route.append(previous[route[-1]])
    return np.array(route[::-1])


def section(view,mask,center,scalp,radius):
    axis=2 if view.i%2 else 0
    cols=[axis,1]
    # Sample in world coordinates so opposing cameras can be compared.
    h=radius/36.
    r=np.arange(-98,99)*h
    a,b=np.meshgrid(r,r)
    pts=center+np.zeros((*a.shape,3))
    pts[:,:,axis]+=a
    pts[:,:,1]+=b
    distance=-sample(mask,view.xy(pts)[0])
    shift=np.linalg.norm(pts-center,axis=2)
    disk=distance-.37*shift
    first=np.argmax(np.where(shift<radius*.71,disk,-1.e6))
    c=pts.reshape(-1,3)[first]
    lobe=distance.ravel()[first]
    if lobe<radius*.23:return
    home=unit(scalp[cols]-c[cols])
    aim=c[cols]+home*radius*2.08
    search=np.linalg.norm(pts[:,:,cols]-aim,axis=2)
    last=np.argmax(np.where(shift>radius*1.36,distance-.78*search,-1.e6))
    if distance.ravel()[last]<radius*.35:return
    route=medial_path(distance,first,last)
    if route is None or len(route)<22:return
    centers=pts.reshape(-1,3)[route]
    widths=gaussian_filter1d(distance.ravel()[route],2.6)
    low=np.argmin(widths)
    if low<8 or low>len(route)-9 or widths[low]>min(lobe,widths[-1])*.82:return
    tangent=unit(centers[low-8]-centers[low+8])
    return c,centers[low],tangent,2.*widths[low],lobe


def find_neck(views,masks,center,scalp,radius):
    results=[]
    for i in [0,1]:
        a=section(views[i],masks[i],center,scalp,radius)
        if a is None:continue
        b=section(views[i+2],masks[i+2],center,scalp,radius)
        if b is None:continue
        diff=np.linalg.norm(a[1]-b[1])
        if diff>radius*.39 or a[2]@b[2]<.58:continue
        c,throat,tangent,width,lobe=[(u+v)*.5 for u,v in zip(a,b)]
        results.append(Neck(2 if i else 0,c,throat,unit(tangent),float(width),float(lobe),float(diff)))
    if results:return min(results,key=lambda x:(x.agreement+x.width)/x.lobe)


def draw_neck(views,neck):
    """Show the estimated attachment and inscribed circle in both profiles."""
    import cv2
    frames=[]
    for view in views:
        if bool(view.i%2)!=bool(neck.axis):continue
        img=view.color.copy()
        p=view.xy(np.array([neck.center,neck.throat]))[0]
        size=np.mean(view.scale)
        tangent=neck.tangent[[neck.axis,1]]*[(-1 if view.i in (1,2) else 1),-1]
        perp=tangent[::-1]*[1,-1]
        a,b=p[1]+np.array([-.5,.5])[:,None]*perp*neck.width*size
        cv2.circle(img,tuple(p[0].round().astype(int)),round(size*neck.lobe),(76,214,220),3,cv2.LINE_AA)
        cv2.line(img,tuple(a.round().astype(int)),tuple(b.round().astype(int)),(255,172,78),5,cv2.LINE_AA)
        cv2.circle(img,tuple(p[1].round().astype(int)),6,(255,172,78),-1,cv2.LINE_AA)
        center=np.rint(.58*p[0]+.42*p[1]).astype(int)
        x,y=np.minimum(np.maximum(0,center-232),np.array(img.shape[1::-1])-464)
        frames.append(img[y:y+464,x:x+464])
    return np.hstack(frames)


def profile_constraint(q,views,masks,neck,radius,strength):
    """Smoothly discourage bulk guides from bridging observed empty space."""
    axis=neck.axis
    # Match the same signed distance in opposing views. Gradients are
    # expressed in the original head coordinates.
    observations=[]
    for view,mask in zip(views,masks):
        if bool(view.i%2)!=bool(axis):continue
        y,x=np.gradient(mask)
        observations.append((view,np.dstack((mask,x*view.scale[0]*(-1 if view.i in (1,2) else 1),
                                            -y*view.scale[1])).astype('f')))
    for _ in range(5):
        force=np.zeros_like(q)
        for v,img in observations:
            sample_at=sample(img,v.xy(q)[0])
            d=sample_at[:,:,0]
            grad=unit(sample_at[:,:,1:])
            delta=np.clip(d+1.94,0.,6.)[...,None]*grad
            force[:,:,[axis,1]]-=.40*delta
        force*=strength[:,:,None]
        change=gaussian_filter1d(force,.89,axis=1,mode='nearest')
        q+=change


def lobe_volume(views,masks,neck,radius):
    """Intersect the two profiles and the camera facing the protrusion.

    The face can hide a rear knot in the fourth view, so it cannot be
    used to carve this region. A smooth maximum rounds uncertain corners.
    """
    a=np.linspace(-1.32*radius,1.32*radius,60)
    sample_points=np.stack(np.meshgrid(a,a,a),-1).reshape(-1,3)+neck.center
    edge=np.linalg.norm(sample_points-neck.center,axis=1)
    distal=(sample_points-neck.throat)@neck.tangent
    pts=sample_points[(edge<1.17*radius)&(distal>0.)]
    facing=[0,1] if neck.axis==0 else [1,2]
    if neck.axis==0:facing[1]=1 if neck.center[0]>views[0].origin[0] else 3
    else:facing[1]=2 if neck.center[2]<views[0].origin[2] else 0
    sdf=[]
    for i in [*facing,facing[0]+2]:
        sdf.append(sample(masks[i],views[i].xy(pts)[0]))
    side,back=.5*(sdf[0]+sdf[2]),sdf[1]
    distance=3.7*np.logaddexp(side/3.7,back/3.7)
    inside=distance<-2.6
    # A neck and a lobe can intersect in projection. Bound the depth
    # using the radius measured independently in both side silhouettes.
    inside&=(abs(pts[:,neck.axis]-neck.center[neck.axis])<1.2*neck.lobe)
    return pts[inside]


def fill_lobe(q,views,masks,neck,radius,travel):
    """Match the 3D distribution of the turns inside the observed lobe.

    Fit monotone maps along a set of projection directions. A single
    spatial warp for all guides preserves their local ordering and curls.
    Keep the observed bottleneck and upstream hair fixed.
    """
    target=lobe_volume(views,masks,neck,radius)
    if len(target)<120:return
    axial=(q-neck.throat)@neck.tangent
    shift=np.linalg.norm(q-neck.center,axis=2)
    weights=ramp(-.16*radius,.65*radius,axial)*ramp(0,.67*radius,travel)*ramp(1.63*radius,.98*radius,shift)
    active=(axial>0)&(shift<1.25*radius)&(travel>0)
    if active.sum()<80:return
    qs=np.linspace(0,100,67)
    directions=unit(np.array([[1.,0,0],[0,1,0],[0,0,1],[1,1,0],[1,-1,0],[1,0,1],
                              [1,0,-1],[0,1,1],[0,1,-1],[1,1,1],[-1,1,1],[1,-1,1],[1,1,-1]]))
    bounds=np.percentile(target@directions.T,qs,axis=0)
    occupied=weights>0
    for _ in range(3):
        source=np.percentile(q[active]@directions.T,qs,axis=0)
        change=np.zeros_like(q)
        x=q[occupied]
        for d,old,new in zip(directions,source.T,bounds.T):
            step=np.interp(x@d,old,new-old)
            change[occupied]+=step[:,None]*d
        change*=3./len(directions)
        change=gaussian_filter1d(change,.74,axis=1,mode='nearest')
        q+=.78*change*weights[...,None]


def guide_neck(p,free,views,masks,center,radius,neck):
    """Ease converging paths through the measured opening in 3D."""
    tangent=neck.tangent
    # First contact with the terminal region. A winding strand can cross
    # the attachment plane again later, where no change should be made.
    distance=np.linalg.norm(p-neck.center,axis=2)
    longitudinal=(p-neck.throat)@tangent
    enters=(distance<radius*1.14)&(longitudinal>.10*radius)
    tie=enters.any(1)&~free
    zone=(distance.min(1)<2.1*radius)&~free
    if tie.sum()<10:return 0
    q=p[tie]
    m=p.shape[1]
    first=np.argmax(enters[tie],axis=1)
    ids=np.arange(len(q))
    t=np.arange(m)[None]
    length=np.cumsum(np.c_[np.zeros(len(q)),np.linalg.norm(np.diff(q,axis=1),axis=2)],axis=1)
    cross=np.linalg.norm(q-neck.throat,axis=2)
    penalty=np.abs(longitudinal[tie])
    approach=cross+.53*penalty+.45*abs(length-length[ids,first,None])
    approach+=np.maximum(0,(t-first[:,None]))*radius
    j=approach.argmin(1)
    travel=length-length[ids,j,None]
    entry=q[ids,j]-neck.throat
    # Carry the observed depth variation into the tie. Contract wide
    # intrusions smoothly, without flattening the strands to one line.
    sideways=entry-(entry@tangent)[:,None]*tangent
    scale=.40*neck.width
    target=sideways/np.sqrt(1.+(np.linalg.norm(sideways,axis=1)/scale)**2)[:,None]
    w=np.exp(-.5*(travel/(.62*radius))**2)*ramp(0,20,length)
    q+=(target-entry)[:,None]*w[...,None]
    # The maximum inscribed disk is typically offset from the geometric
    # centre. Correct the shared displacement of the inner turns.
    off=neck.center-center
    inside=ramp(0,1.04*radius,travel)*ramp(1.46*radius,.53*radius,distance[tie])
    q+=.40*off*inside[...,None]
    fill_lobe(q,views,masks,neck,radius,travel)
    p[tie]=q
    q=p[zone]
    portion=np.cumsum(np.c_[np.zeros(len(q)),np.linalg.norm(np.diff(q,axis=1),axis=2)],axis=1)
    influence=ramp(2.24*radius,1.35*radius,distance[zone])*ramp(0,19,portion)
    profile_constraint(q,views,masks,neck,radius,influence)
    # Relax small kinks introduced by climbing opposite sides of a
    # contour. Keep unaffected lengths and all roots in their old places.
    q+=(gaussian_filter1d(q,.72,axis=1,mode='nearest')-q)*influence[...,None]
    p[zone]=q
    return int(tie.sum())


def fit(s,p,free,views,masks,regions,source):
    for region in regions:
        center=np.array(region['centerMm'])
        radius=region['radiusMm']
        neck=find_neck(views,masks,center,s.center,radius)
        if neck is None:continue
        n=guide_neck(p,free,views,masks,center,radius,neck)
        region['neck']=dict(axis=neck.axis,centerMm=neck.center.round(3).tolist(),
                            throatMm=neck.throat.round(3).tolist(),widthMm=round(neck.width,3),
                            agreementMm=round(neck.agreement,3),guides=n)
        if getattr(s,'volume',None) and n:
            s.volume.section=draw_neck(views,neck)
        if not n:continue
        from hair_wrap import observe,route,draw
        from hair_coils import fit as turns
        measured=turns(p,free,views,masks,neck,radius,source,s.cfg['seed'],getattr(s,'volume',None))
        if measured:region['neck']['turns']=measured
        band=observe(views,masks,neck,source[:,:3])
        if band is None:continue
        ids=route(p,free,neck,band)
        if not ids:continue
        region['neck']['wrap']=dict(views=band.indices,guides=ids,
                                   widthMm=round(float(np.median(band.extent)),2),
                                   votes=band.agreement[:,abs(band.axial)<.22*neck.width].mean(1).round(3).tolist())
        if getattr(s,'volume',None):s.volume.wrap=draw(views,neck,band)
