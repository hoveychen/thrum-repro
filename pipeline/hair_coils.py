"""Recover visible turns downstream of a measured constriction.

The scan supplies local depth. The actual photography supplies the exposed
fibre directions. An occluded lower turn may disappear from the whole-head
field, so trace a local layer and connect it to existing converging locks.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from base import unit,ramp
from hair_guides import sample as arc
from hair_orientation import image_field
from hair_wrap import coordinates
from raster import sample


def shell(views,masks,neck,radius,source):
    from hair_sections import lobe_volume
    bulk=lobe_volume(views,masks,neck,radius)
    if len(bulk)<180:return
    frame,idx=coordinates(neck,views[0].origin)
    # A visual hull overestimates lateral extent where the main hair
    # continues behind the gathering. Recover that dimension from the scan.
    center=bulk.mean(0)
    distance=np.linalg.norm(source-center,axis=1)
    distal=(source-neck.throat)@neck.tangent
    keep=(distance<1.32*radius)&(distal>.10*radius)
    if keep.sum()<250:return
    points=source[keep]
    center=.64*center+.36*np.median(points,axis=0)
    # Sample the surface uniformly in solid angle, then intersect its
    # measured radii with the silhouette in all three supporting views.
    count=int(np.clip(4*np.pi*neck.lobe**2,2304,12320))
    i=np.arange(count)
    az=i*(3.-np.sqrt(5))*np.pi
    h=2.*(i+.5)/count-1.
    xy=np.sqrt(1.-h*h)
    rays=np.c_[xy*np.cos(az),h,xy*np.sin(az)]
    def distances(data,k,quantile):
        delta=data-center
        tree=cKDTree(unit(delta))
        d,ids=tree.query(rays,k=k,workers=3)
        return np.percentile(np.linalg.norm(delta,axis=1)[ids],quantile,axis=1),d[:,0]
    shape,gap=distances(points,42,55.)
    hull,_=distances(bulk,98,93.)
    depth=hull+ramp(.42,.11,gap)*(shape-hull)
    depth=np.minimum(depth,.53*depth+.47*hull).clip(.34*radius,1.08*radius)
    # Smooth depths over angular neighbours. Keep the structure on either
    # side of a fold in the measured volume separate.
    tree=cKDTree(rays)
    d,neighbours=tree.query(rays,k=54,workers=3)
    weights=np.exp(-.5*(d/.091)**2)
    for _ in range(3):
        depth=np.sum(depth[neighbours]*weights,axis=1)/weights.sum(1)
    pts=center+rays*depth[:,None]
    local=pts[neighbours]-pts[:,None]
    _,basis=np.linalg.eigh(np.einsum('ijk,ijl,ij->ikl',local,local,weights))
    normal=basis[:,:,0]
    normal*=np.where(np.sum(normal*rays,axis=1)<0.,-1.,1.)[:,None]
    return center,pts,normal,idx


def tangent(views,masks,scan,pts,normal,idx):
    from hair_streams import camera,constraint,dyad
    # Resolve unsigned tangents in the tangent plane of the newly fitted
    # shell. A confident projected line can outweigh several uncertain ones.
    matrix=dyad(normal)*2.65
    for i in idx:
        v=views[i]
        uv,_=v.xy(pts)
        a=np.maximum(0,np.floor(uv.min(0))-24).astype(int)
        b=np.minimum(v.color.shape[1::-1],np.ceil(uv.max(0))+24).astype(int)
        if np.any(b-a<16):continue
        region=np.s_[a[1]:b[1],a[0]:b[0]]
        field=image_field(v.color[region],masks[i][region]<-1.)
        f=sample(field,uv-a)
        basis=camera(i*np.pi/2,0.)
        basis[:,:2]*=(v.scale/np.mean(v.scale))[None]
        visible=np.maximum(0.,normal@basis[:,2])
        matrix+=constraint(f,basis,5.*visible**2.5)
    # Fall back to the original 3D flow on the unobserved, inward surface.
    d,ids=cKDTree(scan[:,:3]).query(pts,k=5,workers=3)
    vote=scan[ids,3:6]
    weight=np.exp(-.5*(d/8.)**2)*scan[ids,9]
    matrix-=.096*np.einsum('ijk,ijl,ij->ikl',vote,vote,weight)
    _,near=cKDTree(pts).query(pts,k=13,workers=3)
    values,vectors=np.linalg.eigh(.19*matrix+.81*matrix[near].mean(1))
    quality=np.clip((values[:,1]-values[:,0])/.62,0.,1.)
    return np.c_[pts,vectors[:,:,0],normal,quality].astype('f')


def candidates(layer,neck,radius,amount,rng):
    from hair_streams import integrate
    possible=np.flatnonzero((layer[:,9]>.11)&(((layer[:,:3]-neck.throat)@neck.tangent)>.19*radius))
    if len(possible)<64:return
    start=rng.choice(possible,size=min(len(possible),max(320,amount*3)),replace=False)
    step=np.clip(.05*radius,1.15,2.4)
    path,_,_=integrate(layer,start,step,55)
    region=(path-neck.throat)@neck.tangent
    # Stop at the first return to the opening, before any extension onto
    # the upstream surface. Choose the root side by proximity, never curl sign.
    mid=path.shape[1]//2
    t=np.arange(path.shape[1])
    next_to=region<.16*radius
    left=np.max(np.where(next_to&(t<mid),t,0),axis=1)
    right=np.min(np.where(next_to&(t>mid),t,len(t)-1),axis=1)
    q=path[np.arange(len(path))[:,None],np.clip(t,left[:,None],right[:,None])]
    length=np.linalg.norm(np.diff(q,axis=1),axis=2).sum(1)
    keep=length>.69*radius
    if keep.sum()<18:return
    q=arc(q[keep],np.broadcast_to(np.linspace(0,1,69),(int(keep.sum()),69)))
    near=np.linalg.norm(q-neck.throat,axis=2)
    reverse=near[:,0]>near[:,-1]
    q[reverse]=q[reverse,::-1]
    # Farthest-first selection over a set of arc samples. Reserve the
    # observed surface uniformly, independent of how many paths revisit it.
    _,cover=cKDTree(layer[:,:3]).query(q[:,::3],workers=4)
    travel=np.linalg.norm(np.diff(q,axis=1),axis=2).sum(1)
    quality=layer[cover,9].mean(1)
    cost=np.linalg.norm(q[:,0]-neck.throat,axis=1)
    merit=(.48+quality)*np.minimum(travel/radius,2.5)**.58/(.95+cost/radius)
    occupation=np.zeros(len(layer))
    _,adjacent=cKDTree(layer[:,:3]).query(layer[:,:3],k=25,workers=4)
    used=[]
    for _ in range(min(amount,len(cover))):
        score=merit*(1./(1.+occupation[cover])).mean(1)
        k=score.argmax()
        used.append(k)
        merit[k]=0
        occupation[adjacent[cover[k]].ravel()]+=1.
    return q[used]


def preview(views,idx,center,points,normals,turns,radius):
    """Reproject sampled candidates onto the views used to derive them."""
    import cv2
    normals=normals[cKDTree(points).query(turns,workers=3)[1]]
    tiles=[]
    for i in idx:
        v=views[i]
        frame=v.color.copy()
        facing=v.xy(v.origin+normals)[1]
        uv=v.xy(turns)[0]
        for path,mask in zip(uv,facing>.16):
            pixels=np.rint(path).astype('i')
            for j in np.flatnonzero(mask[1:]&mask[:-1]):
                cv2.line(frame,tuple(pixels[j]),tuple(pixels[j+1]),(86,225,182),1,cv2.LINE_AA)
        size=int(np.clip(np.mean(v.scale)*radius*1.41,128,min(frame.shape[:2])//2))
        x,y=np.clip(np.rint(v.xy(center[None])[0][0]).astype(int)-size,0,np.array(frame.shape[1::-1])-2*size)
        tiles.append(cv2.resize(frame[y:y+2*size,x:x+2*size],(424,424),interpolation=cv2.INTER_CUBIC))
    return np.hstack(tiles)


def fit(p,free,views,masks,neck,radius,scan,seed,volume=None):
    """Match measured turns to existing paths at their first entry to the bundle."""
    from scipy.optimize import linear_sum_assignment
    rng=np.random.default_rng(seed+491)
    fitted=shell(views,masks,neck,radius,scan[:,:3])
    if not fitted:return
    center,pts,normal,idx=fitted
    distance=np.linalg.norm(p-center,axis=2)
    axial=(p-neck.throat)@neck.tangent
    entry=(distance<radius*1.12)&(axial>.12*radius)
    ids=np.flatnonzero(~free&entry.any(1))
    if len(ids)<48:return
    flow=tangent(views,masks,scan,pts,normal,idx)
    turns=candidates(flow,neck,radius,round(.38*len(ids)),rng)
    if turns is None:return
    if volume is not None:
        volume.turns=preview(views,idx,center,pts,normal,turns[::max(1,len(turns)//85)],radius)
    first=np.argmax(entry[ids],axis=1)
    zone=distance[ids]
    q=p[ids]
    # The exposed turns occupy a separate layer. Bring existing guides
    # inside it using local distances to the estimated surface.
    delta=q-center
    axis=unit(delta)
    radial=np.linalg.norm(pts-center,axis=1)
    _,near=cKDTree(unit(pts-center)).query(axis,workers=4)
    room=.77*radial[near]
    approach=ramp(-.04*radius,.42*radius,axial[ids])*ramp(1.69*radius,1.12*radius,zone)
    approach*=ramp(0,5,np.arange(q.shape[1]))
    displacement=axis*(np.maximum(0.,zone-room)*approach)[...,None]
    p[ids]-=gaussian_filter1d(displacement,.81,axis=1)

    m=q.shape[1]
    near=np.linalg.norm(q-neck.throat,axis=2)
    cost=near+np.maximum(0.,np.arange(m)-first[:,None])*radius
    section=np.maximum(1,cost.argmin(1))
    anchors=q[np.arange(len(ids)),section]
    heading=unit(anchors-q[np.arange(len(q)),section-1])
    start=turns[:,0]
    gap=start[:,None]-anchors[None]
    prices=np.linalg.norm(gap,axis=2)-.40*radius*np.einsum('ijk,jk->ij',unit(gap),heading)
    price=prices+near[np.arange(len(q)),section]*.38
    rows,take=linear_sum_assignment(price)
    ids=ids[take]
    cut=section[take]
    paths=turns[rows]
    d=unit(paths-center)
    shrink=rng.uniform(-.041,.124,(len(paths),1))
    paths-=d*(radius*shrink[...,None])
    # The unseen portion leaves the throat inside the volume and rises
    # onto the measured line with its initial tangent. Bury only the tip.
    enter=paths[:,0]-.23*radius*unit(paths[:,4]-paths[:,0])-.27*radius*d[:,0]
    end=paths[:,-1]+.17*radius*unit(paths[:,-1]-paths[:,-4])-.26*radius*d[:,-1]
    prefix=p[ids[:,None],np.minimum(np.arange(m),cut[:,None])]
    connected=np.concatenate((prefix,enter[:,None],paths,end[:,None]),axis=1)
    t=np.broadcast_to(np.linspace(0,1,265),(len(ids),265))
    smooth=gaussian_filter1d(arc(connected,t),3.1,axis=1,mode='nearest')
    final=arc(smooth,np.broadcast_to(np.linspace(0,1,m),(len(ids),m)))
    p[ids,1:]=final[:,1:]
    return dict(samples=len(pts),guides=ids.tolist(),centerMm=center.round(2).tolist(),
                medianConfidence=round(float(np.median(flow[:,9])),3))
