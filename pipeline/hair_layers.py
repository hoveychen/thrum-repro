"""Infer interior layers and their freedom of movement from an observed outer shell."""
import numpy as np
from scipy.ndimage import gaussian_filter,gaussian_filter1d,map_coordinates,label
from base import unit,ramp


def gap(s,p):
    return np.linalg.norm(p-s.center,axis=-1)*(1-1./np.maximum(.3,np.linalg.norm((p-s.center)/s.axes,axis=-1)))


def compact_regions(s,source):
    """Locate compact protrusions whose fibres gather at a narrow base.

    Components with a broad attachment or little depth are free hanging.
    Work on the observations so changing density cannot change the groups.
    """
    step=.075*s.ipd
    h=gap(s,source)
    active=h>.42*s.ipd
    if active.sum()<80:return []
    origin=source.min(0)-step*2
    cell=np.rint((source-origin)/step).astype(int)
    density=np.zeros(cell.max(0)+3,'uint8')
    density[tuple(cell[active].T)]=1
    objects,total=label(density,np.ones((3,3,3),'uint8'))
    ids=objects[tuple(cell.T)]
    result=[]
    for j in range(1,total+1):
        inside=(ids==j)&active
        if inside.sum()<180:continue
        far=inside&(h>.62*s.ipd)
        if far.sum()<90:continue
        loc=source[far]
        center=np.median(loc,axis=0)
        radius=np.percentile(np.linalg.norm(loc-center,axis=1),93)
        low=inside&(h<.51*s.ipd)
        if low.sum()<15 or radius>.78*s.ipd:continue
        base=source[low]
        r=np.percentile(np.linalg.norm(base-np.median(base,axis=0),axis=1),80)
        if r>1.24*radius:continue
        result.append((center,radius))
    return result


def gather(p,center,radius,blocked,rng):
    """Continue short observations through a measured convergence.

    Once the flow narrows into a compact volume, many traces end at the
    occlusion. Stitch them to a nearby aligned trace through that volume.
    No part, tie position, wrap direction or side is supplied by the recipe.
    """
    from scipy.spatial import cKDTree
    from hair_guides import sample as arc
    n,m,_=p.shape
    t=np.linspace(0,1,m)
    distance=np.linalg.norm(p-center,axis=2)/radius
    sources=(distance.min(1)<.79)&(distance[:,-1]<1.36)&~blocked
    if sources.sum()<9:return 0
    dst=np.flatnonzero(~sources&~blocked&(distance[:,-1]<2.21)&(distance.min(1)>.75))
    k=np.maximum(.0,1.-distance[dst,-1]*.135)
    dst=dst[rng.random(len(dst))<k]
    if not len(dst):return 0
    enters=sources[:,None]&(distance<1.6)&(distance>.68)&(np.arange(m)<.74*m)
    enters&=(np.minimum.accumulate(distance[:,::-1],axis=1)[:,::-1]<.79)
    i,j=np.nonzero(enters)
    if len(i)<32:return 0
    start=p[dst,-1]
    heading=unit(start-p[dst,-5])
    d,near=cKDTree(p[i,j]).query(start,k=32,workers=3)
    step=unit(p[i,j+2]-p[i,j])
    angle=np.einsum('ijk,ik->ij',step[near],heading)
    length=(m-1-j[near])*np.linalg.norm(p[i[near],j[near]+1]-p[i[near],j[near]],axis=2)
    score=d+.29*radius*(1.-angle)+rng.uniform(0.,radius*.33,d.shape)
    score+=np.maximum(0.,radius*1.9-length)*.45
    best=near[np.arange(len(dst)),np.argmin(score,axis=1)]
    ok=np.linalg.norm(p[i[best],j[best]]-start,axis=1)<.84*radius
    dst,best=dst[ok],best[ok]
    if not len(dst):return 0
    extension=p[i[best,None],np.minimum(m-1,j[best,None]+np.arange(m))]
    raw=arc(extension,t[None,:]*rng.uniform(.68,1.,(len(dst),1)))
    # Subsurface turns preserve the observed direction and taper toward
    # the core, which the cameras cannot see.
    depth=rng.uniform(.09,.85,(len(dst),1))*ramp(0.,.61,t)
    tail=raw+(center-raw)*depth[...,None]
    delta=start[ok]-tail[:,0]
    tail+=delta[:,None]*(1.-ramp(0.,.42,t))[None,:,None]
    united=np.concatenate((p[dst],tail[:,1:]),axis=1)
    combined=arc(united,t[None].repeat(len(dst),0))
    p[dst]=gaussian_filter1d(combined,.71,axis=1,mode='nearest')
    return len(dst)


def inner_layers(s,p,data,inner,fine,free,stats):
    """Follow a local centre of mass to give loose loops and curls thickness.

    The inner turns of distant coiled hair are occluded. Shift a fraction
    of these strands into the mass, keeping observed ridges on the outside.
    A projection through the centre of the head would collapse a loop.
    """
    source=data[:,:3]
    height=gap(s,source)
    span=s.ipd
    spacing=.056*span
    origin=source.min(0)-spacing*3
    cells=np.rint((source-origin)/spacing).astype(int)
    weights=.055+.945*ramp(.28*span,.56*span,height)
    grid=np.zeros((*tuple(cells.max(0)+4),4),'f')
    np.add.at(grid,tuple(cells.T),np.c_[source*weights[:,None],weights])
    grid=gaussian_filter(grid,(5.6,5.6,5.6,0),mode='constant',truncate=3.0)
    grid[:,:,:,:3]/=np.maximum(.001,grid[:,:,:,3:])
    groups=compact_regions(s,source)
    compact=np.zeros(len(p))
    branch=np.random.default_rng(s.cfg['seed']+813)
    stats['continuedGuides']=0
    for center,radius in groups:
        stats['continuedGuides']+=gather(p,center,radius,fine|free,branch)
        d=np.linalg.norm(p-center,axis=2).min(1)
        compact=np.maximum(compact,ramp(radius*1.52,radius*.98,d))
    rng=np.random.default_rng(s.cfg['seed']+673)
    probability=.34+.32*inner+.26*compact
    select=(rng.random(len(p))<probability)&~free&~fine
    active=select&(gap(s,p).max(1)>.25*span)
    idx=np.flatnonzero(active)
    if len(idx):
        raw=p[idx]
        factor=rng.uniform(.15,1.,len(idx))
        # The step is constant along each fibre. Varying it at every
        # point would introduce kinks where a curl crosses a layer.
        depth=gap(s,raw)
        amount=ramp(.21*span,.65*span,depth)*factor[:,None]
        amount*=ramp(0,13,np.arange(raw.shape[1]))
        q=raw.copy()
        for _ in range(3):
            coords=((q-origin)/spacing).reshape(-1,3).T
            centroid=np.stack([map_coordinates(grid[:,:,:,k],coords,order=1,mode='nearest') for k in range(3)],axis=1)
            shift=centroid.reshape(raw.shape)-q
            shift=gaussian_filter1d(shift,1.58,axis=1)
            shift/=np.maximum(1.,np.linalg.norm(shift,axis=2,keepdims=True)/11.)
            q+=shift*amount[...,None]
        p[idx]=q
    stats['interiorGuides']=len(idx)
    stats['gatheredRegions']=[dict(centerMm=c.astype(float).round(2).tolist(),radiusMm=round(float(r),2)) for c,r in groups]
    return compact


def loose(s,p,fine,free,inner):
    """Allow a sparse set of longer, fine strands to lift above the volume."""
    rng=np.random.default_rng(s.cfg['seed']+412)
    h=gap(s,p).max(1)
    ids=np.flatnonzero(fine&~free&~inner&(h>6.))
    if not len(ids):return
    q=p[ids]
    t=np.linspace(0,1,q.shape[1])
    length=np.linalg.norm(np.diff(q,axis=1),axis=2).sum(1)
    x=rng.uniform(.25,.95,(len(q),1))
    w=rng.uniform(.1,.27,(len(q),1))
    power=rng.uniform(1.,6.,(len(q),1))*ramp(15.,84.,length[:,None])
    hump=np.exp(-.5*((t-x)/w)**2)*ramp(0.,.26,t)
    p[ids]+=unit(q-s.center)*(power*hump*s.cfg['frizz'])[...,None]
