"""Separate the outer mass of a loose style from the hairs beyond it.

The dense boundary influences unmeasured guides and therefore every
detail level. The contrast outside it controls the spread of a subset
of the existing full-detail fibres. Preserve the observed locks, pins,
roots and the original strand count.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import unit,ramp
from hair_segments import resolve
from hair_edge import source


def edge_lift(s,g,p,ids,radius):
    """Keep family members in a loose wave without lifting the whole lock."""
    empty=np.empty(0,dtype=int)
    stats=s.volume.stats if getattr(s,'volume',None) else {}
    if stats.get('gatheredRegions') or not stats.get('sideDensity'):return empty
    observation=source(s.source)
    if not observation or not all(observation.values()):return empty
    target=np.array([v['contrast'] for v in observation.values()])
    if target.mean()<.047:return empty
    rate=np.clip((target-.04)/.183,0.,1.)
    rng=np.random.default_rng(s.cfg['seed']+6873)
    count=len(ids)
    t=np.linspace(0.,1.,p.shape[1])[None,:]
    length=np.linalg.norm(np.diff(g.points,axis=1),axis=2).sum(1)/s.ipd
    selection=(g.observed==0)&(g.release==0.)&(length>.72)
    cluster=rng.random(len(length))
    fraction=.022+.036*g.fine+(.34+.22*rate.mean())*(cluster<.143+.090*rate.mean())
    choose=np.flatnonzero(selection[ids]&(rng.random(count)<fraction[ids]))
    if not len(choose):return empty
    a=p[choose].copy()
    anchor=ids[choose]
    center=gaussian_filter1d(.69*g.points[anchor]+.31*a,2.6,axis=1)
    along=unit(np.gradient(center,axis=1))
    v=(center-s.center)/s.axes
    v[:,:,1]*=.83
    v-=along*(v*along).sum(2,keepdims=True)
    orientation=unit(gaussian_filter1d(v,3.8,axis=1))
    radial=unit(np.cross(along,orientation))

    def random(low,high):
        # A shared bend with smaller local departures. Sampling every
        # strand independently tends to make an even haze at the edge.
        mean=rng.uniform(low,high,(len(length),1))[anchor]
        delta=(high-low)*rng.normal(0,.019,(len(choose),1))
        return (mean+delta).clip(low,high)

    turns=np.clip(length[anchor,None]*.81,1.3,3.8)
    angle=random(-np.pi,np.pi)+t*random(4.85,7.)*turns
    twist=random(-1.19,1.19)+random(.32,1.04)*np.sin(angle)
    axis=orientation*np.cos(twist)[...,None]+radial*np.sin(twist)[...,None]
    phase=random(-np.pi,np.pi)
    amplitude=(.35+.46*t)+.41*np.cos(angle)+.19*np.sin(phase+t*random(4.,9.))
    amplitude*=ramp(.024,random(.095,.28),t)
    amplitude*=random(.07,.284)*np.minimum(s.ipd,length[anchor,None]*s.ipd*.49)
    # Protect the planes of the face between eyes and chin.
    x,y,z=center.transpose(2,0,1)/s.ipd
    support=rate[0]+(rate[1]-rate[0])*ramp(-.74,.74,x)
    rough=np.clip((np.array([v['contourMm'] for v in observation.values()])-2.)/2.5,0.,1.)
    extent=rough[0]+(rough[1]-rough[0])*ramp(-.74,.74,x)
    amplitude*=.751+.39*support+.154*extent*support
    amplitude*=1.-.24*ramp(.68,1.5,y)-.27*ramp(-.63,-1.62,y)
    front=ramp(-1.,-.24,z)*ramp(1.52,.83,abs(x))*ramp(.88,.16,y)
    amplitude*=1.-.91*front
    bend=gaussian_filter1d(axis*amplitude[...,None],1.74,axis=1)
    bend*=ramp(.04,.18,t)[...,None]
    roots=a[:,0].copy()
    from hair_guides import sample
    # Vary where the tips separate, keeping root attachment unchanged.
    shorten=rng.uniform(.012,.148,(len(anchor),1))*random(.23,1.35)
    path=a+bend
    uniform=sample(gaussian_filter1d(path,.62,axis=1),t*(1.-shorten))
    blend=ramp(.047,.26,t)[...,None]
    q=s.clear(path+blend*(uniform-path),.14,rooted=True)
    q[:,0]=roots
    if getattr(s,'contacts',None) and s.contacts.trim(q):
        q=s.clear(q,.14,rooted=True)
        q[:,0]=roots
    resolve(s,q)
    from hair_drape import guard_spans
    guard_spans(s,q)
    dist=np.linalg.norm(q-a,axis=2).max(1)
    valid=dist<.38*s.ipd
    p[choose[valid]]=q[valid]
    radius[choose[valid]]*=random(.62,.95)[valid]
    if valid.any():
        stats['outerFibres']=dict(reference=observation,fibres=int(valid.sum()),
                                  medianDisplacementMm=round(float(np.median(dist[valid])),3))
        print('Loose outer fibres',int(valid.sum()),'of',count,flush=True)
    return choose[valid]


def settle(s,p,locked,fine,stats):
    """Retract a dense overhang without filling in the stray hair beyond it."""
    from hair_reconstruction import front
    lines=source(s.source,contour=True)
    if not lines:return
    t=np.linspace(0.,1.,p.shape[1])
    xy=front(p)/s.ipd*67.
    for sign,key in ((-1,'left'),(1,'right')):
        row=lines.get(key)
        if row is None:continue
        y,w,valid=row
        height=-xy[:,:,1]
        radius=xy[:,:,0]*sign
        ordinary=~(locked|fine)[:,None]&(radius>56.)
        h=np.arange(-65.,83.,2.)
        needed=np.zeros_like(h)
        confidence=np.zeros_like(h)
        outer=np.zeros_like(h)
        # Include the breadth of an ordinary clump beyond the guide.
        # Abstain when the photo and the model disagree substantially.
        for i,k in enumerate(h):
            use=valid&(abs(k-y)<4.4)
            r=radius[ordinary&(abs(k-height)<5.)]
            if use.sum()<7 or len(r)<40:continue
            fit=np.percentile(r,99.63)
            target=np.median(w[use])
            gap=target-fit-3.6
            outer[i]=fit
            confidence[i]=ramp(.35,.91,use.sum()/21)*ramp(40.,120.,len(r))*ramp(31.,16.,abs(gap))
            needed[i]=np.clip(gap,-12.,0.)
        den=gaussian_filter1d(confidence,1.29)
        boundary=gaussian_filter1d(outer*confidence,1.29)/np.maximum(.01,den)
        delta=gaussian_filter1d(needed*confidence,1.29)/np.maximum(.59,den)
        edge=np.interp(height,h,boundary)
        pressure=np.interp(height,h,delta,left=0,right=0)*ramp(28.,3.,edge-radius)
        strength=ordinary*ramp(.043,.31,t)*ramp(.92,1.2,radius/67.)
        shift=gaussian_filter1d(pressure*strength,1.22,axis=1)*s.ipd/67.*.84
        shift*=ramp(.04,.18,t)
        p[:,:,0]+=sign*shift
        stats.setdefault('outerVolume',[]).append(dict(side=sign,peakMm=round(-float(shift.min()),3),
                   rows=int((den>.34).sum()),moved=int((shift.min(1)<-1.).sum())))
    if 'outerVolume' in stats:print('Outer volume',stats['outerVolume'],flush=True)
