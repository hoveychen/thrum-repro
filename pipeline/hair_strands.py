"""Generate one set of individually anchored fibres for Blender and the full-detail viewer."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from base import unit,ramp
from hair_anchors import layout
from hair_guides import children
from hair_segments import lift_tangents,resolve
from hair_contact import curve_allowance,WIND_MM
from hair_skin import pack,bind,coefficients
from capture_set import digest


@dataclass
class Strands:
    ids: np.ndarray
    positions: np.ndarray
    radius: np.ndarray
    tri: np.ndarray
    bary: np.ndarray
    links: np.ndarray
    limits: np.ndarray
    lower: np.ndarray
    step: np.ndarray
    loose: np.ndarray


def encode(p,lower,step):
    return np.rint((p-lower)/step).clip(0,65535).astype('<u2')


def snap(s,p,lower,step):
    """Check the decoded control points. The true attached roots retain full precision."""
    ids=np.arange(len(p))
    for _ in range(6):
        q=p[ids]
        q[:,1:]=lower+step*encode(q[:,1:],lower,step)
        p[ids]=q
        hits=(s.collider.curves(q)[0]>=0)|(s.collider.trace(q)>=0)
        if not hits.any():return
        active=hits.any(1)
        ids=ids[active]
        q=q[active]
        bad=hits[active]
        touched=np.pad(bad,((0,0),(1,0)))|np.pad(bad,((0,0),(0,1)))
        touched[:,0]=False
        q[touched]+=unit(q[touched]-s.center)*.08
        resolve(s,q)
        p[ids]=q
    raise ValueError('Strand compression failed the head clearance check')


def build(s,g):
    ids,roots,tri,bary=layout(s,g)
    neighbours=None
    if s.cfg.get('volume'):
        from hair_infill import select
        neighbours=select(g,s.ipd,ids,s.cfg['seed'])
        if neighbours is not None:print('Interpolated fibres',int((neighbours[:,1]>0).sum()),'of',len(ids),flush=True)
    rng=np.random.default_rng(s.cfg['seed']+1)
    p=np.empty((len(ids),g.points.shape[1],3),'f')
    radius=np.empty(p.shape[:2],'f')
    blocks=[slice(i,i+4096) for i in range(0,len(ids),4096)]
    for sl in blocks:
        anchors=roots[sl],tri[sl],bary[sl]
        p[sl],radius[sl],_,_=children(s,g,ids[sl],rng,anchors,
                                       None if neighbours is None else neighbours[sl])
    from hair_fringe import edge_lift
    loose=edge_lift(s,g,p,ids,radius)
    lifted=lift_tangents(s,p,tri)
    print('Adjusted shallow strand exits',lifted,'of',len(ids),flush=True)
    links=np.empty((*p.shape[:2],4),'<u2')
    limits=np.empty(p.shape[:2],'f')
    lower=p.min((0,1))-4.
    step=(p.max((0,1))+4.-lower)/65535.
    for sl in blocks:
        snap(s,p[sl],lower,step)
        limits[sl]=curve_allowance(s,p[sl],g.soft[ids[sl]],release=g.release[ids[sl]])
        links[sl]=bind(s,p[sl],tri[sl],bary[sl])
        quiet=~s.moving[s.tri].any(1)[links[sl,:,0]]
        quiet[:,0]=False
        links[sl][quiet]=0
    return Strands(ids,p,radius,tri,bary,links,limits,lower,step,loose)


def write_roots(s,g,data,web):
    path=web/'roots.bin'
    root_pins=pack(data.tri,data.bary)
    with path.open('wb') as f:
        pack(g.triangle,g.bary).tofile(f)
        root_pins.tofile(f)
    near=cKDTree(data.positions[:,0]).query(data.positions[:,0],k=2,workers=4)[0][:,1]
    margin=s.ears.distance_at(s.tri,data.tri,data.bary)
    if np.min(near)<.001 or s.ears.pinna[data.tri].any() or np.min(margin)<2.74:
        raise ValueError('Duplicated or anatomically invalid roots')
    return dict(guides=len(g.points),strands=len(data.ids),sha256=digest(path),
                minEarMarginMm=round(float(margin.min()),4),
                nearestMm=np.percentile(near,[0,50,95]).round(4).tolist())


def tuft_opacity(g,data):
    """Local optical thickness of the escaping locks, measured in hair diameters.

    The broad shadow volume cannot distinguish a tuft from a single wisp.
    Integrate the actual follower widths around individual measured guides.
    Uniform resampling prevents long last segments looking like point clumps.
    """
    from scipy.ndimage import gaussian_filter,map_coordinates
    from hair_guides import sample as arc
    idx=np.flatnonzero(g.observed)
    if not len(idx):return idx,None
    q=g.points[idx]
    d=np.linalg.norm(np.diff(q,axis=1),axis=2).sum(1)
    n=int(np.clip(np.max(d)*1.2,96,672))
    t=np.linspace(0,1,n)
    sample_points=arc(q,np.broadcast_to(t,(len(idx),len(t))))
    # Optical path length through a Gaussian cross-section in millimetres.
    width=np.bincount(data.ids,weights=data.radius.max(1)*2000.,minlength=len(g.points))[idx]
    diameter=width[:,None]*(1.-.14*t-.81*ramp(.89,1.,t))
    sigma=1.48
    lo=q.min((0,1))-6.
    grid=np.ceil(q.max((0,1))+6.-lo)
    pitch=max(1.,np.max(grid)/314)
    volume=np.zeros(np.ceil(grid/pitch).astype(int),'f')
    cell=np.rint((sample_points-lo)/pitch).astype(int)
    area=diameter*d[:,None]/(n-1)
    np.add.at(volume,tuple(cell.reshape(-1,3).T),area.ravel())
    volume=gaussian_filter(volume,sigma/pitch,truncate=3.0)
    density=map_coordinates(volume,((q-lo)/pitch).reshape(-1,3).T,order=1)
    thickness=density.reshape(q.shape[:2])*sigma*np.sqrt(2*np.pi)/pitch**3
    return idx,1.-np.exp(-np.maximum(0.,thickness-.08))


def fibre_occlusion(s,g,data):
    """Per-sample light transmittance of every fibre, quantised later into five bits.

    Sample the occlusion at each fibre, not at its guide. The viewer reads
    a low value as a fibre lying on other fibres and draws it opaque. A
    follower spread to the outside of its clump, or below a guide that
    runs inside the mass, would otherwise inherit the guide's shadow and
    show as a dark, coarse brush at the nape and behind the ears.
    """
    from hair_cards import transmittance
    p,ids=data.positions,data.ids
    n,m=p.shape[:2]
    value=np.empty((n,m))
    gap=np.empty((n,m))
    for i in range(0,n,4096):
        q=p[i:i+4096].astype('f8')
        value[i:i+4096]=gaussian_filter1d(transmittance(s,g,q,s.normal(q)),1.,axis=1)
        gap[i:i+4096]=np.linalg.norm(q-s.surface(unit((q-s.center)/s.axes)),axis=2)
    affected,opacity=tuft_opacity(g,data)
    if len(affected):
        shade=np.ones((len(g.points),m))
        shade[affected]=1.-.138*opacity
        shade=shade[ids]
        # A separated curl has already left its parent's tuft.
        shade[data.loose]=1.
        value*=shade
    # A fibre resting on the skin has nothing underneath it. Where it is
    # also mostly exposed, keep the subpixel coverage of an isolated strand.
    value[(gap<2.5)&(value>=.9)]=1.
    return value


def write_strands(s,g,data,web):
    """GPU texture records in head-local space. Only moving skin links travel over the wire."""
    p,ids=data.positions,data.ids
    n,m=p.shape[:2]
    value=fibre_occlusion(s,g,data)
    tex=np.empty((n,m,4),'<u2')
    tex[:,:,:3]=encode(p,data.lower,data.step)
    # Round down so the motion stays inside the verified envelope.
    amp=data.limits*g.soft[ids,None]*np.linspace(0,1,m)**2.15
    tex[:,:,3]=np.floor(amp*768).clip(0,1023).astype('<u2')
    tex[:,:,3]|=np.rint(value*31.).clip(0,31).astype('<u2')<<10
    live=data.links[:,:,1:].any(-1)
    tex[:,:,3]|=live.astype('<u2')<<15
    flags=g.fringe[ids].astype(int)+2*(g.observed[ids]>0)
    controls=np.stack((g.phase[ids],data.radius.max(1),data.radius[:,0],flags),axis=1).astype('<f4')
    path=web/'strands.bin'
    with path.open('wb') as f:
        from hair_palette import pigment_samples
        controls.tofile(f)
        pigment_samples(s,data).tofile(f)
        tex.tofile(f)
        data.links[live].tofile(f)
    return dict(format=2,points=m,links=int(live.sum()),observed=int((flags>1).sum()),sha256=digest(path),
                origin=(data.lower*.001+s.eye-s.head).tolist(),step=(data.step*.001).tolist(),
                wind=(WIND_MM*.001).tolist(),bytes=path.stat().st_size)


def verify_files(folder,profile):
    """Check length and integrity before allocating arrays from a manifest."""
    if not ('anchors' in profile or 'strands' in profile):return []
    root,meta=profile.get('anchors',{}),profile.get('strands',{})
    guides,n,m,k=root.get('guides'),root.get('strands'),meta.get('points'),meta.get('links')
    if (meta.get('format') not in (1,2) or any(type(a)!=int for a in (guides,n,m,k)) or
        not 0<guides<=n<=200000 or not 1<m<=128 or not n<=k<=n*m):
        raise ValueError('Unexpected strand record counts')
    expected=(20 if meta['format']==2 else 16)*n+8*(n*m+k)
    paths=[folder/'roots.bin',folder/'strands.bin']
    for path,size,record in zip(paths,[8*(guides+n),expected],[root,meta]):
        if path.is_symlink() or not path.is_file() or path.stat().st_size!=size or digest(path)!=record['sha256']:
            raise ValueError('Missing or changed '+path.name)
    vectors=np.asarray([meta[key] for key in ('origin','step','wind')])
    if (vectors.shape!=(3,3) or not np.isfinite(vectors).all() or np.any(vectors[1]<=0) or
        not np.allclose(vectors[2],WIND_MM*.001) or expected!=meta['bytes']):
        raise ValueError('Invalid strand coordinate system')
    return paths


def decode(folder,profile):
    """Mirror the viewer's byte layout without recreating the procedural groom."""
    roots,packed=verify_files(folder,profile)
    a,meta=profile['anchors'],profile['strands']
    n,m=a['strands'],meta['points']
    pins=np.fromfile(roots,'<u2').reshape(-1,4)
    if np.any(np.abs(pins[:,1:].sum(1,dtype=int)-65535)>1):
        raise ValueError('Invalid root weights')
    traits=np.fromfile(packed,'<f4',count=4*n).reshape(n,4)
    observed=int((traits[:,3]>1.5).sum())
    if (not np.isfinite(traits).all() or np.any(traits[:,1:3]<=0) or
            not np.isin(traits[:,3],[0,1,2,3]).all() or meta.get('observed',observed)!=observed):
        raise ValueError('Invalid strand parameters')
    offset=16*n
    if meta['format']==2:
        tone=np.fromfile(packed,'<f4',count=n,offset=offset)
        if not np.isfinite(tone).all() or np.any(np.abs(tone)>1) or np.any(tone==0):
            raise ValueError('Invalid strand pigment')
        offset+=4*n
    tex=np.fromfile(packed,'<u2',offset=offset,count=n*m*4).reshape(n,m,4)
    live=tex[:,:,3]>=32768
    if live.sum()!=meta['links'] or np.any(tex[:,0,3]&1023) or not live[:,0].all():
        raise ValueError('Invalid moving root or link count')
    links=np.zeros(tex.shape,'<u2')
    links[live]=np.fromfile(packed,'<u2',offset=offset+8*n*m).reshape(-1,4)
    if not np.array_equal(links[:,0],pins[a['guides']:]) or links[:,:,1:].sum(2).max()>65536:
        raise ValueError('Mismatched or overweight strand link')
    return pins,traits,tex,links


def positions(s,profile,pins,tex):
    """Decode head-local millimetres. Attachment at the first control is exact."""
    from hair_skin import follow
    meta=profile['strands']
    out=np.asarray(meta['step'],'f')*tex[:,:,:3]+np.asarray(meta['origin'],'f')
    out=(out+(s.head-s.eye).astype('f'))*1000
    out[:,0]=follow(s.tri,s.v,pins[profile['anchors']['guides']:])
    return out


def verify(s,g,folder,profile):
    from hair_skin import follow
    pins,traits,tex,links=decode(folder,profile)
    n=len(g.points)
    if (n!=profile['anchors']['guides'] or g.points.shape[1]!=profile['strands']['points'] or
        links[:,:,0].max()>=len(s.tri) or pins[:,0].max()>=len(s.tri) or
        not np.array_equal(pins[:n],pack(g.triangle,g.bary))):
        raise ValueError('Invalid correspondence to the guide set or head')
    p=positions(s,profile,pins,tex)
    dist=s.ears.distance_at(s.tri,pins[:,0],coefficients(pins))
    if (s.ears.pinna[pins[:,0]].any() or dist.min()<2.74 or
        np.max(np.linalg.norm(follow(s.tri,s.v,pins[:n])-g.points[:,0],axis=1))>.001 or
        len(np.unique(p[:,0],axis=0))!=len(p)):
        raise ValueError('Invalid, duplicate or unbound root')
    for sl in (slice(i,i+4096) for i in range(0,len(p),4096)):
        if (s.collider.trace(p[sl])>=0).any() or (s.collider.curves(p[sl])[0]>=0).any():
            raise ValueError('Decoded strand intersects the fitted head')
