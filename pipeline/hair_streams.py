"""Lift visible 2D strokes onto an observed 3D shell and integrate unoriented paths.

One tangent must project parallel to the visible hair in several cameras and
stay in the tangent plane of the local surface. Each observation contributes
a weighted symmetric matrix. The least-cost direction is the eigenvector
with the smallest eigenvalue. No hair part or style label is needed.
"""
import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from base import unit,ramp
from raster import sample,raster,interp
from hair_orientation import gradients,image_field,line
from hair_reconstruction import portrait,front


def camera(yaw,pitch):
    right=np.array([np.cos(yaw),0,-np.sin(yaw)])
    eye=np.array([np.sin(yaw)*np.cos(pitch),np.sin(pitch),np.cos(yaw)*np.cos(pitch)])
    return np.stack((right,np.cross(right,eye),eye),axis=-1).astype('f')


def dyad(p):
    return p[:,:,None]*p[:,None,:]


def constraint(field,basis,weight):
    axis=line(field)
    normal=axis[:,0:1]*basis[:,1]-axis[:,1:2]*basis[:,0]
    confidence=weight*np.linalg.norm(field,axis=1)
    return dyad(normal)*confidence[:,None,None]


def cameras():
    for yaw in range(8):
        yield camera(yaw*np.pi/4,0.),yaw//2 if yaw%2==0 else None
    for yaw in range(4):
        yield camera(yaw*np.pi/2,.88),None
    yield camera(0,np.pi/2),None
    yield camera(np.pi,-.77),None


def observe(s,geometry,views,photo,basis,index,perception=True):
    """Sample visible hair. The actual head z-buffer rejects the far side of the cavity."""
    v,f,u,rgb,normals=geometry
    local=(v-s.center)@basis
    center=.5*(local.max(0)+local.min(0))
    k=3.1
    w,h=np.ceil(np.ptp(local[:,:2],axis=0)*k+24).astype(int)
    shift=np.array([w/2,h/2,0])-center*[k,k,0]
    hit,b,z=raster(local*[k,k,1]+shift,f,w,h)
    head=(s.v-s.center)@basis
    _,_,skin=raster(head*[k,k,1]+shift,s.tri,w,h)
    valid=(hit>=0)&(z>skin-.12)
    visible=np.nonzero(valid)
    tri=hit[visible]
    uv=interp(u,f,tri,b[visible])
    shade=np.zeros((h,w,3),'uint8')
    shade[visible]=sample(rgb,uv*np.array(rgb.shape[1::-1]))
    normal=np.zeros((h,w,3),'f')
    normal[visible]=normals[tri]
    normal[normal@basis[:,2]<0]*=-1
    # Keep narrow geometric ridges when several locks share one dark texture.
    img=gradients(cv2.cvtColor(shade,cv2.COLOR_BGR2GRAY),valid,scales=(.86,2.1),noise=1.0)
    relief=gradients(normal*52.,valid,scales=(1.03,2.34),noise=2.4)
    # Subsample after filtering. Geometric evidence is independent in each camera.
    y,x=(i*3 for i in np.nonzero(valid[::3,::3]))
    localid=(y,x)
    p=interp(v,f,hit[localid],b[localid])
    n=normal[localid]
    facing=np.clip(n@basis[:,2],.03,1.)
    matrices=constraint(.77*img[localid]+.50*relief[localid],basis,.79)
    if index is not None and views:
        view=views[index]
        coord,depth=view.xy(p)
        weight=sample(view.reliable,coord)*ramp(9.,3.,abs(sample(view.z,coord)-depth))
        field=sample(view.orientation if perception else image_field(view.color,view.color.mean(-1)<194),coord)
        axis=line(field)/view.scale
        field=np.c_[axis[:,0]**2-axis[:,1]**2,2*axis[:,0]*axis[:,1]]*(
            np.linalg.norm(field,axis=1)/np.maximum(1e-8,np.sum(axis**2,axis=1)))[:,None]
        matrices+=constraint(field,basis,4.35*weight)
    if index==0 and photo:
        field,mask,origin,scale=photo
        xy=origin+front(p)*[scale,-scale]
        src=sample(field,xy)
        matrices+=constraint(src,basis,9.3*sample(mask,xy))
    matrices+=dyad(n)*1.76
    weight=.12+.88*facing
    color=shade[localid][:,::-1].astype('f')
    return np.c_[p,matrices.reshape(-1,9),n,color,weight].astype('f')


def combine(rows,pitch):
    """Average votes within physical voxels and preserve disconnected locks."""
    p=rows[:,:3]
    coords=np.floor((p-p.min(0))/pitch).astype('i')
    key=np.ravel_multi_index(coords.T,coords.max(0)+1)
    _,ids=np.unique(key,return_inverse=True)
    total=np.zeros((ids.max()+1,rows.shape[1]),'f')
    rows[:,:-1]*=rows[:,-1:]
    np.add.at(total,ids,rows)
    total[:,:-1]/=total[:,-1:]
    return total


def axes(data):
    """Regularize a line field, never an arbitrarily signed vector field."""
    p=data[:,:3]
    tree=cKDTree(p)
    mat=data[:,3:12]
    sm=np.empty_like(mat)
    for i in range(0,len(p),24000):
        sl=slice(i,i+24000)
        dist,idx=tree.query(p[sl],k=26,workers=4)
        weight=np.minimum(4.,data[idx,-1])/(1+(dist/2.26)**4)
        weight/=np.maximum(weight.sum(1,keepdims=True),1e-12)
        sm[sl]=np.einsum('ij,ijk->ik',weight,mat[idx])
    values,vectors=np.linalg.eigh((.14*mat+.86*sm).reshape(-1,3,3))
    quality=(values[:,1]-values[:,0])/np.maximum(values[:,1],.001)
    normal=vectors[:,:,2]
    normal*=np.where(np.sum(normal*data[:,12:15],axis=1)>0,1,-1)[:,None]
    return np.c_[p,vectors[:,:,0],normal,quality,data[:,15:]].astype('f')


def field(s,d,v,f,u,rgb,views,perception=True):
    cropped,mask,origin,scale,source=portrait(s,d)
    photo=None
    if mask is not None:
        # Process in camera coordinates at a bounded scale irrespective of
        # input resolution, preserving the pupil alignment for projections.
        k=4.2/scale
        shape=tuple(np.maximum(2,np.rint(np.array(mask.shape[::-1])*k)).astype(int))
        cropped=cv2.resize(cropped,shape,interpolation=cv2.INTER_AREA)
        mask=cv2.resize(mask.astype('f'),shape,interpolation=cv2.INTER_LINEAR)
        if source=='cropped mask':
            # Sampling extends the edge pixel, so the cropped edge must
            # carry no orientation weight outside the original image.
            mask*=.5*ramp(0.,.04*s.ipd*scale*k,np.arange(shape[1]))[:,None]
        photo=image_field(cropped[:,:,::-1],mask),mask,origin*k,scale*k
    a,b,c=v[f].transpose(1,0,2)
    normals=unit(np.cross(b-a,c-a)).astype('f')
    geometry=(v,f,u,rgb,normals)
    rows=[observe(s,geometry,views,photo,basis,index,perception) for basis,index in cameras()]
    if sum(map(len,rows))<10000:raise ValueError('Insufficient visible hair on the fitted head')
    return axes(combine(np.concatenate(rows),1.24))


def integrate(data,seeds,step=2.65,samples=117):
    """Follow both signs through an unoriented field. Stop at a gap, cusp or loop."""
    pos,flow=data[:,:3],data[:,3:6]
    tree=cKDTree(pos)
    points=pos[seeds]
    velocity=np.concatenate((flow[seeds],-flow[seeds]))
    n=len(seeds)
    paths=np.empty((2*n,samples+1,3),'f')
    paths[:,0]=np.tile(points,(2,1))
    ids=np.arange(2*n)
    last=np.zeros(2*n,'i')
    for j in range(samples):
        if not len(ids):break
        q=paths[ids,j]
        pred=q+velocity*step
        d,k=tree.query(pred,10,workers=3 if len(ids)>2200 else 1)
        v=flow[k]
        align=np.einsum('ijk,ik->ij',v,velocity)
        w=np.exp(-.5*(d/1.76)**2)*(.15+.85*data[k,9])*(.07+align**2)
        w/=np.maximum(1e-10,w.sum(1,keepdims=True))
        new=unit(np.einsum('ij,ijk->ik',w*np.sign(align),v))
        correction=np.einsum('ij,ijk->ik',w,pos[k])-pred
        correction-=velocity*(correction*velocity).sum(1,keepdims=True)
        heading=unit(.34*velocity+.66*new)
        vel=unit(.5*(velocity+heading)+.51*correction/step)
        tip=q+step*vel
        good=(d[:,0]<3.4)&((velocity*new).sum(1)>.38)
        if j>11:
            seen=paths[ids,:j-9:5]-tip[:,None]
            good&=np.min(np.einsum('ijk,ijk->ij',seen,seen),axis=1)>(step*1.01)**2
        ids=ids[good]
        paths[ids,j+1]=tip[good]
        velocity=unit(.83*heading[good]+.17*vel[good]).astype('f')
        last[ids]=j+1
    dist=np.arange(-samples,samples+1)[None]
    col=np.clip(dist,-last[n:,None],last[:n,None])
    path=paths[np.arange(n)[:,None]+(col<0)*n,abs(col)]
    return path,last[n:],last[:n]


def orient(s,path,left,right):
    """Choose a plausible emergence point near the scalp, independently of hairstyle."""
    mid=path.shape[1]//2
    # Prefer the end close to a real growth site. A small gravity prior
    # resolves paths equally close to skin over their full length.
    idx=np.arange(0,path.shape[1],3)
    p=path[:,idx]
    direction=unit((p-s.center)/s.axes)
    gap=np.linalg.norm(p-s.surface(direction),axis=2)
    growth=sample(s.growth,s.chart(direction))
    cost=gap+np.maximum(0,-growth)*.93-.21*p[:,:,1]-.083*p[:,:,2]
    cost-=.082*abs(idx-mid)
    best=idx[np.argmin(cost,axis=1)]
    reverse=(best>mid)|((best==mid)&(right<left))
    path[reverse]=path[reverse,::-1]
    lo=np.where(reverse,mid-right,mid-left)
    hi=np.where(reverse,mid+left,mid+right)
    best=np.clip(np.where(reverse,2*mid-best,best),lo,hi)
    return path,lo,hi,best


def seeds(s,data):
    rng=np.random.default_rng(s.cfg['seed']+5)
    count=min(len(data),s.cfg['guides']*2)
    ids=rng.choice(len(data),count,replace=False)
    return orient(s,*integrate(data,ids))


def endings(s,path,lo,hi,best):
    """Cut returning paths at a visible rim or when they track their own wake."""
    rows=np.arange(len(path))
    start=best.copy()
    mid=path.shape[1]//2
    # Keep a supported central section when a loop reaches a more plausible
    # root on its return than it had at the observed end.
    start=np.minimum(start,np.maximum(lo,mid-3))
    end=hi.copy()
    for j in range(mid+3,path.shape[1],3):
        live=np.flatnonzero(end>=j)
        if not len(live):break
        diff=path[live,j,None]-path[live,:j-13:2]
        before=(np.arange(0,j-13,2)>=start[live,None])
        close=(np.einsum('ijk,ijk->ij',diff,diff)<6.4**2)&before
        stop=close.any(1)
        end[live[stop]]=j-3
    # In a free-hanging lock a U-turn near the hem is usually the next
    # lock on the surface. Keep compact coils with a short return.
    span=np.arange(path.shape[1])[None,:]
    y=path[:,:,1]
    bottom=np.minimum.accumulate(np.where(span>=start[:,None],y,1.e5),axis=1)
    up=(y-bottom>.61*s.ipd)&(bottom<s.center[1]-.52*s.ipd)&(span>mid)
    cut=np.where(up.any(1),np.argmax(up,axis=1),end)
    end=np.maximum(start+1,np.minimum(cut,end))
    return start,end


def assign(s,roots,tracks,rng):
    """Match observed strands to real follicles, then fill the unobserved underlayers."""
    path,lo,hi,best=tracks
    start,stop=endings(s,path,lo,hi,best)
    n=len(roots)
    mid=path.shape[1]//2
    rows=np.arange(len(path))
    # Give the hair a short tangent approach onto the observed part of the
    # lock. The appropriate distance follows the measured stand-off.
    def landing(p,d):
        radial=s.normal(p)
        base=s.surface(unit((p-s.center)/s.axes))
        h=np.linalg.norm(base-p,axis=-1)
        dt=d-radial*(radial*d).sum(-1,keepdims=True)
        return base-unit(dt)*np.minimum(22.,3.+h*.89)[...,None]
    # Allow a path to start farther along a visible lock if the first
    # landing zone is full. Otherwise every line converging to the same
    # part competes for the same tiny cluster of roots.
    stations=np.minimum(stop-5,mid-3)
    starts=np.maximum(start[:,None],np.rint(start[:,None]+(stations-start)[:,None]*np.linspace(0,1,6)).astype(int))
    p=path[rows[:,None],starts]
    aim=landing(p,path[rows[:,None],starts+1]-p)
    dist,near=cKDTree(roots).query(aim,k=min(32,n),workers=4)
    grade=dist-.72*dist[:,:,:1]+(starts-start[:,None])[:,:,None]*.111
    grade+=.093*np.linalg.norm(aim-p,axis=2)[:,:,None]
    grade+=np.maximum(0.,dist-16.)*.86
    take=np.full(n,-1,'i')
    first=np.zeros(n,'i')
    available=np.ones(n,bool)
    # Count occupancy in physical space. Prefer tracks in uncovered areas,
    # including the ends of loose wisps and loops.
    origin=path.min((0,1))-1.
    cell=np.floor((path-origin)/5.2).astype('i')
    key=np.ravel_multi_index(cell.transpose(2,0,1),cell.max((0,1))+1)
    covered=np.zeros(key.max()+1,'i')
    priority=rng.uniform(0,13,len(start))-(stop-start).clip(0,70)*.074
    priority-=np.minimum(36,np.linalg.norm(aim[:,0]-p[:,0],axis=1))*.31
    priority+=np.maximum(0,dist[:,0,0]-25.)*.14
    count=0
    for i in np.argsort(priority):
        if stop[i]-start[i]<6:continue
        if covered[key[i,mid]]>3:continue
        score=np.where(available[near[i]],grade[i],np.inf)
        j,k=np.unravel_index(int(np.argmin(score)),score.shape)
        if not np.isfinite(score[j,k]) or dist[i,j,k]>max(15.,dist[i,j,0]+6.):continue
        slot=near[i,j,k]
        take[slot]=i
        first[slot]=starts[i,j]
        covered[key[i,first[slot]:stop[i]+1]]+=1
        available[slot]=False
        count+=1
        if count>=.47*n:break
    # Beneath the visible layer, roots can enter any passing lock. Use the
    # closest flow with a tangent lead-in, preserving the surface direction.
    a,b=np.nonzero((np.arange(path.shape[1])>=start[:,None])&
                  (np.arange(path.shape[1])<stop[:,None]-4))
    a,b=a[::3],b[::3]
    target=landing(path[a,b],path[a,b+1]-path[a,b])
    dist,k=cKDTree(target).query(roots[available],k=16,workers=3)
    idx=np.argmin(dist+rng.uniform(0,2.4,dist.shape),axis=1)
    idx=k[np.arange(len(k)),idx]
    take[available]=a[idx]
    first[available]=b[idx]
    return take,first,stop[take],available


def groom(s,data,stats,tracks=None,views=None):
    """Build portable root-to-tip guides from the measured field with no preset comb."""
    from hair_guides import Locks,sample as resample
    from hair_anchors import distribute,border_distance
    from hair_segments import resolve,lift_tangents
    from scipy.interpolate import CubicSpline
    cfg=s.cfg
    n=cfg['guides']
    rng=np.random.default_rng(cfg['seed'])
    roots,tri,weights=distribute(s,n,rng,2.77*np.sqrt(3300/n),6)
    if tracks is None:tracks=seeds(s,data)
    if not np.any(tracks[2]+tracks[1]>=6):
        raise ValueError('No supported trajectories in the hair observations')
    which,start,stop,inner=assign(s,roots,tracks,rng)
    source=tracks[0]
    paths=source[which[:,None],np.minimum(stop[:,None],start[:,None]+np.arange(source.shape[1]))]
    # Ease each root into its first observed tangent using a cubic bridge.
    p0=paths[:,0]
    v0=p0-roots
    gap=np.linalg.norm(v0,axis=1)
    ref=unit(paths[:,2]-paths[:,0])
    normal=s.normal(roots)
    exit_dir=unit(v0+normal*(.3*gap-np.minimum((v0*normal).sum(-1),0))[:,None])
    bridge=np.stack((roots,roots+exit_dir*(gap*.33)[:,None],p0-ref*(gap*.33)[:,None],p0),axis=1)
    t=np.linspace(0,1,7,endpoint=False)
    bezier=np.array([(1-t)**3,3*t*(1-t)**2,3*t**2*(1-t),t**3]).T
    joint=np.einsum('ij,kjl->kil',bezier,bridge)
    # Length follows the available streamline. Hidden, short layers finish
    # earlier, allowing thin tips to leave the silhouette.
    total=(stop-start)*2.65+gap
    end=np.where(inner,rng.uniform(.25,.97,n),rng.uniform(.86,1.,n))
    # A seed was selected for coverage. Do not lose it to random tip break-up.
    reach=(np.minimum(stop,source.shape[1]//2)-start)*2.65+gap
    end[~inner]=np.maximum(end[~inner],(reach/np.maximum(total,1))[~inner])
    border=border_distance(s,roots)
    fringe=border<4.
    fine=(rng.random(n)<cfg['flyaways'])
    thin=fringe&(rng.random(n)<.38)
    end[thin]=np.minimum(end[thin],rng.uniform(.055,.24,thin.sum()))
    fine|=thin
    direction=unit((roots-s.center)/s.axes)
    az=abs(np.arctan2(direction[:,0],direction[:,2]))
    pole=np.arccos(direction[:,1].clip(-1,1))
    sides=ramp(.74,1.5,az)*ramp(2.64,1.84,az)*ramp(.55,1.35,pole)
    nape=ramp(1.85,2.6,az)*ramp(.92,1.66,pole)
    trim=cfg['cut']*(1-sides*(1-cfg['sides']))*(1-nape*(1-cfg['nape']))
    end=np.maximum(end,np.minimum(1,4./np.maximum(1,total)))
    count=65
    t=np.linspace(0,1,count)
    p=resample(np.concatenate((joint,paths),axis=1),end[:,None]*t)
    outward=unit(p-s.center)
    skin=s.surface(unit((p-s.center)/s.axes))
    height=np.maximum(0,(outward*(p-skin)).sum(-1))
    # Reconstruct unseen interior thickness without flattening hanging hair.
    layer=np.where(inner,rng.uniform(.18,.95,n),rng.uniform(.012,.19,n))
    depth=height*ramp(64.,24.,height)*ramp(-79.,-11.,p[:,:,1])
    p-=outward*(depth*layer[:,None])[...,None]
    hug_hairline(s,p,border)
    lower_hairline_band(s,p)
    p=gaussian_filter1d(p,.57,axis=1,mode='nearest')
    redistribute(p,data,~inner)
    from hair_wisps import fit_ears
    free=np.zeros(n,bool)
    observed=np.zeros(n,'i')
    photos=fit_ears(s,views,p,roots,fine,free,stats,rng,observed)
    from hair_forehead import fit_forehead
    fit_forehead(s,p,roots,fine,free,stats,rng)
    from hair_layers import inner_layers,loose
    compact=inner_layers(s,p,data,inner,fine,free,stats)
    if views:
        from hair_tails import fit_tails,rays
        import hair_sections
        measurements=rays(views)
        hair_sections.fit(s,p,free,views,measurements[1],stats['gatheredRegions'],data)
        from hair_tufts import populate
        populate(s,p,data[:,:3],views,observed,fine,free,stats)
        fit_tails(s,p,data,views,observed,fine,free,stats,measurements,photos)
    else:
        loose(s,p,fine,free,inner)
    phase=rng.uniform(-np.pi,np.pi,n)
    scale=np.clip(total*end/114,.09,1.)
    noise=CubicSpline(np.linspace(0,1,11),rng.normal(size=(n,11,3)),axis=1)(t)
    strength=cfg['frizz']*scale*(.44+1.12*fine)
    strength[free]*=.056
    p+=noise*(ramp(0,.22,t)*strength[:,None])[...,None]
    if trim.min()<1.:p=resample(p,trim[:,None]*t)
    if views and observed.any():
        from hair_tails import relax
        relax(p,np.flatnonzero(observed))
    from hair_drape_edge import follow
    follow(s,p,free,stats)
    from hair_profile_lock import attach
    attach(s,p,free,observed,fine,views,stats)
    from hair_infill import volume,shelter
    protected=free|(observed!=0)
    hanging=volume(s,p,protected,fine,stats,views,measurements[1] if views else None)
    # Preserve the gap beneath a tied mass. Its support is determined by
    # the gather and section observations, not the projected density.
    if hanging and not stats.get('gatheredRegions'):
        from hair_fringe import settle
        settle(s,p,protected|(compact>.28),fine,stats)
        shelter(p,s.ipd,protected|(compact>.28),fine,inner,cfg['seed'],stats)
        from hair_comb import fit as comb
        comb(s,p,protected|(compact>.28),fine,stats)
    if not stats.get('gatheredRegions'):
        from hair_comb import temples
        temples(s,p,protected|(compact>.28)|fine,stats)
    from hair_projection import complete
    complete(s,p,free,fine,stats,trim)
    if views:
        from hair_nape import fit as fit_nape
        fit_nape(s,p,views,stats)
    over_helix(s,p)
    p=s.clear(p,.4,rooted=True)
    if stats.get('surfaceFlow'):
        from hair_comb import relax_surface
        relax_surface(s,p,protected|(compact>.28)|fine,stats)
    if observed.any():
        # Smooth the tangent at an occlusion boundary. Allow the SDF to
        # lift a near-ear section as a unit, without an isolated kink.
        q=p[observed>0]
        for _ in range(3):
            v=unit(np.diff(q,axis=1))
            turn=1.-(v[:,1:]*v[:,:-1]).sum(2)
            strength=np.pad(ramp(.012,.14,turn),((0,0),(1,1)))
            strength=gaussian_filter1d(strength,1.3,axis=1)
            strength[:,[0,-1]]=0.
            q+=(gaussian_filter1d(q,1.45,axis=1,mode='nearest')-q)*np.minimum(.75,2.*strength)[...,None]
        p[observed>0]=s.clear(q,.4,rooted=True)
    p[:,0]=roots
    resolve(s,p)
    lift_tangents(s,p,tri)
    if views:
        import hair_coverage
        hair_coverage.fit(s,p,views,measurements[1],observed,stats)
    length=np.linalg.norm(np.diff(p,axis=1),axis=2).sum(1)
    soft=np.minimum(.99,(length/240)**1.56)*(1+.29*fine)
    # Locks close to other strands on all sides are less mobile. A free
    # end far from the head has more room to follow wind or a head turn.
    tips=p[:,-10:]
    skin=s.surface(unit((tips-s.center)/s.axes))
    slack=np.mean(np.linalg.norm(tips-skin,axis=-1),axis=1)
    soft*=.15+.85*ramp(8.,45.,slack)
    # A gathered mass is restrained even when it projects far from skin.
    soft=soft*(1.-.91*compact)+.033*compact
    soft[free]=np.minimum(.64,.15+length[free]/265.)
    # Keep the portion captured by a lock or tie restrained. A short loose
    # tip on a long carrier should move like a short tip in both renderers.
    release=np.zeros(n)
    for guide,_,start,_ in stats.get('separateStrokes',{}).get('guides',[]):
        release[guide]=start
    for tuft in stats.get('tufts',[]):
        release[tuft['guides']]=tuft['release']
    release=np.clip(release/trim,0.,1.)
    released=release>.0
    soft[released]=np.minimum(soft[released],.028+length[released]*(1.-release[released])*.0058)
    stats.update(method='multiview',samples=len(data),traces=len(source),surfaceGuides=int((~inner).sum()),
                 assignedTracks=len(np.unique(which)),approachMm=np.percentile(gap,[50,95,100]).round(2).tolist())
    return Locks(p,tri,weights,fine,fringe,phase,soft,observed,release)


def hug_hairline(s,p,border):
    """Lay the first few centimetres of a hairline guide back onto the skin.

    A root at the edge of the growth region is assigned to the outermost
    observed stroke, and the short bridge climbs straight to the height of
    the reconstructed shell. Where that shell stands well off the temple,
    the lifted roots read as a stepped ladder of separate highlights.
    Real hair leaves the skin at a shallow angle, so remove the height
    along the root section and release it further down the strand.
    """
    edge=ramp(12.,4.,border)
    if not edge.any():return
    arc=np.pad(np.cumsum(np.linalg.norm(np.diff(p,axis=1),axis=2),axis=1),((0,0),(1,0)))
    outward=unit(p-s.center)
    skin=s.surface(unit((p-s.center)/s.axes))
    height=np.maximum(0,(outward*(p-skin)).sum(-1))
    p-=outward*(height*edge[:,None]*ramp(35.,10.,arc))[...,None]


def lower_hairline_band(s,p,keep=.35):
    """Bring the layer passing over the hairline band down towards the skin.

    hug_hairline lays only the root sections of the edge guides back on the
    skin. Longer guides that merely pass over the band can still stand
    7-14 mm off the temple. From an oblique front view the flattened,
    parallel roots then show beneath that raised layer and their primary
    highlights merge into one bright patch. Within 20 mm of the growth
    boundary, fading out by 32 mm, keep only part of any height above 3 mm.
    Behind the ear the band would also flatten the locks gathered into the
    low bun and leave it with a flat lower edge, so it fades out from the
    back of the ear to 30 mm behind it.
    """
    from hair_anchors import border_distance
    distance=border_distance(s,p.reshape(-1,3)).reshape(p.shape[:2])
    _,back,_,_=s.ears.at(p[...,0])
    band=ramp(32.,20.,distance)*(distance>=0)*ramp(back-30.,back,p[...,2])
    if not band.any():return
    outward=unit(p-s.center)
    skin=s.surface(unit((p-s.center)/s.axes))
    height=np.maximum(0,(outward*(p-skin)).sum(-1))
    p-=outward*(np.maximum(0,height-3.)*(1-keep)*band)[...,None]


def over_helix(s,p):
    """Carry the swept-back layer over the top of the ear, not along its rim.

    The preset combs use hair_guides.over_ear for the same arch. Without it
    a reconstructed temple guide can cross the ear below the helix, and the
    collision pass then moves it sideways out of the pinna. Those strands
    rest on the rim as a flat ledge with a hard lower edge. Points that lie
    well below the helix belong to locks falling behind the ear; leave them.
    """
    x,y,z=p.transpose(2,0,1)
    front,back,top,radius=s.ears.at(x[:,0,None])
    u=(z-(.49*front+.51*back))/(.5*(front-back))
    target=top+9.-9.2*u*u
    extent=ramp(.57,.87,abs(x)/s.axes[0])*ramp(radius+26,radius+4,abs(x))
    weight=extent*ramp(1.42,.97,abs(u))*ramp(top-36.,top-30.,y)*ramp(top-27.,top-8.,y[:,:1])
    weight[:,:3]=0.
    # A guide that still drops below the arch within the span of the ear
    # hangs past the pinna. Raising only its upper section would leave the
    # rest to fall vertically across the ear from the top of the arch.
    weight[((abs(u)<1.)&(y<top-36.)).any(1)]=0.
    y+=gaussian_filter1d(np.maximum(0.,target-y)*weight,1.56,axis=1)


def redistribute(p,data,outer):
    """Fit strand density, in addition to the direction of each tuft."""
    source=data[:,:3]
    direction=data[:,3:6]
    for _ in range(3):
        q=p[outer]
        spine=q[:,3:]
        tree=cKDTree(spine.reshape(-1,3))
        d,idx=tree.query(source,workers=4)
        along=unit(np.gradient(spine,axis=1)).reshape(-1,3)
        vec=along[idx]
        w=.11+.89*np.square(np.sum(vec*direction,axis=1))
        w*=ramp(16.,6.,d)
        count=np.bincount(idx,weights=w,minlength=tree.n)
        delta=source-tree.data[idx]
        delta-=vec*(vec*delta).sum(1,keepdims=True)
        push=np.zeros((tree.n,3))
        np.add.at(push,idx,delta*w[:,None])
        count=gaussian_filter1d(count.reshape(spine.shape[:2]),1.25,axis=1)
        push=gaussian_filter1d(push.reshape(spine.shape),1.25,axis=1)
        push/=np.maximum(1.45,count)[...,None]
        step=.84*push/np.maximum(1,np.linalg.norm(push,axis=2,keepdims=True)/1.8)
        q[:,3:]+=step*ramp(0,5,np.arange(spine.shape[1]))[None,:,None]
        p[outer]=q
