"""Head-local, independently streamable glTF hair. No changes to the facial rig."""
import cv2
import numpy as np
from PIL import Image

from base import unit, ramp
from glb import Document
from hair_guides import sample
from hair_segments import resolve
from raster import sample as lookup
from hair_contact import WIND_MM, MAX_DRIVE, allowance
from hair_fibres import interior,limit_caps,fit as fit_fibres
from hair_skin import bind as bind_skin,skin_vertices

ATLAS_DENSITY=(158,116,94,77,59,45,24,11)


def atlas(s, locks, path):
    """Project representative daughter fibres into local ribbon coordinates.

    Distance along a strand is the vertical coordinate. The horizontal
    coordinate is its offset from its parent in a transported frame.
    """
    from hair_guides import children
    from scipy.interpolate import CubicSpline
    rng = np.random.default_rng(s.cfg['seed']+2)
    result = []
    h, w = 2048, 256
    rgb = np.array(s.rgb)
    length = np.linalg.norm(np.diff(locks.points,axis=1),axis=2).sum(1)
    count = locks.points.shape[1]
    t = np.linspace(0,1,count)
    v = np.linspace(0,1,160)
    for i, density in enumerate(ATLAS_DENSITY):
        buf = np.zeros((h,w,4),'uint8')
        buf[:,:,:3] = rgb*.84
        pool = np.flatnonzero(locks.fine==(i>=6))
        if not len(pool):
            pool = np.arange(len(locks.points))
        ids = rng.choice(pool,density)
        p,_,_,_ = children(s,locks,ids,rng)
        # Compare displacements at matching stations, compensating for
        # shorter daughter fibres and frizz at the ends.
        reach = (np.linalg.norm(np.diff(p,axis=1),axis=2).sum(1)/length[ids]).clip(.76,1)
        spine = sample(locks.points[ids],t*reach[:,None])
        _,axis,_ = frames(s,spine,np.zeros((len(p),1,1)))
        dist = ((p-spine)*axis).sum(-1)
        curve = CubicSpline(t,dist,axis=1)(v)
        for strand in curve:
            lateral = strand-strand.mean()+rng.normal(0,1.08)
            x = .5+.465*np.tanh(lateral/4.4)*(.94+.06*np.sin(v*4.)-.17*v**4)
            y = .005+rng.random()**2*.085+v*(.90-rng.random()**4*.22)
            line = np.stack((x*w,y*h),1).round().astype('i')
            tint = rgb*rng.lognormal(.09,.4)
            if rng.random()<s.cfg['silver']:
                tint = np.array([202,198,185])*rng.uniform(.61,1.08)
            cv2.polylines(buf,[line],False,[*np.clip(tint,1,242).tolist(),255],
                          int(rng.choice([1,2,2,3])),cv2.LINE_AA)
        y = np.linspace(0,1,h)[:,None]
        buf[:,:,:3] = buf[:,:,:3]*(.62+.38*ramp(0,.35,y[...,None]))
        buf[:,:,3] = buf[:,:,3]*ramp(0,.045 if i<6 else .083,y)*ramp(1,.79,y)
        result.append(buf)
    Image.fromarray(np.hstack(result)).save(path,compress_level=3)


def transmittance(s, locks, p, normal):
    """Attenuate highlights where other strands cover the sample."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    start = locks.points.min((0,1))-23
    grid = (locks.points-start)/2.4
    volume = np.zeros(np.ceil(grid.max((0,1))+12).astype(int),'f')
    ds = np.linalg.norm(np.gradient(locks.points,axis=1),axis=-1)
    np.add.at(volume,tuple(grid.round().astype(int).reshape(-1,3).T),
              (ds*np.where(locks.fine[:,None],.19,1.)).ravel())
    volume = gaussian_filter(volume,2.1)
    # Integrate towards the top and outside, weighting nearby blockers.
    occlusion = np.zeros(p.shape[:2])
    for step in (2.,6.,11.,18.):
        query = (p+step*(normal+[0,.39,0])-start)/2.4
        occlusion += map_coordinates(volume,query.reshape(-1,3).T,order=1).reshape(occlusion.shape)
    return .29+.71*np.exp(-occlusion*59/len(locks.points))


def frames(s, points, twist):
    """Parallel transport avoids a flip on bends and keeps ribbons readable in profile."""
    tangent = unit(np.gradient(points, axis=1))
    normal = s.normal(points)
    radial = unit((points-s.center)*[1., .055, 1.])
    normal = unit(normal+(radial-normal)*ramp(56, -8, points[..., 1, None]))
    cross = unit(np.cross(tangent, normal))
    for j in range(1, points.shape[1]):
        d, prev = tangent[:, j], cross[:, j-1]
        transported = unit(prev-d*np.sum(d*prev, axis=1, keepdims=True))
        cross[:, j] *= np.where(np.sum(transported*cross[:, j], axis=1) < 0, -1, 1)[:, None]
        cross[:, j] = unit(.83*transported+.17*cross[:, j])
    across = cross*np.cos(twist)+np.cross(tangent, cross)*np.sin(twist)
    return tangent, across, normal


def root_map(s, locks, path):
    """Project the first 32 mm of the brushed locks onto the scalp chart.

    Draw in UV space to preserve coherent direction and sparse temples even
    after the last two levels discard most of the fine silhouette ribbons.
    """
    rng = np.random.default_rng(s.cfg['seed']+4)
    size = 2048
    image = np.zeros((size, size, 4), dtype='uint8')
    rgb = np.asarray(s.rgb)
    crop = not s.cfg['volume'] and s.cfg['style']=='crop'
    image[:, :, :3] = rgb*.59
    # The falloff is shortest at the nape, wider across the frontal wisps.
    depth = cv2.resize(s.growth,(size,size),interpolation=cv2.INTER_AREA)
    image[:, :, 3] = (239*ramp(1, 14, depth)).astype('uint8')
    t = np.linspace(0, 1, 14)
    lengths = np.linalg.norm(np.diff(locks.points, axis=1), axis=-1).sum(1)
    p = sample(locks.points, t*np.minimum(1, 32/lengths[:, None]))
    uv = s.chart(unit((p-s.center)/s.axes))*(size-1)/(s.size-1)
    for guide in rng.permutation(len(uv)):
        base = uv[guide]
        n = (13 if locks.fine[guide] else 30)*(2 if crop else 1)
        scatter = rng.normal(0, 7.9, (n, 1, 2))*(1-.38*t[:, None])
        curve = base + scatter + rng.normal(0, .35, (n, len(t), 2))
        pigment = rgb*rng.lognormal(-.36, .34, (n, 1))
        if crop:
            pigment *= rng.lognormal(.065,.34,(n,1))
            pigment = np.minimum(pigment,1.94*rgb)
            grey=rng.random(n)<s.cfg['silver']*.47
            pigment[grey]=np.array([152,147,137])*rng.uniform(.52,1.,(grey.sum(),1))
        rgba = np.c_[pigment, rng.uniform(165, 255, n)].clip(0, 255)
        for stroke, tint in zip(np.rint(curve).astype('i'), rgba):
            cv2.polylines(image, [stroke], False, tint.tolist(), 1, cv2.LINE_AA)
    opaque = 255 if crop else 244
    image[:, :, 3] = np.maximum(image[:, :, 3], opaque*ramp(.2, 12, depth))
    image[:, :, 3] = image[:, :, 3]*ramp(-3.2, 4.7, depth)
    if hasattr(s,'ears'):
        # Use the same soft temple transition for the Blender skin layer.
        yy,xx=np.indices((size,size),dtype='f')
        vec=np.stack((xx,yy),-1)*(s.size-1)/(size-1)-s.size//2
        b=np.linalg.norm(vec,axis=-1)/s.pitch
        from hair_fit import polar
        use=(depth>-4)&(depth<40)
        theta=np.arctan2(vec[...,0],vec[...,1])
        root=s.surface(polar(theta[use],b[use]))
        density=.28+.72*s.density(root)
        image[:,:,3][use]=(image[:,:,3][use]*density)
    Image.fromarray(image).save(path, compress_level=4)


def undercoat(doc, s, level, texture):
    """Fade a fitted root shadow into the skin beneath sparse and distant cards."""
    # Match the exact triangles of each exported head. A lathed cap bridged
    # the notch behind the ear, leaving a detached hard edge in profile.
    dirs=unit((s.v-s.center)/s.axes)
    uv=s.chart(dirs)
    distance=lookup(s.growth,uv)
    use=(distance[s.tri].max(1)>-4.)&~s.ears.pinna
    vertices,faces=np.unique(s.tri[use],return_inverse=True)
    faces=faces.reshape(-1,3)
    normal=s.normals[vertices]
    p=s.v[vertices]+normal*.16
    position=(p*.001+s.eye-s.head).astype('f')
    peak,falloff=(1.,.085) if not s.cfg['volume'] and s.cfg['style']=='crop' else (.98,.26)
    coverage=ramp(.5,5.,s.ears.distance[vertices])*(peak-falloff*ramp(18,-15,p[:,1]))
    shade=np.c_[np.ones_like(position),coverage]
    doc.material('Root shadow', [1., 1., 1.], .94, dict(base=texture), double=True)
    mat = doc.mat['Root shadow']
    doc.g['materials'][mat]['alphaMode'] = 'BLEND'
    attributes = dict(POSITION=doc.acc(position, True), NORMAL=doc.acc(normal.reshape(-1, 3)),
                      _SCALP=doc.acc(skin_vertices(s.tri,vertices)),
                      COLOR_0=doc.acc(shade), TEXCOORD_0=doc.acc(uv[vertices]/(s.size-1)))
    prim = dict(attributes=attributes, indices=doc.acc(faces.ravel().astype('H')), material=mat)
    for acc in attributes.values():
        doc.g['bufferViews'][doc.g['accessors'][acc]['bufferView']]['target'] = 34962
    doc.g['bufferViews'][doc.g['accessors'][prim['indices']]['bufferView']]['target'] = 34963
    idx = doc.add('meshes', dict(name='Undercoat', primitives=[prim]))
    doc.g['nodes'][0]['children'] = [doc.add('nodes', dict(name='Undercoat', mesh=idx))]
    return len(faces)


def fit_width(s,p,offset):
    """Keep both edges outside the head without moving the centerline."""
    if not getattr(s,'contacts',None):
        return offset
    # A finite width at a surface-bound root puts one half of the ribbon
    # inside the skin. Open it only after the centre line has left the head.
    offset[:,0]=0
    def blocked(center,half):
        edge = np.stack((center-half,center+half),-2)
        dirs = unit((edge-s.center)/s.axes)
        inside = ((s.surface(dirs,True)-edge)*dirs).sum(-1)>-.22
        inside |= s.contacts.height(edge) > edge[...,1]-.08
        return inside.any(-1)
    collision = blocked(p,offset)
    collision[:,0] = False
    if collision.any():
        here,half = p[collision],offset[collision]
        lo,hi = np.zeros(len(here)),np.ones(len(here))
        for _ in range(8):
            trial = (lo+hi)*.5
            bad = blocked(here,half*trial[:,None])
            lo,hi = np.where(bad,lo,trial),np.where(bad,trial,hi)
        offset[collision] *= lo[:,None]
    ids=np.arange(len(p))
    for step in range(10):
        half=offset[ids]
        left,right=p[ids]-half,p[ids]+half
        # Test all triangulation edges, including the crossbars. Narrow at
        # contact rather than moving the whole guide or detaching the root.
        def contacts(surface):
            return ((surface.trace(left)>=0)|(surface.trace(right)>=0)|
                    (surface.trace_diagonal(left,right)>=0)|
                    (surface.test(left[:,1:],right[:,1:])[0]>=0)|
                    interior(surface,np.stack((left,right),axis=2)))
        bad=contacts(s.collider)
        if s.contacts.outfit is not None:bad|=contacts(s.contacts.outfit)
        if not bad.any():break
        active=bad.any(1)
        ids=ids[active]
        touched=np.pad(bad[active],((0,0),(1,0)))|np.pad(bad[active],((0,0),(0,1)))
        half=offset[ids]
        half[touched]*=.65 if step<8 else 0.
        offset[ids]=half
    return offset


def coverage_order(locks, order, scale, budget, weight=None):
    """Keep broad locks through the two reductions while retaining traces.

    Sorting solely by trace support reserves most of the smallest level
    for narrow ribbons. Instead sample each trajectory in four projected
    views. At each step prefer guides with unfilled neighbours in multiple
    views. Keep the same random tie break and a representative share of
    measured traces and fine edge hair. Use the same order at both levels.
    """
    n=len(order)
    if n<=budget or n<64:return order
    g=locks.points[order]
    t=np.linspace(.05,.94,24)[None,:]
    p=sample(g,t)/(.135*scale)
    # Separate the cell ids for each camera. Use a coarse enough grid that
    # a lone flyaway cannot earn a high score by passing through empty space.
    x,y,z=p.transpose(2,0,1)
    keys=[]
    base=0
    for u in (x,z,.707*(x+z),.707*(x-z)):
        pixel=np.rint(np.stack([u,y],axis=-1)).astype(int)
        pixel-=pixel.min((0,1))
        idx=pixel[:,:,0]*(pixel[:,:,1].max()+1)+pixel[:,:,1]
        keys.append(idx+base)
        base+=idx.max()+1
    cells=np.column_stack(keys)
    traced=locks.observed[order]
    fine=locks.fine[order]
    # A thin trace or wisp blocks a fraction of the area of a full lock.
    mass=np.where(fine,.2,1.)*np.where(traced>0,np.clip(.18+.085*traced,.23,1.),1.)
    if weight is not None:mass*=weight[order]
    target=np.bincount(cells.ravel(),weights=np.repeat(mass,cells.shape[1]),minlength=base)
    support=ramp(.6,5.,target)
    count=np.zeros_like(target)
    keep=np.zeros(n,bool)
    chosen=[]
    def add(idx):
        chosen.extend(idx)
        keep[idx]=True
        np.add.at(count,cells[idx],mass[idx,None])
    block=14
    for end in range(block,budget+block,block):
        end=min(end,budget)
        gain=(.14+.86*support)/(1.+count)**.88
        value=gain[cells].mean(1)
        # Preserve evidence across the scalp and around the hairline.
        for kind,weight in ((traced>0,1.+np.minimum(traced,9)*.13),(fine,1.)):
            need=int(np.round(kind.mean()*end))-np.sum(kind&keep)
            if need>0:
                available=np.where(kind&~keep,value*weight,-1.)
                add(np.argsort(-available,kind='stable')[:min(need,end-len(chosen))])
        available=np.where(keep,-1.,value*(.60+.40*mass))
        add(np.argsort(-available,kind='stable')[:end-len(chosen)])
    return order[np.r_[np.array(chosen,int),np.flatnonzero(~keep)]]


def build_level(s, locks, texture, path, level):
    rng = np.random.default_rng(s.cfg['seed']+3)
    # Nested subsets, with the same material choice for every surviving guide.
    n = len(locks.points)
    order = rng.permutation(n)
    if locks.observed.any():
        order=order[np.argsort(-locks.observed[order],kind='stable')]
    long = locks.points.shape[1]>=40
    budgets = [2950, 1450, 675] if long else [2900, 1400, 675]
    budget=budgets[level]
    segments = ([46, 23, 12] if long else [20, 12, 7])[level]
    group = rng.choice([0, 1, 2, 3, 4, 5], n, p=[.21, .22, .19, .16, .15, .07])
    group[locks.fine] = rng.choice([5, 6, 7], locks.fine.sum(), p=[.15, .5, .35])
    twist_seed=rng.uniform(-.86,.86,(n,2))
    ribbon_width=rng.uniform(.71,1.23,n)
    if level:
        # Account for the measured line density of the eight atlas lanes.
        mass=ribbon_width*np.sqrt(np.asarray(ATLAS_DENSITY)[group]/ATLAS_DENSITY[2])
        order=coverage_order(locks,order[:budgets[0]],s.ipd,min(budgets[1],int(n*.59)),mass)
    ids = order[:min(budget, int(n*[1., .59, .29][level]))]
    fine = locks.fine[ids]
    lane = group[ids]
    t = np.linspace(0, 1, segments+1)[None, :]
    p = sample(locks.points[ids], t)
    if getattr(s,'contacts',None):
        if level:
            root,indices,bary=s.bind(unit((p[:,0]-s.center)/s.axes))
            p+=(root-p[:,0])[:,None]*ramp(.3,0.,t)[...,None]
        else:
            indices=locks.triangle[ids]
            bary=locks.bary[ids]
        s.contacts.trim(p)
        p[:,1:] = s.clear(p[:,1:],.32+.17*level)
        tri=s.v[s.tri[indices]]
        axis=unit(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]))
        rise=((p[:,1]-p[:,0])*axis).sum(-1)
        # Even with barycentric motion the first chord of a coarse card
        # spans several triangles. Give it a minimum exit angle so a raised
        # brow cannot overtake the otherwise nearly tangent ribbon.
        angle=.105*np.linalg.norm(p[:,1]-p[:,0],axis=1)
        p[:,1]+=axis*np.maximum(0.,np.maximum(.23,angle)-rise)[:,None]
        resolve(s,p,1)
        # Probe a second path just inside the card. A near-tangent chord can
        # clear the neutral temple by microns yet cut it on a small change of
        # expression. Repair only the affected chords and keep roots fixed.
        inset=unit(p-s.center)*[.14,.28,.40][level]
        inset[:,0]=0
        reserve=p-inset
        resolve(s,reserve,1)
        p=reserve+inset
        resolve(s,p,1)
        from hair_drape import guard_spans
        if guard_spans(s,p,cubic=False):
            reserve=p-inset
            resolve(s,reserve,1)
    # Break up the long edge of each card, with progressively wider low LODs.
    spin = twist_seed[ids]
    twist = (spin[:, :1]+spin[:, 1:]*t)[..., None]
    crop = not s.cfg['volume'] and s.cfg['style']=='crop'
    if crop:
        twist *= .45
    flow, across, normal = frames(s, p, twist)
    width = ribbon_width[ids,None]
    width *= np.where(fine, 1.65, 6.35 if long else 5.7)[:, None]*[1., 1.64, 2.8][level]
    width *= np.clip(np.sqrt(2600/n), .92, 1.72)
    width *= np.where(locks.observed[ids]>0,np.clip(.18+.085*locks.observed[ids],.23,1.),1.)[:,None]
    if crop:
        # Keep short tufts slender as they taper down to the neckline.
        span=np.linalg.norm(np.diff(p,axis=1),axis=-1).sum(axis=1,keepdims=True)
        width *= .31+.37*ramp(6.,38.,span)
    width = width*(.33+.65*np.sin(t*np.pi)**.55-.28*t**6)
    edge = np.array([-1., 1.])[None, None, :, None]
    half = across*width[...,None]*.5
    if getattr(s,'contacts',None):
        rise=((p[:,1]-p[:,0])*axis).sum(-1)
        height=abs((half[:,1]*axis).sum(-1))
        half[:,1]*=np.clip((rise-np.maximum(.16,.88*angle))/np.maximum(height,.001),0,1)[:,None]
    if getattr(s,'contacts',None):
        half=fit_width(s,reserve,half)
    half=fit_width(s,p,half)
    position = p[:, :, None]+half[:, :, None]*edge
    normals = unit(normal[:, :, None]+across[:, :, None]*edge*.25)
    pos = (position.reshape(-1, 3)*.001+s.eye-s.head).astype('f')
    uv = np.empty((*position.shape[:-1], 2), 'f')
    uv[..., 0] = (lane[:, None, None]+np.array([.008, .992]))/8.
    uv[..., 1] = t[..., None]
    i = np.arange(len(pos)).reshape(len(ids), -1, 2)[:, :-1, 0].ravel()
    tri = (i[:, None]+[0, 1, 3, 0, 3, 2]).astype('I' if len(pos)>65535 else 'H')
    doc = Document(None, 0, 1, 'Hair', min(1,level))
    doc.material('Cortex', [1., 1., 1.], s.cfg['roughness']+.19, dict(base=texture), alpha=True)
    doc.g['materials'][0]['alphaCutoff'] = .29
    dirs = unit((p-s.center)/s.axes)
    gap = np.linalg.norm(s.surface(dirs)-p, axis=-1)
    occlusion = (.38+.62*ramp(0, 15, gap))*(.79+.21*ramp(-45, 98, p[..., 1]))
    occlusion *= transmittance(s,locks,p,normal)
    from hair_palette import regional
    tint = occlusion*rng.uniform(.78,1.,(n,1))[ids]
    tint *= (1.+regional(s,locks.points[ids,0]))[:,None]*(.95+.13*t)
    np.clip(tint,0.,1.,out=tint)
    distance = np.cumsum(np.c_[np.zeros(len(p)),np.linalg.norm(np.diff(p,axis=1),axis=-1)],axis=1)
    edge = (locks.fringe[ids]|fine)[:,None]
    density=s.density(p[:,0])[:,None]
    emergence=np.minimum(np.where(edge,12.,5.),np.maximum(2.,distance[:,-1:]*.45))
    opacity = ramp(0,emergence,distance)*np.where(fine,.73,1.)[:,None]*density
    if crop:
        opacity *= .56+.38*ramp(10.,35.,span)
    rgb = np.broadcast_to(np.repeat(tint.ravel(), 2)[:, None], pos.shape)
    attrs = dict(POSITION=doc.acc(pos, True), NORMAL=doc.acc(normals.reshape(-1, 3)), COLOR_0=doc.acc(np.c_[rgb, np.repeat(opacity.ravel(),2)]),
                 TEXCOORD_0=doc.acc(uv.reshape(-1, 2)),
                 _FLOW=doc.acc(np.repeat(flow.reshape(-1, 3), 2, axis=0)))
    if getattr(s,'contacts',None):
        links=bind_skin(s,p,indices,bary)
        attrs['_SCALP']=doc.acc(np.repeat(links.reshape(-1,4),2,axis=0))
    # Resolve a travelling gust into three linear bases. The same wave and
    # mobility are evaluated by Blender. The first point on each edge is pinned.
    phase = locks.phase[ids, None]*.21-t*.92
    mobility = locks.soft[ids]
    limit = allowance(s,p,mobility,position,locks.release[ids])
    response = mobility[:, None]*t**2.15*limit
    travel = response[...,None]*(MAX_DRIVE*WIND_MM)
    if not level:
        # Additional flyaway displacement is reserved for the free silhouette.
        # On short temple hairs stay within the collision-tested card width.
        cost=response*np.linalg.norm(WIND_MM)*MAX_DRIVE+np.linalg.norm(half,axis=-1)*1.6
        room=ramp(2.,12.,gap-cost)*ramp(12,40,distance[:,-1:])
        shade=np.broadcast_to(density*(.67+.33*ramp(6.,22.,distance[:,-1:])),room.shape)
        settings=np.stack((room,shade,np.ones_like(room)),axis=-1).astype('f')
        fit_fibres(s.collider,position,flow.astype('f'),uv[:,:,0],settings,s.cfg['style'],travel)
        attrs['_GROOM']=doc.acc(np.repeat(settings.reshape(-1,3),2,axis=0))
    limit_caps(s.collider,position,travel)
    outfit=getattr(getattr(s,'contacts',None),'outfit',None)
    if outfit is not None:limit_caps(outfit,position,travel)
    bend = travel*(.001/MAX_DRIVE)
    targets = []
    for weight in (np.ones_like(t), np.cos(phase), np.sin(phase)):
        delta = np.repeat((bend*weight[..., None]).reshape(-1, 3), 2, axis=0)
        targets.append({'POSITION':doc.acc(delta, True)})
    prim = dict(attributes=attrs, material=0, indices=doc.acc(tri.ravel()), targets=targets)
    for block in (attrs, *targets):
        for acc in block.values():
            doc.g['bufferViews'][doc.g['accessors'][acc]['bufferView']]['target'] = 34962
    doc.g['bufferViews'][doc.g['accessors'][prim['indices']]['bufferView']]['target'] = 34963
    doc.g['meshes'].append(dict(name='Locks', primitives=[prim], weights=[0., 0., 0.],
                                extras=dict(targetNames=['Sway', 'GustSin', 'GustCos'])))
    doc.g['nodes'][0]['mesh'] = 0
    base = undercoat(doc, s, level, texture.with_name('roots.png'))
    seconds = np.linspace(0, 4, 121, dtype='f')
    power = .82*np.sin(seconds*np.pi/4)**2
    gust = np.column_stack((power*.56, power*.44*np.sin(seconds*np.pi), power*.44*np.cos(seconds*np.pi)))
    doc.g['animations'] = [dict(name='Sea breeze', channels=[dict(sampler=0, target=dict(node=0, path='weights'))],
                                samplers=[dict(input=doc.acc(seconds, True), output=doc.acc(gust.ravel()))])]
    doc.write(path)
    return dict(cards=len(ids), triangles=len(tri)*2+base, undercoat=base, segments=segments, bytes=path.stat().st_size)
