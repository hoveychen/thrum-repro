"""Reproducible, editable locks. One guide set feeds Blender strands and realtime ribbons."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from base import unit, ramp
from hair_fit import polar
from hair_segments import resolve


@dataclass
class Locks:
    points: np.ndarray
    triangle: np.ndarray
    bary: np.ndarray
    fine: np.ndarray
    fringe: np.ndarray
    phase: np.ndarray
    soft: np.ndarray
    observed: np.ndarray | None = None
    release: np.ndarray | None = None

    def __post_init__(self):
        # A nonzero value is the optical budget of a separate, observed
        # stroke. Ordinary guides share the remaining area sample.
        if self.observed is None:self.observed=np.zeros(len(self.points),'i')
        if self.release is None:self.release=np.zeros(len(self.points),'f')
        if (self.release.shape!=self.soft.shape or not np.isfinite(self.release).all()
                or np.any((self.release<0)|(self.release>1))):
            raise ValueError('Invalid strand release fractions')


def sample(points, fraction):
    """Arc-length cuts, even for locks winding at different rates."""
    d = np.linalg.norm(np.diff(points, axis=1), axis=2)
    s = np.cumsum(np.c_[np.zeros(len(d)), np.maximum(d, 1e-6)], axis=1)
    target = np.clip(fraction, 0, 1)*s[:, -1:]
    # Use disjoint intervals so a single search handles the entire batch.
    offset = np.arange(len(s))[:, None]*(s.max()+1.)
    i = np.searchsorted((s+offset).ravel(), target+offset, 'right') - 1
    i = np.minimum(i, np.arange(len(s))[:, None]*s.shape[1]+s.shape[1]-2)
    flat = points.reshape(-1, points.shape[-1])
    t = (target-s.ravel()[i])/np.maximum(s.ravel()[i+1]-s.ravel()[i], 1e-8)
    return flat[i] + (flat[i+1]-flat[i])*t[..., None]


def sweep(s, q, t, rng, fly, crop):
    cfg = s.cfg
    x, y, z = q.T[:, :, None]
    top = ramp(.24, .81, y)*ramp(-.85, .45, z)
    lift = (2.1 + (2 if crop else 16)*top)*cfg['lift']*rng.uniform(.5, 1.34, x.shape)
    lift *= 1 + .37*fly
    # Comb the forelock away from a movable part and roll it over the crown.
    side = np.tanh((x-cfg['part'])*7.)
    wave = np.sin(t*3.1)
    push = (.24 if crop else 1.)*rng.uniform(.83, 1.22, x.shape)
    rear = ramp(.08, -.68, z)
    length = push*(.33+top*.79) + (.16 if crop else 0)
    phi = np.arctan2(z, y) - length*t
    lam = np.arcsin(np.clip(x, -.9999, .9999))
    lam = lam + (.132*side*wave - cfg['part']*.75*t + .035*np.sin(t*8+x*12))*top*push
    dirs = np.stack((np.sin(lam), np.cos(lam)*np.cos(phi), np.cos(lam)*np.sin(phi)), -1)
    # At the temples a vertical path turns towards the occiput. Avoid a
    # singularity along the ear-to-ear axis of the swept chart.
    down = np.concatenate((x*0, -.18-.62*rear, -.82+.63*rear), 1)
    # A close crop lies flat. It needs enough comb on the sides to overlap
    # neighbouring tufts, especially where the scalp normal is horizontal.
    travel = t*push*(1.04 if crop else .44)
    slope = unit(q[:, None] + down[:, None]*travel[..., None])
    dirs = unit(slope + (dirs-slope)*ramp(.25, .79, y)[..., None])
    base = s.surface(dirs)
    height = lift*(np.sin(t*2.85)**.82 + .26*t)
    return base + s.normal(base)*height[..., None]


def families(s, q, count, rng):
    """Lloyd relaxation on the scalp with a hard boundary at the part."""
    root = s.surface(q)
    partition = np.sign(q[:,0]-s.cfg['part']*ramp(-.65,.25,q[:,2]))
    space = np.c_[root, partition*130]
    centers = space[rng.choice(len(q), size=min(len(q),count), replace=False)]
    for _ in range(3):
        assigned = cKDTree(centers).query(space)[1]
        weights = np.bincount(assigned, minlength=len(centers)).clip(1)
        means = np.zeros_like(centers)
        np.add.at(means, assigned, space)
        centers = means/weights[:,None]
    parent = cKDTree(space).query(centers)[1]
    return parent[cKDTree(centers).query(space)[1]]


def curl(s, q, t, rng, fly):
    """Make layered, broken curls. Match the cap and curtain separately.

    The cap fans out from the part. Below the temples each family follows
    the scanned radial profile with an independent winding and taper.
    """
    cfg = s.cfg
    n = len(q)
    root = s.surface(q)
    parent = families(s,q,225,rng)
    x,y,z = q.T
    side = np.where(x < cfg['part']*ramp(-.65,.25,z),-1,1)
    front = ramp(-.02,.86,z)
    crown = ramp(.06,.91,y)
    back = ramp(-.05,-.86,z)
    # The crown forms the outside layer. Some families finish early,
    # leaving a few long separating ringlets below the bob.
    layer = np.clip(.08+.74*crown+.18*front+rng.normal(0,.14,n),0,1)
    a = side*(1.68-.71*front+back*(1.45-abs(x)) + rng.normal(0,.19,n))
    a += .16*(side>0)*front
    a = np.where(abs(a)<.835,.835*side,a)
    radial = np.stack((np.sin(a), x*0, np.cos(a)),1)
    across = np.stack((np.cos(a), x*0,-np.sin(a)),1)
    # Short, less regular arcs around the temples.
    start = np.minimum(root[:,1]+1,22+28*layer)
    end = np.minimum(start-30,-s.ipd*(1.64-.42*layer)+rng.normal(0,9,n))
    end += 11*front+np.maximum(0,(rng.random(n)-.78))*144
    u = np.linspace(0,1,6)
    heights = start[:,None]+(end-start)[:,None]*u
    envelope = np.linalg.norm(s.axes*radial,axis=1)[:,None]+42+9*np.sin(np.pi*u)
    inner = (np.linalg.norm(s.axes*radial,axis=1)[:,None]-3-12*u)
    radius = inner+(envelope-inner)*(.22+.83*layer[:,None])*cfg['lift']
    radius -= 8*u**5
    curtain = s.center+radial[:,None]*radius[...,None]
    curtain[:,:,1] = heights
    curtain[:,:,2] -= (front*(11+23*(side>0)))[:,None]*u
    curtain[:,:,0] += (front*side*3)[:,None]
    # Lift from the forehead, arc across the crown, then turn into
    # gravity. Keep this part slightly flatter on the exposed side.
    d = unit((curtain[:,0]-s.center)/s.axes)
    blend = np.array([.16,.43,.72])[None,:,None]
    dirs = unit(q[:,None]+(d-q)[:,None]*blend)
    base = s.surface(dirs)
    lift = np.broadcast_to(np.array([9.,20.,24.]),base.shape[:2]).copy()
    lift *= (.42+.62*layer[:,None])*cfg['lift']
    cap = base+s.normal(base)*lift[...,None]
    cap[:,:,1] += (front*7+layer*2)[:,None]*np.array([.78,1,.47])
    cap[:,:,2] += front[:,None]*np.array([5,6,3])
    path = np.concatenate((root[:,None],cap,curtain),axis=1)
    curve = CubicSpline([0,.076,.193,.307,.42,.535,.651,.768,.884,1],path,axis=1,bc_type='natural')(t.ravel())
    curve = sample(curve,t)
    length = np.linalg.norm(np.diff(curve,axis=1),axis=2).sum(1)
    # A variable pitch and handedness keep gaps open between locks.
    phase = rng.uniform(-np.pi,np.pi,(n,1))
    frequency = length[:,None]/rng.uniform(51,93,(n,1))
    handedness = np.where(rng.random(n)<.27,-1,1)*side
    spin = phase+2*np.pi*handedness[:,None]*frequency*(.73*t+.27*t*t)
    spin += .55*np.sin(phase+t*11.)
    amp = (rng.uniform(4.2,11.8,(n,1))*cfg['curl']*ramp(0,.25,t)*
           (.78+.22*np.sin(phase+t*7.))*(.73+.43*t))
    tangent = unit(np.gradient(curve,axis=1))
    lateral = unit(np.cross(tangent,radial[:,None]))
    # Avoid singular frame rotations through the crown.
    lateral = unit(across[:,None]+(lateral*np.sign((lateral*across[:,None]).sum(-1,keepdims=True))-across[:,None])*.42)
    normal = unit(np.cross(lateral,tangent))
    curve += amp[...,None]*(normal*np.cos(spin)[...,None]+lateral*np.sin(spin)[...,None])
    curve[:,:,1] += amp*.4*np.cos(spin+.72)
    # Families converge close to the root. Smaller groups split again at
    # the ends so that the last visible hairs never form a flat edge.
    master = curve[parent]
    falloff = (.83+.16*cfg['clump'])*ramp(0,.25,t)
    disp = (curve-master)*(1-falloff[...,None])
    split = rng.uniform(.7,3.8,(n,1))*(1+.88*fly)*ramp(.04,.44,t)
    fork = rng.normal(0,.39,(n,1))+spin[parent]*rng.uniform(.86,1.18,(n,1))
    disp += split[...,None]*(lateral[parent]*np.cos(fork)[...,None]+normal[parent]*np.sin(fork)[...,None])
    return master+disp


def gather(s,q,t,rng,fly):
    """Comb to the nape in a scalp chart, with a lofted forelock and a wound low knot."""
    cfg = s.cfg
    x,y,z = q.T[:,:,None]
    side = np.tanh((x-cfg['part']*ramp(-.77,.67,z))*11)
    u = np.minimum(1.,t/.65)
    temple = ramp(.58,.91,abs(x))*ramp(.68,.09,y)
    front = ramp(-.38,.79,z)
    layer = rng.uniform(.03,1.,x.shape)
    # A strand travelling around the temple goes behind the ear,
    # whereas a crown strand takes a shorter path over the skull.
    lift = (.57+.42*front)*ramp(-.29,.62,y)
    around = .21*side*front+.087*side*y
    around += .035*np.sin(x*11+y*18)*front
    bend = np.concatenate((1.08*x+around, .36*y+lift+.13*temple, -.29+.16*z),1)
    target = np.concatenate((.092*x,-.53+.12*y,-1.+0*x),1)
    # Interpolate around the crown in a normalized quadratic arc.
    dirs = unit(q[:,None]*(1-u[...,None])**2 + bend[:,None]*(2*u*(1-u))[...,None]
                +target[:,None]*u[...,None]**2)
    around_ear = ramp(.55,.89,abs(dirs[:,:,0]))*ramp(-.72,-.27,dirs[:,:,2])
    arc = np.maximum(0,.107+.048*layer-dirs[:,:,1])*around_ear
    dirs[:,:,1] += arc*ramp(0,.29,u)
    dirs = unit(dirs)
    if hasattr(s,'ears'):
        # A lock already behind the ear travels straight to the tie. Only
        # anterior roots should climb over the helix.
        root=s.surface(q)
        _,ear_back,ear_top,_=s.ears.at(x)
        behind=ramp(ear_back+10.,ear_back-11.,root[:,2,None])*ramp(ear_top+42.,ear_top,root[:,1,None])
        comb=unit(q[:,None]*(1-u[...,None])+target[:,None]*u[...,None]+
                  np.sin(np.pi*u)[...,None]*np.concatenate((.06*x,.037*layer,-.082+0*x),1)[:,None])
        dirs=unit(dirs+(comb-dirs)*behind[...,None])
    bed = s.surface(dirs)
    wave = np.sin(11*x+19*y-6*z)+.46*np.cos(23*y+11*z+5*x)
    amount = (3+10*ramp(.28,.92,y))*(.48+.92*layer+.145*wave)*cfg['lift']
    offset = amount*np.sin(u*2.99)**.84+8*u**5
    offset += front*layer*np.sin(u*4.9)*4.1 + fly*ramp(0,.25,u)*(4.9-4*u)
    bed += s.normal(bed)*offset[...,None]
    # The tie is a short shared transition. The coil narrows into itself
    # rather than making an empty hole at its centre.
    center = [0,-.89*s.ipd,s.center[2]-s.axes[2]-.32*s.ipd]
    anchor = np.concatenate((7*x,-.54*s.ipd+7*y,center[2]+20+6*z),1)
    bed = bed+(anchor[:,None]-bed)*ramp(.52,.672,t)[...,None]
    h = ramp(.644,.746,t)
    w = ramp(.65,1.,t)
    twist = np.arctan2(y,x)+np.maximum(t-.65,0)*15
    angle = 1.64+.88*x+.41*y+np.maximum(t-.665,0)*(17.5+3.1*wave+rng.uniform(-1,1,x.shape))
    r = ((.24+.19*y)*s.ipd+4*np.sin(twist)+8*x)*(1-.64*w)
    r += rng.uniform(-2,3,x.shape)+4.8*wave
    bun = np.stack((center[0]+r*np.cos(angle)+7*x, center[1]+10+.92*r*np.sin(angle)+4*z,
                    center[2]+5+9*np.cos(twist)+9*np.sin(2*angle)+8*x),-1)
    # A few unruly groups curl free of the coil. Give them shared
    # direction at the base and let the longest ends drop below the tie.
    tail = ramp(.807,1,t)*fly
    wave = np.cos(7*t+2*x)
    bun[:,:,1] -= tail*(25+24*wave+rng.uniform(-6,10,x.shape))
    bun[:,:,0] += tail*(x*25+6*np.sin(23*t))
    bun[:,:,2] -= tail*(22+14*y)
    return bed*(1-h[...,None])+bun*h[...,None]


def tuck(s,p,t):
    """Fan the temple layer over the helix, then let it fall behind the ear."""
    amount = s.cfg['tuck']
    if not amount:
        return
    sign = np.sign(amount)
    x,y,z = p.transpose(2,0,1)
    behind = s.ears.at(sign)[1]-10. if hasattr(s,'ears') else s.center[2]-.48*s.axes[2]
    # Determine the fold from the complete guide. Re-deciding at every
    # point along a spiral would produce a sawtooth at the ear.
    temple = ramp(.54,1.,sign*x/s.axes[0])*ramp(.79,.15,y/s.ipd)
    cover = np.max(temple,axis=1,keepdims=True)*ramp(.94,.065,y/s.ipd)
    cover *= ramp(.03,.33,t)*abs(amount)
    cover = gaussian_filter1d(cover,2.4,axis=1)
    # Give folded locks clearance instead of pulling through the pinna.
    x += sign*(.057*s.axes[0])*np.sin(2.6*cover)
    z -= np.maximum(0,z-behind)*cover


def over_ear(s,p,short,wisps):
    """Carry the lower combed layer across the arch before turning down at the nape."""
    x,y,z=p.transpose(2,0,1)
    front,back,top,radius=s.ears.at(x[:,0,None])
    style=s.cfg['style']
    if style=='curls':
        selected=(x[:,0]*s.cfg['tuck']>0)&~short
    else:
        selected=~short
    selected&=~wisps
    # Allow short hairs in front of the ear to keep growing down, and the
    # rest to clear the helix. The outside of a loose curl can pass freely.
    taper=ramp(0,1.,np.linspace(0,1,p.shape[1])/.105)
    extent=ramp(.57,.87,abs(x)/s.axes[0])*ramp(radius+26,radius+4,abs(x))
    center=.49*front+.51*back
    span=.5*(front-back)
    u=(z-center)/span
    target=top+5.6-9.2*u*u
    influence=extent*ramp(1.42,.97,abs(u))*selected[:,None]
    # Limit the transition from the root, and preserve locks whose entire
    # trajectory lies beneath the ear.
    influence*=ramp(top-27.,top-8.,y[:,:1])*taper
    lift=gaussian_filter1d(np.maximum(0.,target-y)*influence,1.56,axis=1)
    y+=lift


def hairline(s, p, a, b, t, fringe, roots, rng):
    """Wispy strands along the frontal border grow in small, irregular arcs."""
    selected = fringe & (abs(a)<1.17)
    n = selected.sum()
    if not n:
        return
    start = a[selected,None]
    sign = np.sign(start-s.cfg['part'])
    sign[(rng.random(n)<.13)&(abs(start[:,0])<.7)]*=-1
    length = rng.uniform(.10,.43,(n,1))
    az = start+sign*t*length
    usual = b[selected,None]-rng.uniform(.13,.41,(n,1))*t
    # A few vellus hairs actually trace the changing hairline. Keep a
    # smooth wave and drift back into the denser root area at the tip.
    along = s.limit(az)+rng.uniform(-.016,.031,(n,1))+np.sin(t*5.58)*.026
    crossed = rng.random((n,1))<.085
    el = np.where(crossed,usual+(along-usual)*ramp(0,.37,t),usual)
    if hasattr(s,'edge'):
        # Follow physical arc length on the measured edge. Jumping between
        # adjacent radial limits draws straight wires across receding corners.
        directions=polar(*s.edge.T)
        edge=unit(gaussian_filter1d(directions,6.,axis=0,mode='wrap'))
        surface=s.surface(edge)
        index=cKDTree(surface).query(roots[selected])[1]
        surface=np.concatenate((surface,surface[:1]))
        steps=np.linalg.norm(np.diff(surface,axis=0),axis=-1)
        distance=np.r_[0,np.cumsum(steps)]
        winding=np.sign(np.median(np.diff(np.unwrap(s.edge[:,0]))))
        target=(distance[index,None]+(winding or 1.)*sign*t*length*s.axes[0])%distance[-1]
        traced=unit(np.stack([np.interp(target,distance,np.r_[axis,axis[0]]) for axis in edge.T],-1))
        az=np.arctan2(traced[:,:,0],traced[:,:,2])
        curve=np.arccos(traced[:,:,1].clip(-1,1))
        offset=b[selected,None]-curve[:,:1]
        fly=.024*np.sin(t*5.58+start*7)*np.sin(t*2.85)
        inward=np.where(crossed,.029*t, (b[selected,None]-usual)*.68)
        el=curve+offset*(1.-t)+fly-inward
    path = s.surface(polar(az,el))
    if hasattr(s,'edge'):
        # A brushed fringe grows into the first layer of long hair. Let a
        # minority skirt the edge, otherwise the tips outline the entire mask.
        original=p[selected]
        total=np.linalg.norm(np.diff(original,axis=1),axis=2).sum(1,keepdims=True)
        amount=(length*s.axes[0]*1.3/np.maximum(total,.01)).clip(.02,.85)
        comb=sample(original,t*amount)
        comb=s.surface(unit((comb-s.center)/s.axes))
        blend=np.where(crossed,.11,.73+.14*np.sin(start*9.3+length*39.))
        path=path+(comb-path)*blend[...,None]
        path=s.surface(unit((path-s.center)/s.axes))
    h = rng.uniform(.86,3.8,(n,1))*np.sin(t*2.67)
    path += s.normal(path)*h[...,None]
    path[:,0] = roots[selected]
    p[selected] = path


def part_layer(s,roots,tri,bary,p,t,available):
    """Shorter crown locks hide the undercoat where the long curls diverge."""
    from raster import sample as lookup
    rng=np.random.default_rng(s.cfg['seed']+319)
    n=min(int(len(roots)*.051),int(available.sum()))
    if not n:return
    # Sample the part in head-local space and keep only measured scalp.
    # Roll several adjacent families at different heights over each lip.
    lip=rng.choice([-1.,1.],n*4)
    theta=rng.uniform(-.11,1.06,len(lip))
    x=s.cfg['part']*ramp(-.65,.25,np.sin(theta))+.011*np.sin(theta*19)
    x+=lip*rng.uniform(.003,.084,len(lip))
    r=np.sqrt(1-x*x)
    q=np.stack((x,r*np.cos(theta),r*np.sin(theta)),1)
    sel=np.flatnonzero(lookup(s.growth,s.chart(q))>.69)[:n]
    if not len(sel):return
    ids=rng.choice(np.flatnonzero(available),len(sel),replace=False)
    start=q[sel]
    sign=lip[sel,None]
    turn=theta[sel,None]
    u=t*rng.uniform(.67,1.24,sign.shape)
    along=turn-.24*u+.047*np.sin(6*u+10*turn)*np.sin(2.4*u)
    roll=np.arcsin(start[:,0,None])+sign*u*(.88+.12*np.cos(17*turn))
    # First lift each lip into the part. A few locks turn over the
    # centreline before sweeping to their side. Leave the hairline open.
    bend=.078+.026*np.cos(turn*37.+sign)+rng.normal(.0,.018,sign.shape)
    roll-=sign*bend*ramp(1.02,.64,turn)*np.sin(10.3*t)*ramp(.34,.17,t)
    dirs=np.stack((np.sin(roll),np.cos(roll)*np.cos(along),np.cos(roll)*np.sin(along)),-1)
    bed=s.surface(dirs)
    phase=turn*26.+rng.normal(0,.27,turn.shape)
    lift=(7.+4.*np.sin(phase)+rng.uniform(1,7,turn.shape))*s.cfg['lift']
    wave=np.sin(phase+u*10.)*4.3*s.cfg['curl']
    height=np.sin(t*2.88)*(lift+wave)+2.4*np.sin(t*6.4)
    bed+=s.normal(bed)*height[...,None]
    bed[:,:,2]+=np.sin(t*3.)*(np.sin(phase+u*7.)*3.1+3.*turn)
    roots[ids],tri[ids],bary[ids]=s.bind(start)
    p[ids]=bed


def crown_turn(s,roots,p,t,available):
    """Turn a few families down the rear crown where the two sides of a part meet.

    The long curls fan sideways to frame the face. Let some of the existing
    follicles at the end of the part comb back instead. Use correlated bends
    for nearby roots so they roll as locks and break up individually at the tip.
    """
    rng=np.random.default_rng(s.cfg['seed']+572)
    q=unit((roots-s.center)/s.axes)
    theta=np.arctan2(q[:,2],q[:,1])
    center=s.cfg['part']*ramp(-.85,.29,np.sin(theta))
    side=q[:,0]-center
    distance=np.hypot(side/.75,(theta+.25)/.54)
    use=available&(rng.random(len(q))<.84*ramp(1.,.53,distance))
    if not use.any():return
    x=q[use,0,None]
    turn=theta[use,None]
    curl=s.cfg['curl']
    roll=np.arcsin(x)
    phase=15.*x+4.*turn+rng.normal(0,.28,x.shape)
    reach=rng.uniform(.91,1.34,x.shape)
    u=t*reach
    angle=turn-u+.052*curl*np.sin(phase+u*7.)*np.sin(t*3.)
    # The crown continues the sweep from the forelock then fans out.
    roll=roll+u*(.27*x-.34*s.cfg['part'])+curl*.092*np.sin(phase+u*6.)*np.sin(t*2.9)
    direction=np.stack((np.sin(roll),np.cos(roll)*np.cos(angle),np.cos(roll)*np.sin(angle)),-1)
    bed=s.surface(direction)
    rise=18.+rng.uniform(-5.,8.,x.shape)+3.*np.sin(phase*1.7)
    wave=5.*curl*np.sin(phase+u*10.)
    height=np.sin(t*2.51)*(rise+wave)*s.cfg['lift']+3.*np.sin(t*5.7)
    p[use]=bed+s.normal(bed)*height[...,None]


def guides(s):
    """Return ready-to-wear guides for previews and field comparisons."""
    from hair_drape import dress
    return dress(s,define_locks(s,master_guides(s)))


def master_guides(s):
    if s.volume is not None:
        return s.volume.reconstruct(s)
    cfg = s.cfg
    rng = np.random.default_rng(cfg['seed'])
    n = cfg['guides']
    # Uniform solid angle by rejection. A separate stochastic fringe softens
    # the hairline, without a solid strip of roots at the boundary.
    a = rng.uniform(-np.pi, np.pi, n*6)
    b = np.arccos(rng.uniform(-.88, 1, len(a)))
    if hasattr(s,'growth'):
        from raster import sample as lookup
        valid = np.flatnonzero(lookup(s.growth,s.chart(polar(a,b)))>.15)[:n]
    else:
        valid = np.flatnonzero(b < s.limit(a))[:n]
    if len(valid)!=n:raise ValueError('Insufficient scalp area for the requested guide count')
    a, b = a[valid], b[valid]
    fringe = rng.random(n) < .14
    if hasattr(s,'edge'):
        edge=s.edge[abs(s.edge[:,0])<1.46]
        a[fringe],b[fringe]=edge[rng.choice(len(edge),fringe.sum())].T
    else:
        a[fringe] = rng.uniform(-1.48, 1.48, fringe.sum())
        b[fringe] = s.limit(a[fringe])
    b[fringe] += rng.normal(-.034, .032, fringe.sum())
    b = np.maximum(.001, b)
    fly = (rng.random(n) < cfg['flyaways'])
    # Reinforce the sideburn transition and blend the temple sparsity with
    # a layer of fine short hairs. Keep their roots away from the pinna.
    temple = rng.random(n) < .043
    sign=rng.choice([-1, 1], temple.sum())
    if hasattr(s,'ears'):
        z=s.ears.at(sign)[0]+rng.uniform(2.5,20.5,temple.sum())
        a[temple]=sign*np.arctan2(s.axes[2],z-s.center[2])
    else:
        a[temple] = sign*rng.uniform(1.195, 1.46, temple.sum())
    b[temple] = s.limit(a[temple])-rng.uniform(.02, .38, temple.sum())
    if hasattr(s,'edge'):
        # Concentrate fine roots at the ear border. Keep this sampler
        # independent so it cannot change the rest of the groom's seed stream.
        mix=np.random.default_rng(cfg['seed']+27)
        border=s.surface(polar(*s.edge.T))
        front,back,top,_=s.ears.at(border[:,0])
        near=(border[:,2]<front+3.)&(border[:,2]>back-19.)&(border[:,1]>top-57.)
        pool=np.flatnonzero(near)
        if len(pool):
            local=mix.random(n)<(.066 if cfg['style']=='knot' else .026)
            local&=~(temple|fringe)
            picked=mix.choice(pool,local.sum())
            a[local],b[local]=s.edge[picked].T
            a[local]+=mix.normal(0,.035,len(picked))
            b[local]-=mix.uniform(.019,.159,len(picked))
    q = polar(a, b)
    roots, tri, weights = s.bind(q)
    if hasattr(s,'growth'):
        q=unit((roots-s.center)/s.axes)
        a=np.arctan2(q[:,0],q[:,2])
        b=np.arccos(q[:,1].clip(-1,1))
    t = np.linspace(0, 1, 81)[None, :]
    style = cfg['style']
    if style == 'curls':
        p = curl(s, q, t, rng, fly[:, None])
    elif style == 'knot':
        p = gather(s, q, t, rng, fly[:, None])
    else:
        p = sweep(s, q, t, rng, fly[:, None], style == 'crop')
    # Fine, shorter hairs grow along the temple, with stray tendrils near the ear.
    short = fringe & (rng.random(n) < .72)
    wisps = fly & (abs(a) > 1.07) & (abs(a) < 1.5) & (b > 1.04)
    if hasattr(s,'ears'):
        front,back,top,radius=s.ears.at(roots[:,0])
        ahead=roots[:,2]-front
        wisps=fly&(ahead>6)&(ahead<24)&(roots[:,1]<top+23.)
        if style=='curls':wisps&=(s.cfg['tuck']*roots[:,0]<=0)
    if style in ('swept','crop'):
        wisps[:] = False
    if style=='knot':
        wisps &= (rng.random(n)<.27)
    hairline(s,p,a,b,t,short,roots,rng)
    if style in ('knot', 'curls') and np.any(wisps):
        tip = roots[wisps, None].copy()
        tip[:, :, 0] += np.sign(tip[:, :, 0])*rng.uniform(5, 15, (len(tip), 1))
        tip[:, :, 1] = rng.uniform(-112, -45, (len(tip), 1))
        tip[:, :, 2] += rng.uniform(-5, 14, (len(tip), 1))
        p[wisps] = roots[wisps, None]*(1-t[..., None])+tip*t[..., None]
        p[wisps, :, 0] += np.sin(t*9)*5
    noise = rng.normal(size=(n, 11, 3))
    broad = CubicSpline(np.linspace(0, 1, 11), noise, axis=1)(t.ravel())
    phase = rng.uniform(-np.pi, np.pi, (n, 1))
    scale = np.clip(np.linalg.norm(np.diff(p, axis=1), axis=2).sum(1)/100, .15, 1.4)
    p += broad*(.69*cfg['frizz']*scale[:, None]*(1+fly[:, None]*1.95)*ramp(0, .32, t))[..., None]
    if style in ('swept', 'knot', 'crop') or hasattr(s,'ears'):
        # Keep low sideburns in front of the ear instead of combing through it.
        sideburn = (abs(a) > 1.14) & (abs(a) < 1.51) & (roots[:, 1] < 19) & ~wisps
        if hasattr(s,'ears'):
            sideburn=(ahead>1.)&(ahead<29.)&(roots[:,1]<top+11.+7.*np.sin(phase[:,0]))&~wisps
        growth = s.normal(roots[sideburn])
        strand = growth[:, None]*np.sin(t*2.35)[..., None]*1.3
        back = ramp(1.255,1.51,abs(a[sideburn,None]))
        if hasattr(s,'ears'):
            back=ramp(14.,.5,ahead[sideburn,None])
        length=rng.uniform(4.5,12.,(len(strand),1))*(1-.24*back)
        drift=rng.uniform(-1.5,2.1,(len(strand),1))+back*1.1
        if hasattr(s,'ears'):
            high=ramp(top[sideburn,None]-16.,top[sideburn,None]+16.,roots[sideburn,1,None])
            length*=.48+1.85*high
            drift+=high*(1-back)*5
            streak=np.sin(phase[sideburn]*.92+ahead[sideburn,None]*.21)
            strand[:,:,2]+=np.sin(t*3.1)*(high*(1.9+streak*1.35)-1.4*back)
            strand[:,:,2]+=t*streak*1.6
        strand[:, :, 1] -= t*length
        strand[:, :, 2] -= t*drift
        p[sideburn] = roots[sideburn, None]+strand
        short |= sideburn
        # A few long, loose strands at either ear break the tied silhouette.
        if style == 'knot':
            stray = temple & (rng.random(n) < .022)
            if hasattr(s,'ears'):stray&=ahead>6.
            start = roots[stray, None]
            drift = rng.uniform(-5, 15, (len(start), 1))
            p[stray] = start + np.stack((np.sign(start[..., 0])*(np.sin(t*7.7+drift)*4+12*t),
                                        -t*rng.uniform(48, 117, drift.shape),
                                        np.sin(t*6)*6+t*drift), -1)
            short |= stray
            wisps |= stray
    if style == 'curls':
        # Leave some fine filaments outside the shared clump envelope.
        p[fly] += s.normal(p[fly])*(rng.uniform(4, 19, (fly.sum(), 1))*np.sin(t*3.1))[..., None]
    if style=='curls':
        if hasattr(s,'growth'):
            part_layer(s,roots,tri,weights,p,t,(~sideburn)&(~short)&(~fly)&(~fringe)&(q[:,1]>.45))
            crown_turn(s,roots,p,t,(~sideburn)&(~short)&(~fly)&(~fringe))
            new=unit((roots-s.center)/s.axes)
            a=np.arctan2(new[:,0],new[:,2])
            b=np.arccos(new[:,1].clip(-1,1))
        tuck(s,p,t)
    if hasattr(s,'ears'):
        # Neither the silhouette trace nor the ear fold should pull a short
        # sideburn across the ear. Restore its local comb after those passes.
        local=sideburn&~wisps
        p[local]=roots[local,None]+strand[~wisps[sideburn]]
        over_ear(s,p,sideburn,wisps)
    if style in ('swept','crop'):
        # A soft neck taper reduces the span and width of the final
        # locks approaching the occipital hairline.
        close = ramp(-.24,-.93,roots[:,1]/s.ipd)*ramp(1.95,2.56,abs(a))
        p = sample(p,(1-.85*close[:,None])*t)
        short |= close>.47

    p[:, 0] = roots
    sides = ramp(.74, 1.5, abs(a))*ramp(2.64, 1.84, abs(a))*ramp(.55, 1.35, b)
    nape = ramp(1.85, 2.6, abs(a))*ramp(.92, 1.66, b)
    trim = cfg['cut']*(1-sides*(1-cfg['sides']))*(1-nape*(1-cfg['nape']))
    count = {'crop': 13, 'swept': 25, 'curls': 67, 'knot': 57}[style]
    p = sample(p, trim[:, None]*np.linspace(0, 1, count))
    p = gaussian_filter1d(p, .78, axis=1, mode='nearest')
    p = s.clear(p, .4)
    p[:, 0] = roots
    resolve(s,p)
    length = np.linalg.norm(np.diff(p, axis=1), axis=2).sum(1)
    soft = np.minimum(.99, (length/240)**1.56) * (1+.29*fly)
    if style == 'knot':
        soft[~wisps] *= np.where(fly[~wisps], .34, .065)
    return Locks(p, tri, weights, fly | short, fringe, phase[:, 0], soft)


def children(s, locks, ids, rng, anchors=None, neighbours=None):
    """Root scatter, clumping, strand-level noise, broken ends and varying diameters."""
    cfg = s.cfg
    n = len(ids)
    p = locks.points[ids]
    t = np.linspace(0., 1., p.shape[1])[None, :]
    fine = locks.fine[ids, None]
    reach = np.clip(rng.normal(.949, .045, (n, 1)), .72, 1.)
    measured=locks.observed[ids]>0
    reach[measured]=.90+.10*reach[measured]
    p = sample(p, t*reach)
    if neighbours is not None:
        from hair_infill import spread
        spread(p,locks,neighbours,t*reach,s.ipd)
    scale = np.clip(np.linalg.norm(np.diff(p, axis=1), axis=2).sum(1)/60, .24, 1)
    border = locks.fringe[ids,None]
    spread = (2.53 - .86*fine)*np.maximum(scale[:,None], .51+.23*border)
    shift = rng.normal(size=(n, 1, 3)).clip(-2.2, 2.2)*spread[..., None]
    if anchors is None:
        direction = unit((p[:, 0]+shift[:, 0]-s.center)/s.axes)
        root, tri, bary = s.bind(direction)
    else:
        root,tri,bary=anchors
    u = ramp(0, .56, t)
    p += (root-p[:, 0])[:, None]*(1-cfg['clump']*(.89*u+.43*np.sin(3*t)*border+.23*u*(~fine)))[..., None]
    phase = rng.uniform(-np.pi, np.pi, (n, 1))
    noise = rng.normal(size=(n, 7, 3))
    waves = CubicSpline(np.linspace(0, 1, 7), noise, axis=1)(t.ravel())
    # Followers retain their guide's curl. Keep the fine, isolated fibres
    # loose, but reduce high-frequency divergence inside dense locks.
    core=(~fine)*cfg['clump']
    waves += rng.normal(0, .16, p.shape)*(1.-.72*core[...,None])
    waves *= (1.-.43*core[...,None])
    p += (cfg['frizz']*(.34+.42*t)*scale[:, None]*ramp(0, .13, t))[..., None]*waves
    p += shift*(.33*np.sin(phase+t*8)*u)[..., None]
    if measured.any():
        # Maintain the measured line through a crossing. Independent
        # anchors blend into the trace within the first few millimetres.
        center=sample(locks.points[ids[measured]],t*reach[measured])
        length=np.linalg.norm(np.diff(center,axis=1),axis=2).sum(1)
        join=ramp(0,1,t*np.maximum(2.,length[:,None]/18.))
        amount=locks.observed[ids[measured]]
        width=(1.+.14*np.maximum(0.,amount-3))[:,None,None]
        jitter=waves[measured]*(.105+.14*t)[...,None]+shift[measured]*.093
        jitter*=width
        center+=jitter*join[...,None]+(root[measured]-center[:,0])[:,None]*(1.-join)[...,None]
        p[measured]=center
    p = s.clear(p, .14,rooted=cfg['volume'])
    p[:, 0] = root
    if getattr(s,'contacts',None) and s.contacts.trim(p):
        p = s.clear(p,.14,rooted=cfg['volume'])
        p[:,0] = root
    resolve(s,p)
    from hair_drape import guard_spans
    guard_spans(s,p)
    radius = cfg['diameterUm']*.5e-6*rng.uniform(.74, 1.2, (n, 1))*(1-.26*fine)
    radius = radius*(1-(.52*border+.12)*(1-ramp(0,.085,t)))
    radius = radius*(1-.14*t-.81*ramp(np.where(measured[:,None],.89,.72),1.,t))
    return p, radius, tri, bary


def define_locks(s,g):
    """Group similar trajectories. Preserve isolated ends and measured flyaways."""
    from hair_segments import lift_tangents
    p=g.points
    span=np.linalg.norm(np.diff(p,axis=1),axis=2).sum(1)
    active=(span>48)&~g.fine&(g.observed==0)&(g.release==0)
    ids=np.flatnonzero(active)
    if len(ids)<2:return g
    q=p[ids]
    # Compare complete trajectories at the same arc stations. Neighbouring
    # roots heading to opposite sides of a part must never share a lock.
    stations=sample(q,np.linspace(.18,1.,7)[None,:])
    tree=cKDTree(stations.reshape(len(q),-1)/np.sqrt(7))
    leaders=np.full(len(q),-1)
    for i in np.argsort(-span[ids],kind='stable'):
        if leaders[i]>=0:continue
        near=np.asarray(tree.query_ball_point(tree.data[i],.14*s.ipd),int)
        near=near[leaders[near]<0]
        leaders[near]=i
    t=np.linspace(0,1,q.shape[1])
    strand=sample(q,t[None,:])
    delta=strand[leaders]-strand
    axis=unit(np.gradient(strand,axis=1))
    delta-=axis*(axis*delta).sum(2,keepdims=True)
    # Retain bends at the scale of a curl and suppress uncorrelated jitter.
    smooth=gaussian_filter1d(strand,.8,axis=1,mode='nearest')
    bend=smooth-gaussian_filter1d(strand,2.4,axis=1,mode='nearest')
    bend-=axis*(axis*bend).sum(2,keepdims=True)
    env=ramp(.05,.46,t)*(1.-.52*ramp(.84,1.,t))
    move=(.42*s.cfg['clump']*delta+.21*s.cfg['curl']*bend)*env[None,:,None]
    move*=np.minimum(1.,2.6/np.maximum(np.linalg.norm(move,axis=2,keepdims=True),1.e-6))
    # Transfer the fitted offsets back to the original sampling and roots.
    run=np.cumsum(np.c_[np.zeros(len(q)),np.linalg.norm(np.diff(q,axis=1),axis=2)],axis=1)
    u=run/span[ids,None]*(q.shape[1]-1)
    j=np.minimum(u.astype(int),q.shape[1]-2)
    row=np.arange(len(q))[:,None]
    offset=move[row,j]+(move[row,j+1]-move[row,j])*(u-j)[...,None]
    offset[:,:2]=0.
    # Avoid moving the fitted contact layer or flattening a returning curl.
    gap=np.linalg.norm(q-s.surface(unit((q-s.center)/s.axes)),axis=2)
    proposed=q+offset*ramp(2.,9.,gap)[...,None]
    resolve(s,proposed)
    if hasattr(s,'collider'):lift_tangents(s,proposed,g.triangle[ids])
    p[ids]=proposed
    s.lock_fit=dict(active=len(ids),leaders=len(np.unique(leaders)),followers=int((leaders!=np.arange(len(ids))).sum()))
    return g
