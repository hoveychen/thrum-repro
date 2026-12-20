"""Sample the permitted scalp in physical area, independently of visible locks."""
import numpy as np
from scipy.spatial import cKDTree
from base import unit,ramp
from raster import sample


def border_distance(s,p):
    return sample(s.growth,s.chart(unit((p-s.center)/s.axes)))


def spread(s,p,margin,iterations):
    """Repel nearby pairs tangentially. Re-attach to the exact triangle after relaxing."""
    q=unit((p-s.center)/s.axes)
    p=s.surface(q)
    for _ in range(iterations):
        dist,idx=cKDTree(p).query(p,k=7,workers=3)
        vec=p[:,None]-p[idx[:,1:]]
        change=np.maximum(0,margin-dist[:,1:])
        push=np.sum(unit(vec)*change[:,:,None],axis=1)
        trial=p+.51*push
        take=border_distance(s,trial)>.04
        p[take]=trial[take]
        p=s.surface(unit((p-s.center)/s.axes))
    return s.bind(unit((p-s.center)/s.axes))


def distribute(s,n,rng,margin,iterations,feather=False):
    """Generate an area-weighted sample, then reject anything beyond the measured mask."""
    a,b,c=s.v[s.tri].transpose(1,0,2)
    cross=np.cross(b-a,c-a)
    area=.5*np.linalg.norm(cross,axis=1)
    center=(a+b+c)/3
    area[(border_distance(s,center)<-15)|s.ears.pinna|((cross*(center-s.center)).sum(1)<=0)]=0
    if area.sum()<=0:raise ValueError('No valid area for hair growth')
    pool=[]
    for _ in range(5):
        ids=rng.choice(len(area),2*n,p=area/area.sum())
        u,v=rng.uniform(size=(2,n*2,1))
        t=np.sqrt(u)
        p=a[ids]+(b[ids]-a[ids])*(t*v)+(c[ids]-a[ids])*(t*(1-v))
        good=border_distance(s,p)>.15
        # The polar chart can also cover an inward-facing fold below the jaw.
        good&=np.linalg.norm(s.surface(unit((p-s.center)/s.axes))-p,axis=1)<1.
        if feather:good&=rng.random(len(ids))<s.density(p)
        pool.append(p[good])
        if sum(map(len,pool))>=n:break
    p=np.concatenate(pool)[:n]
    if len(p)<n:raise ValueError('Insufficient scalp sample coverage')
    return spread(s,p,margin,iterations)


def cap_observations(observed,roots):
    """Reserve one child per guide and apportion remaining slots by area."""
    if roots<len(observed):raise ValueError('The groom needs one child per guide')
    requested=np.maximum(0,observed-1)
    remaining=roots-len(observed)
    if requested.sum()<=remaining:return observed
    expected=requested*remaining/requested.sum()
    extra=expected.astype(int)
    slots=np.argsort(-(expected-extra),kind='stable')[:remaining-extra.sum()]
    extra[slots]+=1
    return (observed>0).astype(int)+extra


def layout(s,g):
    """Match individually sampled roots with nearby guides, including the fine fringe."""
    amount=s.cfg['children']
    count=np.where(g.fine,max(2,round(.37*amount)),amount)
    count[g.fringe & g.fine]=max(3,round(.31*amount))
    count=np.maximum(2,np.rint(count*s.density(g.points[:,0])).astype(int))
    # Keep the area sample invariant across observation combinations. Fine
    # hairs change which guide a root follows, never the number of roots.
    n=max(len(g.points),round(len(g.points)*amount*(1.-.6*s.cfg['flyaways'])*np.mean(s.density(g.points[:,0]))))
    amounts=cap_observations(g.observed,n)
    rng=np.random.default_rng(s.cfg['seed']+163)
    roots,tri,bary=distribute(s,n,rng,.61*np.sqrt(75000/n),5,feather=True)
    ordinary=np.flatnonzero(g.observed==0)
    if not len(ordinary):raise ValueError('Missing base groom for measured hair')
    dist,near=cKDTree(g.points[ordinary,0]).query(roots,k=np.arange(1,min(8,len(ordinary))+1),workers=4)
    near=ordinary[near]
    # Choose between nearby guides with a strong distance prior. Widely
    # separated short sideburns should never drive a far-away root.
    scale=2.1*np.sqrt(3000./len(g.points))
    weight=np.exp(-.5*((dist-dist[:,:1])/scale)**2)*count[near]
    # A short guide is a stub: a broken edge hair or an interior layer that
    # ends early. Under longer hair its followers stay hidden. At an exposed
    # hairline a patch of identical short copies reads as a stiff brush, so
    # edge roots follow a longer neighbour wherever one is available.
    length=np.linalg.norm(np.diff(g.points,axis=1),axis=2).sum(1)
    exposed=ramp(24.,10.,border_distance(s,roots))
    weight*=1.-.995*ramp(55.,25.,length)[near]*exposed[:,None]
    if g.observed.any():
        # A long shift can drag a child of a swept guide across the ear.
        # Keep the nearest fallback on very sparse user-selected grooms.
        weight*=dist<=np.maximum(dist[:,:1],scale*4.25)
    cdf=np.cumsum(weight,axis=1)
    select=np.sum(cdf<rng.random((n,1))*cdf[:,-1:],axis=1)
    ids=near[np.arange(n),select]
    # Give every guide at least one independently attached child so that
    # the effect of a brush edit cannot silently disappear.
    tree=cKDTree(roots)
    reserved=np.zeros(len(roots),bool)
    _,near=tree.query(g.points[:,0],k=20,workers=4)
    for i,options in enumerate(near):
        opts=options[~reserved[options]]
        if len(opts):slot=opts[0]
        else:
            free=np.flatnonzero(~reserved)
            slot=free[np.argmin(np.sum((g.points[i,0]-roots[free])**2,axis=1))]
        ids[slot]=i
        reserved[slot]=True
    # A single flyaway may be an isolated hair. It should never collect
    # an entire patch of followers just because its root is nearby.
    for i in np.flatnonzero(amounts>1):
        target=amounts[i]-1
        k=min(len(ids),64+2*target)
        while True:
            d,idx=tree.query(g.points[i,0],k=k)
            # A scarce preview must never borrow a distant root on the
            # other side of the scalp to meet an optical target.
            slots=idx[(~reserved[idx])&(d<=scale*4.25)][:target]
            if len(slots)>=target or k==len(ids) or d[-1]>scale*4.25:break
            k=min(len(ids),2*k)
        ids[slots]=i
        reserved[slots]=True
    order=np.argsort(ids,kind='stable')
    from hair_skin import pack,coefficients
    bary=coefficients(pack(tri,bary))
    roots=np.einsum('ijk,ij->ik',s.v[s.tri[tri]],bary)
    return ids[order],roots[order],tri[order],bary[order]
