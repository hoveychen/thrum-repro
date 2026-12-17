"""Close the two opposed wet margins *after* applying subdivision stencils."""
import numpy as np
from base import ramp
from lip_rings import BOOTH

def wet_margins():
    """Indices on the full-resolution face, shared by every LOD's seal."""
    from conform import islands
    from base import subset
    f,t,tag=islands()
    ids,_,q,_=subset(f,t,tag==0)
    return margins(ids,q,False)

def margins(ids,q,coarse,band=False):
    """Read the sealing loops or the continuous strip spanning both lip rolls."""
    if band and coarse:raise ValueError("The complete lip strip requires subdivision")
    # The upper and lower skin have unequal sampling. Follow the actual
    # edge path through the subdivided quadrilaterals, including face points.
    rings=np.array([np.searchsorted(ids,np.r_[BOOTH[0][j,:0:-1],BOOTH[1][j]])
                    for j in range(7 if band else 3)])
    edges=np.unique(np.sort(np.stack([q,np.roll(q,-1,axis=1)],-1).reshape(-1,2),1),axis=0)
    edge={tuple(pair):i+len(ids) for i,pair in enumerate(edges)}
    center={tuple(sorted(f)):i+len(ids)+len(edge) for i,f in enumerate(q)}
    paths=[]
    rows=[rings[j//2:j//2+j%2+1] for j in range(13)] if band else (rings[2:],rings[1:],rings[1:2])
    for row in rows:
        if coarse:
            path=row[0]
        else:
            path=np.zeros(2*rings.shape[1]-1,dtype=int)
            for i,line in enumerate(row.T):
                path[2*i]=int(line[0]) if len(line)==1 else edge[tuple(sorted(line))]
                if i:
                    pair=tuple(sorted(row[:,i-1:i+1].ravel()))
                    path[2*i-1]=(edge if len(line)==1 else center)[pair]
        # Split the path at the two shared endpoints.
        n=7 if coarse else 14
        paths.append((path[n:-n],np.r_[path[n::-1],path[-2:-n-2:-1]]))
    if band:return tuple(np.stack(x) for x in zip(*paths))
    return paths[0] if coarse else paths[1]

def contact(p,runs,bands=(),lod=0):
    # Fit a common Y curve to both sets of knots. A small positive offset
    # keeps the triangles distinct even with float32 blendshape arithmetic.
    a,b=runs
    hi,lo=p[a],p[b]
    x0=max(hi[:,0].min(),lo[:,0].min())
    x1=min(hi[:,0].max(),lo[:,0].max())
    D=x1-x0
    center=.5*(x0+x1)
    pairs=[]
    for line in (a,b):
        x=p[line,0]
        valid=(abs(x-center)<D*.445)
        use=line[valid]
        if len(use)<4:return np.zeros_like(p)
        pairs.append(use[np.argsort(p[use,0])])
    a,b=pairs
    k=len(a)
    ix=np.r_[a,b]
    xy=p[ix,:2]
    xi,yi=xy.T
    n=len(ix)
    E=np.eye(n)
    At=np.zeros((n,n))
    for sign,sel in [(1,slice(0,k)),(-1,slice(k,n))]:
        x=xi[sel];basis=E[sel]
        j=np.searchsorted(x,xi).clip(1,len(x)-1)
        u=((xi-x[j-1])/np.maximum(.001,x[j]-x[j-1])).clip(0,1)
        At+=sign*((1-u[:,None])*basis[j-1]+u[:,None]*basis[j])
    r=abs(xi-center)/D
    weight=4700.*ramp(.455,.355,r)+1.
    goal=(.077 if lod else .006)+ramp(.334,.46,r)*(.167 if lod else .047)
    disp=np.linalg.solve(E+(At.T*weight)@At,At.T@(weight*(goal-At@yi)))
    # The central bow can be sharper in a pucker than a quadratic
    # proximity penalty permits. Project remaining violations onto the
    # feasible half-spaces at the union of both sets of x coordinates.
    disp=disp.clip(-.46,.46)*ramp(.459,.401,r)
    for _ in range(10):
        residual=.0038-At@(yi+disp)
        active=np.flatnonzero((residual>0.)&(r<.37))
        if not len(active):break
        for j in active:
            basis=At[j]
            gap=.0039-basis@(yi+disp)
            if gap>0:disp+=basis*(gap/(basis@basis))
    out=np.zeros_like(p)
    out[ix,1]=disp
    # The neighbouring strip sometimes projects lower than the intended
    # sealing loop. Keep it on its own side as the lips roll under.
    for sign,knots,adjacent in zip((1,-1),(a,b),bands):
        x=p[adjacent,0]
        y=np.interp(x,p[knots,0],p[knots,1]+out[knots,1])
        edge=sign*(p[adjacent,1]-y)
        out[adjacent,1]=sign*np.maximum(0.,.107-edge)*ramp(.459,.383,abs(x-center)/D)
    return out

def seal(mesh,ids,q,lod):
    from articulation import pose_weights
    bank=pose_weights()
    if lod:
        # Keep the low-poly margin close to its limit surface. Taking
        # only the unsmoothed cage exaggerates the inward roll of a U.
        from base import catmull
        P,_=catmull(len(ids),q)
        sel=np.searchsorted(ids,np.unique(np.asarray(BOOTH)[:,1:10]))
        for points in [mesh.v,*mesh.shapes.values()]:
            points[sel]=P[sel]@points
    loops=margins(ids,q,lod)
    bands=[np.setdiff1d(mesh.f[np.isin(mesh.f,run).any(1)].ravel(),np.r_[*loops]) for run in loops]
    v=mesh.v*100
    d=mesh.shapes
    base=contact(v,loops,bands,lod)
    closed={'neutral','closedSmile','M','pucker','anger','compress'}
    for k,w in bank.items():
        key='__'+k
        if key not in d:continue
        if k in closed:
            posed=v+100*sum(d[name]*amt for name,amt in w.items() if name in d)
            change=contact(posed,loops,bands,lod)
        else:
            change=0.
        d[key]+=(change-base)*(.01/w[key])
    mesh.v+=.01*base
