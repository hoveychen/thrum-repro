"""Ease the crest of a deep buccal fold towards the cheek.

An open side silhouette fixes height and depth, leaving the lateral position
poorly determined. Recover some of that space above the tongue. The proposal
is a smooth displacement along the existing strip, restricted to the lateral
axis. Use separating planes at rejected contacts to steer the search. Only the
continuous sweep and lip projections in lining_visibility can accept a result.
"""
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import linprog
from swept import contacts


def separation(a,b):
    """Greatest signed distance along the triangle separating axes."""
    e=np.roll(a,-1,1)-a
    f=np.roll(b,-1,1)-b
    n=np.cross(e[:,0],e[:,1])[:,None]
    m=np.cross(f[:,0],f[:,1])[:,None]
    cross=np.cross(e[:,:,None],f[:,None]).reshape(-1,9,3)
    axes=np.concatenate([n,m,cross,np.cross(n,e),np.cross(m,f)],1)
    size=np.linalg.norm(axes,axis=2)
    axes/=np.maximum(1.e-13,size)[...,None]
    p=a@axes.transpose(0,2,1)
    q=b@axes.transpose(0,2,1)
    lo=q.min(1)-p.max(1)
    hi=p.min(1)-q.max(1)
    gap=np.where(size>1.e-13,np.maximum(lo,hi),-np.inf)
    i,j=np.arange(len(a)),gap.argmax(1)
    return gap[i,j],axes[i,j]*np.where(lo[i,j]>=hi[i,j],1.,-1.)[:,None]


def encounters(g,flags):
    """A small set of non-adjacent pairs from failed intervals."""
    ids=np.flatnonzero(flags.any(1))
    ids=ids[np.argsort(-flags[ids].sum(1),kind='stable')[:24]]
    n=len(g.faces)
    hit=flags[ids]
    if n<len(g.tri):
        other=contacts(g.points,g.tri,g.links[ids],n,g.margin)[:,n:]
        hit=np.c_[hit,other]
    seen=set()
    for i,interval in enumerate(ids):
        mask=np.flatnonzero(hit[i])
        for a in mask[mask<n]:
            for b in mask[mask>a]:
                if (a,b) in seen:continue
                seen.add((a,b))
                if (g.tri[a,:,None]==g.tri[b,None,:]).any():continue
                yield interval,a,b
                if len(seen)>=2048:return


def planes(g,co,flags,field,basis):
    """Linear constraints on the next step from witnessed close approaches."""
    pairs=np.asarray(list(encounters(g,flags)),int)
    if not len(pairs):return
    idx=g.links[pairs[:,0]]
    f=g.tri[pairs[:,1:]].reshape(-1,6)
    # g.points contains the failed pose. Subtract just the lateral trial,
    # retaining any earlier, accepted vowel motion.
    current=g.points[idx[:,:,None],f[:,None]]
    gain=co[idx,0]
    offset=field[f]
    steps=np.clip(4096//len(f),8,96)
    t=np.linspace(0.,1.,steps+1)
    q=np.stack([1.-t,t],1)
    samples=np.einsum('st,ntij->nsij',q,current)
    gaps,_=separation(samples[:,:,:3].reshape(-1,3,3),samples[:,:,3:].reshape(-1,3,3))
    gaps=gaps.reshape(samples.shape[:2])
    ix=np.flatnonzero(gaps.min(1)<=g.margin+1.e-4)
    if not len(ix):return
    j=gaps[ix].argmin(1)
    weight=(gain[ix]*q[j]).sum(1)
    delta=weight[:,None]*offset[ix]
    p=samples[ix,j].copy()
    p[:,:,0]-=delta
    low=np.zeros(len(ix))
    high=np.ones(len(ix))
    mid=p.copy()
    for _ in range(8):
        alpha=(low+high)*.5
        mid[:,:,0]=p[:,:,0]+delta*alpha[:,None]
        gap,_=separation(mid[:,:3],mid[:,3:])
        ok=gap>g.margin
        low[ok]=alpha[ok]
        high[~ok]=alpha[~ok]
    mid[:,:,0]=p[:,:,0]+delta*low[:,None]
    _,axis=separation(mid[:,:3],mid[:,3:])
    proj=(p*axis[:,None]).sum(2)
    # Each of the nine vertex pairs must stay ordered along that axis.
    bound=proj[:,None,3:]-proj[:,:3,None]-g.margin
    b=basis[f[ix]]
    mat=(axis[:,0]*weight)[:,None,None,None]*(b[:,:3,None]-b[:,None,3:])
    return mat.reshape(-1,mat.shape[-1]),np.maximum(0.,bound.ravel())


def release(rail,motion,limit,move,layers):
    """Find a lateral move limited by the actual excursion in this vowel."""
    side,_,nodes,u=rail
    live=(motion!=0.).any(2)
    active=nodes[live]
    distance=np.maximum(0.,-side*(motion+move)[live,0])*limit[live]
    if not distance.any():return
    x=u[live]
    col=np.broadcast_to(np.arange(nodes.shape[1]),u.shape)[live]
    knots=np.arange(np.floor(x.min())-3,np.ceil(x.max())+4)
    spline=BSpline.design_matrix(x,knots,3).toarray()
    b=spline.shape[1]
    bank=np.hstack([spline*(col==i)[:,None] for i in range(nodes.shape[1])])
    ns=bank.shape[1]
    # Give diagonals a little independent travel, penalised more strongly
    # than a smooth bend. Prefer restoring the middle of the fold.
    basis=side*distance[:,None]*np.c_[bank,np.eye(len(x))/3.]
    n=basis.shape[1]
    smooth=np.vstack([np.diff(np.eye(b),axis=0)/3.,np.diff(np.eye(b),n=2,axis=0)])
    from scipy.linalg import block_diag
    diff=block_diag(np.kron(np.eye(nodes.shape[1]),smooth),np.eye(len(x))*2.5)
    m=len(diff)
    weights=np.where(col==1,1.,.025)
    objective=np.r_[-side*weights@basis,np.full(m,.75)]
    A=np.vstack([np.c_[diff,-np.eye(m)],np.c_[-diff,-np.eye(m)]])
    rhs=np.zeros(2*m)
    bounds=[(-.125,1.)]*ns+[(-1.,1.)]*(n-ns)+[(0.,None)]*m
    step=np.zeros_like(move)
    for _ in range(16):
        ans=linprog(objective,A,rhs,bounds=bounds,method='highs-ds')
        if not ans.success:return
        coeff=ans.x[:n]
        step[live,0]=basis@coeff
        extra=[]
        for guard,co,locked in layers:
            field=np.zeros_like(guard.base)
            field[:,nodes]=(step+move)[None]*co[:,None,None,:]
            flags=guard.test(field)&~locked
            if not flags.any():continue
            funcs=np.zeros((guard.points.shape[1],n))
            funcs[active]=basis
            failure=planes(guard,co,flags,funcs@coeff,funcs)
            if failure is None:continue
            mat,cap=failure
            bad=mat@coeff>cap+1.e-7
            if bad.any():extra.append((mat[bad],cap[bad]))
        if not extra:break
        cap=np.concatenate([c for _,c in extra])
        mat=np.vstack([a for a,_ in extra])
        A=np.vstack([A,np.c_[mat,np.zeros((len(cap),m))]])
        rhs=np.r_[rhs,cap]
    return step
