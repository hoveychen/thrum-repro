"""Area and edge constraints for deformation of a subdivided cage."""
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from base import unit


def relax(v,delta,move,W,full,t,strict=False):
    """Return a correction to delta in mm. Never change a locked vertex.

    The caller stacks evaluation stencils into full, and indexes t into
    that stack. Check for an inverted triangle on every rendered surface.
    """
    update=np.zeros_like(v)
    tri=t[((full@move.astype(float))[t]>.03).any(1)]
    idx,sub=np.unique(tri,return_inverse=True)
    F=full[idx]
    t=sub.reshape((-1,3))
    i,j,k=t.T
    F0=F[:,move]
    Q=F@v
    P=F@(v+delta)
    def cross(p):return np.cross(p[j]-p[i],p[k]-p[i])
    ref=cross(Q)
    area=np.maximum(.015,np.linalg.norm(ref,axis=1))
    nn=unit(ref)/area[:,None]
    u,w=np.unique(np.sort(np.stack([t.ravel(),np.roll(t,1,1).ravel()],1),axis=1),axis=0).T
    length=np.maximum(.1,np.linalg.norm(Q[u]-Q[w],axis=1))
    def quality(p):
        return [float((cross(p)*nn).sum(1).min()),float((np.linalg.norm(p[u]-p[w],axis=1)/length).min())]
    initial=quality(P)
    min_area,min_spacing=(.445,.58) if strict else (.26,.41)
    if initial[0]>min_area and initial[1]>min_spacing:
        if not strict or np.max(np.linalg.norm(P[u]-P[w],axis=1)/length)<1.76:
            return update,dict(restraint=0.,before=initial,after=initial)
    B=(sparse.eye(len(v),format='csr')-W)[:,move]
    H=B.T@B
    def objective(x):
        dx=x.reshape((-1,3))
        p=P+F0@dx
        # A soft lower bound on *oriented* area relative to the original
        # orientation plus a length barrier to retain edge spacing.
        compression=np.minimum(0.,(cross(p)*nn).sum(1)-(.49 if strict else .37))
        force=86.*compression[:,None]*nn
        a=np.cross(p[k]-p[i],force)
        b=np.cross(force,p[j]-p[i])
        grad=np.zeros_like(p)
        for corners,part in ((i,-a-b),(j,a),(k,b)):np.add.at(grad,corners,part)
        diff=p[u]-p[w]
        size=np.maximum(1e-6,np.linalg.norm(diff,axis=1))
        err=size/length-np.clip(size/length,.61 if strict else .52,1.70 if strict else 1.76)
        push=(40.*err/(length*size))[:,None]*diff
        np.add.at(grad,u,push)
        np.add.at(grad,w,-push)
        reg=.19*dx+5.8*(H@dx)
        loss=86.*(compression@compression)+40.*(err@err)+np.sum(reg*dx)
        return .5*loss,(F0.T@grad+reg).ravel()
    result=minimize(objective,np.zeros(move.sum()*3),method='L-BFGS-B',jac=True,
                    options={'maxiter':80,'ftol':1.e-9})
    update=result.x.reshape((-1,3))
    change=np.zeros_like(v)
    change[move]=update
    return change,dict(restraint=float(np.linalg.norm(update,axis=1).max()),before=initial,
                       after=quality(P+F0@update),steps=int(result.nit))
