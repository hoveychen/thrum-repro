"""Fit internal cartilage from two registered normal fields on each ear.

The silhouette solve owns the outermost roll and the attachment. This
stage only changes the interior of the canonical pinna. Point-to-plane
constraints use the observed normal in head space. A robust depth fit
provides a weak second cue when both macro studies are available. With
only ordinary cameras, demand support from the front and a registered
profile. Neither their intensity nor their normals are measured depth.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from base import unit,triangles,catmull,normals,ramp
from conform import mirror,neighbor,EAR_EDGE,EAR_ROOT
from pinna_material import distance,views,registration,SIZE
from pinna_capture import patch,ANGLES
from multifit import depth_scale
from raster import sample


def constraints(fit,side,angle,span,photo,field,depth,d,points,tri,norms,edges,stencil,axis):
    center,r,z,inside,N,flow,raw=registration(fit,side,angle,span,points,tri,photo,field,depth)
    uv=patch(points,center,r,span,SIZE)
    pix=uv[:,:2]
    xy=pix+sample(flow,pix)
    diff=sample(z,pix)-uv[:,2]
    support=ramp(.89,.18,diff)*ramp(.12,.54,norms@r[2])*ramp(.37,1.42,sample(inside,xy))
    support*=ramp(.6,2.,(SIZE*.5-abs(xy-SIZE*.5).max(1))*span/SIZE)*ramp(4.,.55,d)
    active=support>.35
    if active.sum()<100:return
    seen=unit(sample(N,xy)@r)
    agree=(seen*norms).sum(1)
    quality=float(np.median(agree[active]))
    if quality<.61:return
    support*=ramp(.11,.59,agree)*ramp(.59,.87,quality)
    dep=sample(raw,xy)
    a,b,conf=depth_scale(dep[active],uv[active,2])
    if a>240.:conf=0.
    err=np.clip(a*dep+b-uv[:,2],-3.1,3.1)
    slopes=tangent_rows(points,seen,support,edges,stencil,axis,1. if angle==ANGLES[-1] else .87)
    if slopes is None:return
    A,target=slopes
    D=stencil.multiply((axis@r[2])[None,:])
    rank=support*conf*.218
    prior=sparse.diags(rank)@D
    B=sparse.vstack([A,prior],format='csr')
    return B,np.r_[target,err*rank],dict(view=angle,agreement=quality,depthWeight=conf,
                                        samples=int(active.sum())),support,seen


def tangent_rows(points,seen,support,edges,stencil,axis,weight=1.):
    i,j=edges.T
    valid=(support[i]>.01)&(support[j]>.01)
    i,j=i[valid],j[valid]
    if len(i)<20:return
    delta=points[j]-points[i]
    length=np.linalg.norm(delta,axis=1)
    n=unit(seen[i]+seen[j])
    # Each edge should lie in the measured tangent plane, with both
    # endpoints represented by the same subdivision matrix as export.
    scale=np.sqrt(support[i]*support[j])/np.maximum(.84,length)
    scale*=ramp(.25,.89,(seen[i]*seen[j]).sum(1))
    scale*=weight
    target=-(n*delta).sum(1)*scale
    A=(stencil[j]-stencil[i]).tocoo()
    A.data*=scale[A.row]*(n[A.row]*axis[A.col]).sum(1)
    return A.tocsr(),target


def paired(fit,side,d,p,t,n,edges,stencil,axis):
    from profile_ear import alignment,observation
    from pinna_portrait import observe
    registered=alignment(fit,side,p,n,t,d)
    if registered is None:return []
    profile=observation(registered,p,t,p,n,d)
    if profile is None:return []
    front=observe(fit,p,n,p,t)
    if front is None:return []
    result=[]
    for angle,seen,weight in [(0.,front[1],front[2]),(90.,profile[0],profile[3])]:
        support=weight*ramp(4.,.55,d)
        active=support>.35
        if active.sum()<100:return []
        agree=(seen*n).sum(1)
        quality=float(np.median(agree[active]))
        if quality<.61:return []
        support*=ramp(.11,.59,agree)*ramp(.59,.87,quality)
        slopes=tangent_rows(p,seen,support,edges,stencil,axis)
        if slopes is None:return []
        result.append((*slopes,dict(view=angle,agreement=quality,depthWeight=0.,
                      samples=int(active.sum())),support,seen))
    return result


def unsafe(v,p,tri):
    """Return unstable triangle corners in the *moving* patch only."""
    use=tri[(np.linalg.norm((p-v)[tri],axis=2)>.0001).any(1)]
    if not len(use):return []
    def shape(rest):
        a,b,c=rest[use].transpose(1,0,2)
        return np.cross(b-a,c-a),np.linalg.norm(np.stack([b-a,c-b,a-c]),axis=2)
    area,length=shape(v)
    cross,new=shape(p)
    same=(cross*area).sum(1)/np.maximum(1e-14,(area*area).sum(1))
    s=new/np.maximum(length,1.e-6)
    return np.unique(use[(same<.38)|(s.min(0)<.52)|(s.max(0)>1.85)])


def limit_movement(v,delta,t,S,sub,W):
    """Tight triangles in the canal cannot veto unrelated cartilage."""
    baseline=S@v
    weight=np.ones(len(delta))
    for _ in range(25):
        move=delta*weight[:,None]
        small=unsafe(v,v+move,t)
        fine=unsafe(baseline,baseline+S@move,sub)
        if not len(small) and not len(fine):return move
        field=np.zeros(len(v))
        if len(small):field[small]=1.
        if len(fine):
            ring=S[fine].tocoo()
            np.maximum.at(field,ring.col,np.minimum(1.,ring.data*4.))
        field=np.maximum(field,.64*(W@field))
        weight*=1.-.44*field
        weight[weight<.005]=0.
    return np.zeros_like(delta)


def fit_cartilage(fit,folder=None):
    report={}
    macros={}
    for side,*data in views(folder or fit.d/'scan'):
        macros.setdefault(side,[]).append(data)
    for side,tag in [(-1,'east'),(1,'west')]:
        if side not in macros and (folder is not None or not (fit.d/'scan'/(tag+'-normal.png')).is_file()):
            continue
        ids,quad,dist=distance(fit,side)
        S,q=catmull(len(ids),quad)
        rest=(fit.v[ids]-[0.,fit.eye_y,fit.eye_z])*100.
        p=S@rest
        t=triangles(q)
        n=normals(p,t)
        fixed=np.r_[EAR_ROOT,EAR_EDGE,12011:12039,12040,12043,12044,12045]
        if side<0:fixed=mirror()[fixed]
        active=(dist<.01)&~np.isin(ids,fixed)
        W=neighbor(len(ids),quad)
        direction=normals(rest,quad)
        axis=unit(.53*direction+.47*(W@direction))[active]
        R=S[:,active]
        d=S@dist
        tri=t[(d[t]<3.).any(1)]
        edges=np.unique(np.sort(np.stack([tri.ravel(),np.roll(tri,1,1).ravel()],1),axis=1),axis=0)
        rows=[]
        if side in macros:
            for angle,span,photo,field,depth in macros[side]:
                data=constraints(fit,side,angle,span,photo,field,depth,d,p,t,n,edges,R,axis)
                if data is not None:rows.append(data)
        else:
            rows=paired(fit,side,d,p,t,n,edges,R,axis)
        if len(rows)<2 or active.sum()<60:
            report[tag]=dict(accepted=False,reason='Need two consistent normal fields')
            continue
        J=sparse.vstack([row[0] for row in rows],format='csr')
        b=np.concatenate([row[1] for row in rows])
        L=(sparse.eye(len(rest),format='csr')-W)[:,active]
        prior=.134*(L.T@L)+.055*sparse.eye(active.sum(),format='csr')
        step=spsolve((J.T@J+prior).tocsc(),J.T@b)
        movement=np.zeros_like(rest)
        movement[active]=axis*(2.15*np.tanh(step/2.15))[:,None]
        # Smooth shoulders at the helix. The external dimensions and
        # temple junction belong exclusively to the silhouette pass.
        movement[active]=.8*movement[active]+.2*(W@movement)[active]
        raw=np.linalg.norm(movement)
        movement=limit_movement(rest,movement,triangles(quad),S,t,W)
        scale=np.linalg.norm(movement)/max(1.e-5,raw)
        def loss(points):
            ns=normals(points,t)
            def error(w,seen):
                return np.average(np.degrees(np.arccos(np.clip((ns*seen).sum(1),-1.,1.))),weights=w)
            return [float(error(w,seen)) for _,_,_,w,seen in rows]
        old=loss(p)
        new=loss(p+S@movement)
        accept=scale>.12 and np.mean(old)-np.mean(new)>.32 and np.max(np.array(new)-old)<.48
        if side not in macros:
            # With no depth observation, neither camera can trade away
            # the other camera's evidence to improve the average.
            accept=accept and np.all(np.less(new,old))
        if accept:fit.v[ids]+=movement*.01
        report[tag]=dict(accepted=bool(accept),beforeDeg=old,afterDeg=new,fields=[row[2] for row in rows],
                         limit=scale,peakMm=float(np.linalg.norm(movement,axis=1).max()))
        if side not in macros:report[tag]['method']='front and profile normals'
    return report
