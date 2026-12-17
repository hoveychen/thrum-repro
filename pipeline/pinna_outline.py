"""Refine the visible helix and lobule against the original portrait.

The fitted depth and lateral fields constrain the auricle from the side.
At the front, each contour sample constrains one direction only. Solve
for continuous displacements of the master cage, using the profile to constrain depth.
All residuals and smoothing radii are in model millimetres.
"""
import cv2
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import spsolve
from base import triangles,catmull,ramp
from conform import neighbor
from pinna_material import distance
from pinna_relief import limit_movement
from deformation_quality import relax
from raster import read,raster,interp
from multifit import signed
from skincam import silhouette

RIM_MM=10.


def boundary(fit):
    rgb=read(fit.d/'front.png')
    tag=read(fit.d/'mask.png')
    px=fit.scale*.01
    raw=silhouette(rgb)
    label=silhouette(rgb,tag)
    def depth(mask):
        # The distance to the first opposite pixel is biased by half
        # a pixel on each side. Interpolate through the true boundary.
        d=signed(mask.astype('B'))
        return (d-.5*np.sign(d))/px
    a,b=depth(raw),depth(label)
    agreement=ramp(3.2,.36,np.abs(a-b))
    field=cv2.GaussianBlur(.53*a+.47*b,(0,0),max(.55,px*.32))
    y,x=np.gradient(field)
    return field,np.stack([x,-y],axis=2)*px,agreement


def lateral(fit,key,side,rest,s,tri,dist,active):
    """Use the profile rim as a second observation with independent confidence.

    Backproject to the depth jump on the rolled surface closest to each
    measured ray. A common vertical shift of both ends between the two
    generated cameras gives a weak registration correction only.
    """
    from cameras import project
    from auricle import sector,measure
    from base import unit
    frame=sector(fit,key)
    cam,center,arc,px=frame
    p=s@rest*.01+[0.,fit.eye_y,fit.eye_z]
    m=measure(fit,key,p,tri,frame)
    if m is None or m['weights'].mean()<.48:return
    loc=np.floor(center-51*px)
    n=round(102*px)
    coords=project(p,cam)-[loc[0],loc[1],0.]
    hit,b,z=raster(coords,tri,n,n)
    roll=(z-cv2.erode(z,np.ones((3,3),'B')))*100.
    inside=hit>=0
    d=np.full_like(z,55.)
    d[inside]=interp(dist[:,None],tri,hit[inside],b[inside]).ravel()
    y,x=np.nonzero((roll>.9)&(d<9.5))
    if len(x)<20:return
    gap,idx=cKDTree(np.c_[x,y]).query(m['raw']-loc)
    x,y=x[idx],y[idx]
    weights=m['weights']*ramp(3.2,.65,gap/px)
    if np.sum(weights)<.36*len(x):return
    corners=tri[hit[y,x]]
    rows=np.c_[1.-b[y,x].sum(1),b[y,x]]
    B=sparse.csr_matrix((rows.ravel(),corners.ravel(),np.arange(len(x)+1)*3),shape=(len(x),len(p)))
    G=B@s[:,active]
    # The radial samples can slide tangentially to the free edge.
    tang=unit(gaussian_filter1d(m['target'],3.2,axis=0,order=1))
    normal=tang[:,::-1]*[1.,-1.]
    delta=(m['target']-m['raw'])/px
    reg=(fit.identity or {}).get('registration',{}).get('auricle',{}).get(key,{})
    shift=np.subtract(reg.get('frontMm',[0.,0.]),reg.get('guideMm',[0.,0.]))
    if np.ptp(shift)<4.:
        delta[:,1]+=.51*np.clip(shift.mean(),-3.8,3.8)
    P=normal*[1.,-1.]@cam[0][:2]
    A=sparse.hstack([G.multiply(k[:,None]) for k in P.T],format='csr')
    rhs=(normal*delta).sum(1)
    ds=np.linalg.norm(np.gradient(m['target'],axis=0),axis=1)/px
    weight=.39*weights*np.clip(ds,.19,1.)*ramp(6.8,3.,abs(rhs))
    return A,rhs,weight


def fit_outline(fit):
    field,grad,support=boundary(fit)
    h,w=field.shape
    px=fit.scale*.01
    result={}
    def outline(mask):
        components=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
        if not components:return
        xy=max(components,key=cv2.contourArea).reshape(-1,2)
        step=gaussian_filter1d(xy.astype(float),max(2.,.7*px),axis=0,mode='wrap',order=1)
        outward=-step[:,::-1]/np.maximum(.001,np.linalg.norm(step,axis=1,keepdims=True))
        return xy,outward
    target=outline((field>.0).astype('B'))
    if target is None:return result
    tx,tn=target
    def coords(xy,n):return np.c_[xy*[1.,-1.]/px,3.8*n]
    tree=cKDTree(coords(tx,tn))
    for side,key in ((-1,'east'),(1,'west')):
        ids,q,d=distance(fit,side)
        s,sub=catmull(len(ids),q)
        tri=triangles(sub)
        coarse=triangles(q)
        rest=(fit.v[ids]-[0,fit.eye_y,fit.eye_z])*100.
        W=neighbor(len(ids),q)
        active=d<17.
        geodesic=s@d
        chart=s[:,active]
        def observe(v):
            p=s@v
            uv=p[:,:2]*[px,-px]+fit.center
            hit,b,_=raster(np.c_[uv,p[:,2]],tri,w,h)
            mask=(hit>=0).astype('B')
            observations=outline(mask)
            if observations is None:return
            xy,normals=observations
            x,y=xy.T
            dist=interp(geodesic[:,None],tri,hit[y,x],b[y,x]).ravel()
            ok=dist<RIM_MM
            if ok.sum()<23*px or np.min(np.c_[x[ok],w-x[ok],y[ok],h-y[ok]])<3*px:return
            x,y,dist=x[ok],y[ok],dist[ok]
            corners=tri[hit[y,x]]
            weights=b[y,x]
            rows=np.c_[1.-weights.sum(1),weights]
            B=sparse.csr_matrix((rows.ravel(),corners.ravel(),np.arange(len(x)+1)*3),shape=(len(x),len(p)))
            # The last inside pixel is offset from the geometric edge.
            # Estimate the offset along the normal of the rendered contour.
            a=grad[y,x]
            outward=normals[ok]
            err=field[y,x]-.5*np.abs((a*outward).sum(1))/px
            # At the lobule the closest image edge may instead belong to
            # the jaw. If normals disagree, search along the matching roll.
            _,match=tree.query(coords(xy[ok],outward))
            compatible=(tn[match]*outward).sum(1)
            wrong=ramp(.71,.18,-(a*outward).sum(1))*ramp(.38,.82,compatible)
            offset=(xy[ok]-tx[match])*[1.,-1.]/px
            err+=wrong*(-(tn[match]*offset).sum(1)-err)
            a+=wrong[:,None]*(-tn[match]-a)
            merit=ramp(RIM_MM,4.,dist)*support[y,x]*ramp(7.5,4.,abs(err))
            if merit.sum()<px*19 or np.mean(merit)<.44:return
            F=B@chart
            J=sparse.hstack([F.multiply(k[:,None]) for k in a.T]+[sparse.csr_matrix(F.shape)],format='csr')
            score=np.average(abs(err),weights=ramp(RIM_MM,4.,dist))
            return J,err,merit,float(score)
        first=observe(rest)
        if first is None:
            result[key]=dict(accepted=False,reason='Cropped or uncertain ear outline')
            continue
        i,j=np.unique(np.sort(np.c_[q.ravel(),np.roll(q,-1,1).ravel()],axis=1),axis=0).T
        length=np.maximum(.71,np.linalg.norm(rest[i]-rest[j],axis=1))
        E=sparse.csr_matrix((np.tile([1.,-1.],len(i)),np.c_[i,j].ravel(),np.arange(len(i)+1)*2),
                            shape=(len(i),len(d)))[:,active]
        E=E.multiply((1./length)[:,None])
        L=(sparse.eye(len(d))-W)[:,active]
        prior=.48*(E.T@E)+.95*(L.T@L)+sparse.diags(.008+.15*ramp(6.,17.,d[active]))
        prior=sparse.block_diag([prior,prior,prior],format='csc')
        profile=lateral(fit,key,side,rest,s,tri,geodesic,active)
        z=sparse.csc_matrix(prior.shape)
        bias=np.zeros(prior.shape[0])
        if profile is not None:
            A,gain,power=profile
            z=A.T.multiply(power)@A
            bias=A.T@(power*gain)
        stacked=sparse.vstack([sparse.eye(len(rest)),s],format='csr')
        faces=np.vstack([coarse,tri+len(rest)])
        move=np.zeros_like(rest)
        data=first
        for _ in range(4):
            J,err,weight,score=data
            weight=weight/px
            H=J.T.multiply(weight)
            rhs=-err+J@move[active].T.ravel()
            step=spsolve((H@J+prior+z).tocsc(),H@rhs+bias).reshape(3,-1).T
            trial=np.zeros_like(move)
            trial[active]=step
            trial*=np.minimum(1.,4.9/np.maximum(.001,np.linalg.norm(trial,axis=1,keepdims=True)))
            correction,_=relax(rest,trial,active,W,stacked,faces,strict=True)
            trial=limit_movement(rest,trial+correction,coarse,s,tri,W)
            updated=observe(rest+trial)
            if updated is None or updated[-1]>score-.012:break
            data=updated
            move=trial
        peak=float(np.max(np.linalg.norm(move,axis=1)))
        accept=data[-1]+.055<first[-1] and peak>.08
        if accept:fit.v[ids]+=.01*move
        result[key]=dict(accepted=bool(accept),beforeMm=first[-1],afterMm=data[-1] if accept else first[-1],
                         peakMm=peak if accept else 0.,supportedMm=float(first[2].sum()/px))
    return result
