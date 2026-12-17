"""Fit and report the fine hair outside the opaque part of each reference.

A good bulk silhouette alone can hide a missing fringe. The fitting pass
uses projected line integrals and known strand diameters. Verification
measures the isolated final render independently of this approximation.
"""
import cv2
import numpy as np
from scipy.sparse import coo_matrix,vstack,diags
from scipy.optimize import lsq_linear
from scipy.ndimage import gaussian_filter1d
from base import ramp
from hair_ridges import matte
from hair_guides import sample as arc
from raster import sample,raster


def thin_metrics(reference,render,k,region=None):
    """Opacity-weighted support in a band beyond the solid reference."""
    alpha,dist=matte(reference,k)
    trial,_=matte(render,k)
    evaluate=(dist>2.8)&(dist<62.)
    if region is not None:evaluate&=region
    def signals(a):
        return np.maximum(a-.031,0.)*evaluate
    a,b=signals(alpha),signals(trial)
    def rate(x,y):
        if x.sum()<.1:return None
        nearest=cv2.distanceTransform((y<=.022).astype(np.uint8),cv2.DIST_L2,5)/k
        return round(float(np.sum(x*(nearest<=1.8))/x.sum()),4)
    return dict(referenceAreaMm2=round(float(a.sum()/k**2),2),renderAreaMm2=round(float(b.sum()/k**2),2),
                recall=rate(a,b),precision=rate(b,a))


def visible(s,view):
    xy,z=view.xy(s.v)
    return raster(np.c_[xy,z],s.tri,view.color.shape[0])[2]


def footprints(s,view,mask,paths,diameter,ids):
    """One sparse optical contribution per observed strand and image cell."""
    k=float(np.mean(view.scale))
    # Cells are about one mm independently of the input resolution.
    size=int(np.clip(round(mask.shape[0]/k),192,512))
    ratio=size/mask.shape[0]
    alpha,_=matte(view.color,k)
    u=2.15*k
    weight=ramp(1.1,3.8,mask)
    target=cv2.GaussianBlur(alpha*weight,(0,0),u)
    target=cv2.resize(target,(size,size),interpolation=cv2.INTER_AREA)
    # Integrate at submillimetre spacing to handle a long strand passing
    # quickly through one or two pixels. Weight foreshortening in 2D.
    n=len(ids)
    count=369
    t=np.linspace(0,1,count)
    q=arc(paths[ids],np.broadcast_to(t,(n,count)))
    xy,z=view.xy(q)
    depth=visible(s,view)
    w=sample(weight,xy)*(z>sample(depth,xy)-.2)
    if view.i==0:w*=ramp(-2.2*s.ipd,-1.4*s.ipd,q[:,:,2])
    w*=np.all((xy>1)&(xy<mask.shape[0]-2),axis=2)
    ds=np.linalg.norm(np.gradient(xy,axis=1),axis=2)/k
    envelope=1.-.14*t-.81*ramp(.89,1.,t)
    ink=w*ds*diameter*envelope*(k*ratio)**2
    ij=np.rint((xy+.5)*ratio-.5).astype(int).clip(0,size-1)
    ii,jj=np.nonzero(ink>1.e-6)
    if not len(ii):return
    flat=ij[ii,jj,1]*size+ij[ii,jj,0]
    mat=coo_matrix((ink[ii,jj],(flat,ii)),shape=(size*size,n)).tocsr()
    # Restrict the solve to observed cells. Gaussian integration preserves
    # total coverage and tolerates registration differences of a few pixels.
    sigma=2.15*k*ratio
    radius=round(2.4*sigma)
    a=np.arange(-radius,radius+1)
    kernel=np.exp(-.5*(a/sigma)**2)
    kernel/=kernel.sum()
    # Blur a sparse matrix with separable one-dimensional kernels.
    def blur(matrix,vertical):
        yy,xx=np.nonzero(np.asarray(matrix.sum(1)).reshape(size,size)>0)
        x=xx[:,None] if vertical else xx[:,None]+a
        y=yy[:,None]+a if vertical else yy[:,None]
        valid=(x>=0)&(x<size)&(y>=0)&(y<size)
        old=np.broadcast_to((xx+size*yy)[:,None],valid.shape)
        new=x+size*y
        weights=np.broadcast_to(kernel,valid.shape)
        return coo_matrix((weights[valid],(new[valid],old[valid])),shape=(size*size,)*2).tocsr()@matrix
    mat=blur(blur(mat,False),True)
    sel=np.asarray(mat.sum(1)).ravel()>1.e-6
    return mat[sel],target.ravel()[sel]


def fit(s,p,views,masks,observed,stats):
    """Allocate distinct followers under the existing root budget.

    The inverse problem is underconstrained. Keep a confidence-weighted
    prior and cap increases, especially for single-view interpretations.
    """
    lines=stats['separateStrokes']['guides']
    if not lines:return
    ids=np.array([i for i,*_ in lines])
    initial=observed[ids].astype(float)
    paired=np.array([len(row[1])==2 for row in lines])
    diameter=s.cfg['diameterUm']*.001*.74
    datasets=[footprints(s,v,mask,p,diameter,ids) for v,mask in zip(views,masks)]
    valid=[d for d in datasets if d is not None]
    if not valid:return
    mat=vstack([item[0] for item in valid],format='csr')
    raw=np.concatenate([item[1] for item in valid])
    # The log converts overlapping line opacity to additive optical depth.
    rhs=-np.log1p(-np.clip(raw,0.,.86))
    norm=np.sqrt(np.asarray(mat.power(2).sum(0)).ravel())
    penalty=np.maximum(.019,norm*np.where(paired,.42,.90))
    augmented=vstack((mat,diags(penalty)),format='csr')
    target=np.r_[rhs,penalty*initial]
    limit=np.minimum(np.where(paired,30,12),2.65*initial+np.where(paired,4.,2.))
    lower=np.maximum(1.,.55*initial)
    solution=lsq_linear(augmented,target,bounds=(lower,limit),
                        method='trf',tol=1.e-5,max_iter=24,lsmr_tol=1.e-5)
    if not np.isfinite(solution.x).all():return
    fitted=np.rint(solution.x)
    # Protect low-density previews. A strand is always a physical child,
    # including a new single strand at the most distant end of a lock.
    max_new=.018*len(p)*s.cfg['children']
    delta=(fitted-initial).sum()
    if delta>max_new:fitted=np.rint(initial+(fitted-initial)*(max_new/delta))
    def error(x):return np.linalg.norm(mat@x-rhs)
    before,after=error(initial),error(fitted)
    if after<before:observed[ids]=fitted.astype(int)
    stats['separateStrokes']['strands']=int(observed[ids].sum())
    stats['coverage']=dict(initialStrands=int(initial.sum()),fittedStrands=int(observed[ids].sum()),
                           initialResidual=round(float(before),4),fittedResidual=round(float(min(before,after)),4))
