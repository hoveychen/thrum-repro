"""Register a photographed lateral ear without a macro or a measured depth.

Fit broad, directed changes of the two camera-space normal components.
No relative depth is inferred from intensity. The fit is local to the ear,
and never changes the calibrated camera used to score the rest of the head.
"""
import cv2
import numpy as np
from scipy.optimize import minimize
from base import unit,ramp,catmull
from cameras import camera_matrix,project
from field_basis import calibrated
from raster import read,raster,interp,sample


def directed(a,b):
    return float((a*b).sum()/max(1.e-9,np.sqrt((a*a).sum()*(b*b).sum())))


def affine(params):
    return np.array([[np.exp(params[2]),params[4]],[params[5],np.exp(params[3])]])


def register(model,observed,mask,pitch,span):
    """Match the helix and the folds within it. Work at physical scale."""
    def ridges(field):
        a=field[:,:,:2].astype('f')
        return cv2.GaussianBlur(a,(0,0),pitch*.9)-cv2.GaussianBlur(a,(0,0),pitch*7.)
    base=ridges(model)
    photo=ridges(observed)
    if not np.all(np.isfinite(photo)) or np.max(abs(photo))<1.e-4:return
    core=mask>.56
    y,x=np.nonzero(core)
    if len(x)<100:return
    centre=(np.array(core.shape[::-1])-1.)*.5
    x0=max(0,x.min()-2);x1=min(x.max()+2,base.shape[1])
    y0=max(0,y.min()-2);y1=min(y.max()+2,len(base))
    patch=np.s_[y0:y1,x0:x1]
    result=[]
    # Keep one group of tiles out of both the initial correlation and
    # the affine solve. This checks local consistency within this view.
    verification=(x//5+y//5)%3==0
    use=~verification
    if min(np.sum(verification),np.sum(use))<25:return
    search=mask.astype('f').copy()
    search[y[verification],x[verification]]=0.
    # Translation search comes first because a wrong lobe can be over a
    # centimetre from the fitted one. The local solve can then adjust scale
    # and shear without a free optical flow across the jaw.
    for sx in (.86,1.,1.16,1.3):
        for sy in (.88,1.,1.12):
            w,h=np.rint([(x1-x0)*sx,(y1-y0)*sy]).astype(int)
            if w>=base.shape[1] or h>=base.shape[0]:continue
            tx=cv2.resize(base[patch],(w,h))
            mk=cv2.resize(search[patch],(w,h))
            corr=cv2.matchTemplate(photo,tx,cv2.TM_CCORR_NORMED,mask=mk)
            yy,xx=np.indices(corr.shape)
            dx=(xx+sx*(centre[0]-x0)-centre[0])/pitch
            dy=(yy+sy*(centre[1]-y0)-centre[1])/pitch
            r=np.hypot(dx,dy)/span
            reward=np.where(np.isfinite(corr),corr,-2.)-.07*(r/.4)**2-.02*(np.log(sx)**2+np.log(sy)**2)/.08
            idx=np.unravel_index(reward.argmax(),reward.shape)
            result.append((reward[idx],np.array([dx[idx],dy[idx],np.log(sx),np.log(sy),0.,0.])))
    if not result:return
    # Check separate spatial samples and both ends of the ear. A single
    # edge, a dark sideburn or a neck crease cannot supply both rolls.
    xy=np.stack((x,y),1).astype('f')
    ctx=(xy-centre)/pitch
    src=base[core]
    def response(params,idx):
        return sample(photo,centre+(ctx[idx]@affine(params)+params[:2])*pitch)
    def loss(params):
        return 1.-directed(src[use],response(params,use))+.02*((params[:2]/(.3*span))**2).sum()+.025*((params[2:]/.25)**2).sum()
    seed=max(result,key=lambda row:row[0])[1]
    bounds=[(-.48*span,.48*span)]*2+[(-.24,.29)]*2+[(-.2,.2)]*2
    seed=np.clip(seed,*np.array(bounds).T)
    res=minimize(loss,seed,method='Powell',bounds=bounds,options={'xtol':.001,'maxiter':10})
    p=min((seed,res.x,np.zeros(6)),key=loss)
    predicted=response(p,verification)
    ref=src[verification]
    before=directed(ref,photo[core][verification])
    score=directed(ref,predicted)
    upper=ctx[verification,1]<0.
    halves=[directed(ref[part],predicted[part]) for part in (upper,~upper)]
    # Compare against displaced observations of this side. The scale of
    # the null varies with relief, resolution and the available field.
    alternative=[directed(ref,response(p+np.r_[.26*span*np.array([np.cos(t),np.sin(t)]),np.zeros(4)],verification))
                 for t in np.arange(12)*np.pi/6.]
    if min(halves)<=0 or score<=max(alternative) or score<=np.mean(alternative)+3*np.std(alternative):return
    # A sub-pixel improvement is insufficient reason to replace skin.
    # An aligned or inconclusive observation must leave the bake intact.
    displacement=np.linalg.norm(ctx[verification]@(affine(p)-np.eye(2))+p[:2],axis=1)
    # Keep the original material when the unshifted ear already matches
    # better than even the strongest displaced fold in this same field.
    # A marginally better warp can erase a well resolved helix.
    if before>max(alternative) or score<=before or np.median(displacement)*pitch<=1.:return
    if np.any(np.linalg.svd(affine(p),compute_uv=False)<.7):return
    return affine(p),p[:2],dict(before=before,after=score,sections=halves,
                              offsetMm=p[:2].tolist(),matrix=affine(p).tolist(),
                              displacedPeak=float(np.max(alternative)))


def observe(fit,mesh,side):
    from pinna_material import distance
    xyz,_,N,_,_,tri,vi=mesh.frame()
    p=(xyz-[0.,fit.eye_y,fit.eye_z])*100.
    i,quads,d=distance(fit,side)
    S,_=catmull(len(i),quads)
    return alignment(fit,side,p,N,tri,(S@d)[vi])


def alignment(fit,side,p,N,tri,geodesic):
    """Same registration on the subdivided fit and the UV-split material."""
    from pinna_capture import origin,matrix,patch
    key='west' if side>0 else 'east'
    src=fit.d/'scan'
    path=src/(key+'-normal.png')
    if not path.is_file() or not (src/(key+'.png')).is_file():return
    photo=read(src/(key+'.png'))
    field=read(path).astype('f')/127.5-1
    if photo.shape!=field.shape or photo.shape[0]!=photo.shape[1]:return
    size=len(photo)
    world=camera_matrix(fit,side*90,size)
    centre,h=origin(fit,side)
    if h<=0:return
    r=matrix(side,90.)
    at=project(np.array([centre*.01+[0.,fit.eye_y,fit.eye_z]]),world,size)[0,:2]
    eye=calibrated(fit,key,field*[-1.,-1.,1.]).astype('f')
    scene=2.35*h
    w=320
    pitch=w/scene
    centre_px=np.full(2,(w-1)*.5)
    screen=np.stack(np.indices((w,w))[::-1],2)
    px=world[2]*.01
    coords=at+(screen-centre_px)*(px/pitch)
    source=sample(eye,coords)
    q,b,z=raster(patch(p,centre,r,scene,w),tri,w)
    reference=unit(interp(N,tri,q.ravel(),b.reshape(-1,2))).reshape(w,w,3)@r.T
    dist=interp(geodesic[:,None],tri,q.ravel(),b.reshape(-1,2)).reshape(w,w)
    mask=ramp(5.,1.,dist)*(q>=0)*ramp(-.2,.1,reference[:,:,2])
    if not np.any(mask>.56):return
    if np.min(np.minimum(coords,size-1-coords)[mask>.56])<0:return
    solution=register(reference,source,mask,pitch,h)
    if solution is None:return
    scale,move,summary=solution
    def mapped(points):
        return at+(((points-centre)@r[:2].T)@scale+move)*px
    return mapped,summary,photo,eye,r,px,centre,h


def duplicate(points,centre,h,d,r,normals,T,B):
    """Find a painted roll running from the ear onto smooth skin.

    Accumulate the signed change of normal in a lateral plane. Pores and
    stubble cancel at this scale. A displaced fold remains coherent for
    several millimetres. Reject only a contour connected to the pinna.
    """
    pitch=2.
    size=int(np.ceil(3.*h*pitch))
    xy=(points-centre)@r[:2].T
    ij=np.rint(xy*pitch+size*.5).astype('i').clip(0,size-1)
    loc=(ij[:,1],ij[:,0])
    plane=(T*normals[:,:1]+B*normals[:,1:2])@r[:2].T
    grid=np.zeros((size,size,3),'f')
    np.add.at(grid,loc,np.c_[plane,np.ones(len(d))])
    grid/=np.maximum(1.,grid[:,:,2:])
    inside=np.zeros((size,size),'B')
    np.maximum.at(inside,loc,(d<3.).astype('B'))
    field=cv2.GaussianBlur(grid,(0,0),pitch)
    # A biased neutral tangent or a broad cheek gradient can raise the
    # noise estimate more than an actual displaced outline. Measure a
    # roll against its surroundings, on the same lateral plane.
    broad=cv2.GaussianBlur(grid,(0,0),4.*pitch)
    def direction(a):return a[:,:,:2]/np.maximum(.3,a[:,:,2:])
    energy=np.linalg.norm(direction(field)-direction(broad),axis=2)
    # Estimate normal variability on the unaffected skin in this chart.
    exterior=(d>.49*h)&(d<.90*h)
    if not exterior.any():return np.zeros_like(d)
    reference=energy[loc][exterior]
    median=np.median(reference)
    sigma=1.4826*np.median(abs(reference-median))
    candidate=(energy>max(4./127.5,median+4.*sigma))&(field[:,:,2]>.5)
    radius=int(round(pitch*2.))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2)
    reach=cv2.dilate(candidate.astype('B')|inside,kernel)
    _,labels=cv2.connectedComponents(reach)
    touching=np.unique(labels[inside>0])
    linked=candidate&np.isin(labels,touching)
    connected=np.zeros_like(inside)
    if linked.any():
        # Fill the interior of a fold while leaving the rest of the
        # temporal surface available as colour evidence.
        zone=cv2.morphologyEx((linked|(inside>0)).astype('B'),cv2.MORPH_CLOSE,kernel,iterations=3)
        contours,_=cv2.findContours(zone,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(connected,contours,-1,1,-1)
    margin=cv2.distanceTransform(1-connected,cv2.DIST_L2,5)/pitch
    return ramp(7.,2.,margin[loc])*ramp(44.,39.,d)


def observation(data,xyz,tri,points,N,d):
    """Sample registered normal directions only where the ear is visible."""
    from pinna_capture import patch
    mapped,info,photo,field,r,px,centre,h=data
    span=2.*h
    size=640
    _,_,z=raster(patch(xyz,centre,r,span,size),tri,size)
    projected=patch(points,centre,r,span,size)
    query=mapped(points)
    gap=sample(z,projected[:,:2])-projected[:,2]
    valid=np.minimum(query,len(photo)-1-query).min(1)
    confidence=ramp(.9,.13,abs(gap))*ramp(.02,.42,N@r[2])*ramp(.4,2.,valid/px)
    # Require the centre of the pinna to be observed on this side. Do
    # not let clamped pixels at a cropped edge colour a missing lobe.
    keep=(d<2.)&(confidence>.6)
    visible=(d<2.)&(abs(gap)<.5)&(N@r[2]>.42)
    if np.sum(keep)<64 or not visible.any() or (valid[visible]<1.).any():return
    seen=unit(sample(field,query)@r)
    agreement=np.sum(seen*N,1)
    if np.median(agreement[keep])<.5:return
    return seen,agreement,query,confidence,keep


def apply(fit,mesh,side,skin,normal,orm):
    from pinna_material import chart,join,occlusion
    data=observe(fit,mesh,side)
    if data is None:return
    _,info,photo,_,r,_,centre,h=data
    uv,points,N,T,B,xyz,tri,d=chart(fit,mesh,side,len(skin))
    selected=observation(data,xyz,tri,points,N,d)
    if selected is None:return
    seen,agreement,query,confidence,keep=selected
    sampled=sample(photo,query,cv2.INTER_CUBIC).astype('f')
    # Both the previous duplicate and the new observation are limited by
    # the skin attachment. Never project the whole side portrait again.
    outside=duplicate(points,centre,h,d,r,normal[uv],T,B)
    block=join(fit,side,uv,points,N,T,B,d,skin,normal,orm,exclusion=outside)
    info['outside']=int(((d>9.)&(outside>.5)).sum())
    old=skin[uv].astype('f')
    gain=np.quantile(old[keep],.60,axis=0)/np.maximum(12.,np.quantile(sampled[keep],.60,axis=0))
    colour=sampled*np.clip(gain,.69,1.45)
    weight=confidence*ramp(8.,2.,d)*(1.-block)
    ao=occlusion(points,N,xyz,tri,centre,1.4*h)
    colour*=np.clip(1.-.19*(.83-ao),.84,1.014)[:,None]
    skin[uv]=old+weight[:,None]*(colour-old)
    tangent=unit(np.c_[(seen*T).sum(1),(seen*B).sum(1),np.maximum(.64,agreement)])
    a=weight*(.27+.41*ramp(.08,.72,agreement))
    normal[uv]=unit(normal[uv]+a[:,None]*(tangent-normal[uv]))
    occ=orm[uv][:,0].astype('f')
    orm[uv[0],uv[1],0]=occ+(np.minimum(occ,255.*(.25+.75*ao))-occ)*weight
    info['texels']=int((weight>.5).sum())
    # The profile primarily sees the outer rim. The calibrated frontal
    # normal and colour can also describe its camera-facing inside.
    from pinna_portrait import refine
    improved=refine(fit,points,N,T,B,xyz,tri,d,skin[uv].astype('f'),normal[uv],orm[uv],block)
    if improved is not None:
        skin[uv],normal[uv],orm[uv[0],uv[1],0]=improved
        info['frontalDetail']=True
    return info
