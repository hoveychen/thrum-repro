"""Calibrated neck detail on the same anatomical surface used by the face.

The studio turnarounds sometimes end in a collar or omit the throat. Use
only the portion each camera sees, tapering to the continuous seam colour
when a study is cropped. All distances in this module are model mm.
"""
import numpy as np
import cv2
from base import unit,ramp
from raster import read,raster,interp,sample
from bake import blur
from field_basis import calibrated

LUMA=np.float32([.213,.715,.072])


def native_gate(base,source,valid=None):
    """Reject clothing in the native retexture before its detail is mixed.

    Distinguish an exposure offset from a change of material by comparing
    pigment against the other registered views of the same surface.
    """
    # Do not let black space outside the UV island vote on this decision.
    if valid is None:valid=np.any(base>0,axis=2)
    mask=valid.astype('f')
    def local(field,sigma):
        if field.ndim==3:
            return blur(field*mask[:,:,None],sigma)/np.maximum(.0001,blur(mask,sigma))[:,:,None]
        return blur(field*mask,sigma)/np.maximum(.0001,blur(mask,sigma))
    a=local(base.astype('f'),3.)
    b=local(source.astype('f'),3.)
    light=a@LUMA
    q=np.clip((b@LUMA)/np.maximum(light,12.),.52,1.52)
    diff=np.linalg.norm(b-a*q[:,:,None],axis=-1)
    quality=ramp(34.,14.,diff)*ramp(69.,30.,abs((b@LUMA)-light))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17))
    quality[~valid]=1.
    safe=np.clip(local(cv2.erode(quality.astype('f'),kernel),4.),0.,1.)
    # Feather into the continuous skin colour *before* a material change,
    # including the valid pixels of an antialiased shirt silhouette.
    edge=(safe<.52)&valid
    if np.any(edge):
        distance=cv2.distanceTransform((~edge).astype('B'),cv2.DIST_L2,5)
        safe*=ramp(1.3,93.,distance)
    return safe


def continue_gate(face,neck,gate,size):
    """Transport the clothing rejection onto the matching edge of the face.

    The two UV charts have different texel scales and seam directions.
    Match physical points, then interpolate an inward taper on the head.
    A fully trusted join leaves the original photographic mix untouched.
    """
    from scipy.spatial import cKDTree
    head,uv,_,_,_,tri,_=face.frame()
    throat,st,*_=neck.frame()
    shared=cKDTree(face.v).query(throat)[0]<1.e-6
    if not shared.any():raise ValueError('Missing shared throat boundary')
    h,w=gate.shape
    pts,indices=np.unique(throat[shared],axis=0,return_inverse=True)
    sample_gate=sample(gate,st[shared]*[w,-h]+[-.5,h-.5])
    # A vertex on an additional UV seam has two samples. Both must
    # support scan detail before it can continue across the chart.
    trust=np.ones(len(pts),'f')
    np.minimum.at(trust,indices.ravel(),sample_gate)
    if trust.min()>=1.:return None
    distance,site=cKDTree(pts).query(head,k=min(4,len(pts)))
    distance=distance.reshape(len(head),-1)*100.
    site=site.reshape(distance.shape)
    weights=1./np.maximum(.01,distance)**2
    reject=((1.-trust[site])*weights).sum(1)/weights.sum(1)
    # Use the same physical seam band as the measured neck detail.
    reject*=ramp(9.44,1.33,distance[:,0])
    affected=np.max(reject[tri],axis=1)>0.
    if not affected.any():return None
    faces=tri[affected]
    q,b,_=raster(np.c_[uv*[size,-size]+[-.5,size-.5],np.ones(len(uv))],faces,size)
    ok=q>=0
    result=np.ones((size,size),'f')
    result[ok]-=interp(np.float32(reject[:,None]),faces,q[ok],b[ok])[:,0]
    return result.clip(0.,1.)


def bands(photo,valid,px):
    """High frequency colour plus restrained intermediate crease contrast."""
    a=photo.astype('f')
    l=a@LUMA
    low=blur(l,.198*px)
    mid=blur(l,.723*px)
    coverage=valid.astype('f')
    base=blur(a*coverage[:,:,None],3.05*px)/np.maximum(.05,blur(coverage,3.05*px))[:,:,None]
    wide=blur(l*coverage,9.36*px)/np.maximum(.05,blur(coverage,9.36*px))
    coarse=base@LUMA
    fine=1.09*(l-low)+.98*(low-mid)
    medium=(mid-coarse)*.89+np.clip(coarse-wide,-27.,24.)*.57
    chroma=a-base-(l-coarse)[:,:,None]
    return np.float32((fine+medium)[:,:,None]+.656*np.clip(chroma,-13.,13.))


def observe(fit,key,v,tri,xyz,n,base):
    from virtual_camera import registration
    photo,R,M=registration(fit,'neutral',key)
    if key=='front':
        field,mask=fit.d/'normal.png',fit.d/'mask.png'
    else:
        field,mask=[photo.with_name(key+'-'+k+'.png') for k in ('normal','mask')]
    if not all(q.is_file() for q in (photo,field,mask)):return
    label=read(mask)
    h,w=label.shape[:2]
    inv=np.linalg.inv(M[:2])
    px=np.linalg.norm(inv[0])
    def project(p):
        a=p@R.T
        return np.c_[(a[:,:2]-M[2])@inv,a[:,2]].astype('f')
    depth=raster(project(v),tri,w,h)[2]
    uv=project(xyz)
    eye=np.float32(R[2])
    face=n@eye
    visible=(face>.14)&(uv[:,0]>3)&(uv[:,1]>3)&(uv[:,0]<w-3)&(uv[:,1]<h-3)
    ix=np.flatnonzero(visible)
    if not len(ix):return
    valid=(label[:,:,0]>157)&(label[:,:,1]<121)&(label[:,:,2]<125)
    guard=cv2.distanceTransform(valid.astype('B'),cv2.DIST_L2,5)/px
    uv=uv[ix]
    support=ramp(.72,3.46,sample(guard,uv[:,:2]))
    support*=ramp(2.2,.11,abs(sample(depth,uv[:,:2])-uv[:,2]))
    strong=support>.005
    ix,uv,support=ix[strong],uv[strong,:2],support[strong]
    if len(ix)<48:return
    angles=read(field)
    color=read(photo)
    if angles.shape!=label.shape or color.shape!=label.shape:return
    measured=unit((sample(angles,uv).astype('f')/127.5-1.)*[-1.,1.,1.])
    observed=calibrated(fit,key,measured)@R
    dot=(observed*n[ix]).sum(1)
    support*=ramp(.18,.73,dot)*ramp(.145,.71,face[ix])*ramp(.09,.49,observed@eye)
    # The upper guard prevents chin stubble from wrapping down the neck.
    if key in ('face','front'):
        support*=ramp(90.,107.,-xyz[ix,1])
    from neck_plate import conflict
    support*=1.-conflict(color,valid,px,uv,base[ix])
    weight=support**2*face[ix]**4
    return ix,weight,sample(bands(color,valid,px),uv,cv2.INTER_CUBIC),observed


def detail(fit,head,neck,base):
    n=len(base)
    origin=np.array([0.,fit.eye_y,fit.eye_z])
    pos,uv,normals,t,hand,tri,_=neck.frame()
    p=(pos-origin)*100.
    # Trace the cut edge shared with the face. Both sides retain the same
    # low frequencies close to the UV seam through the full jaw excursion.
    from scipy.spatial import cKDTree
    gap=cKDTree(head.v).query(pos)[0]
    if not np.any(gap<.0001):raise ValueError('Missing shared throat boundary')
    distance=cKDTree(p[gap<.0001]).query(p)[0]
    fv,_,_,_,_,ft,_=head.frame()
    vertices=np.float32(np.vstack([p,(fv-origin)*100.]))
    faces=np.vstack([tri,ft+len(p)])
    hits,bary,_=raster(np.c_[uv*[n,-n]+[-.5,n-.5],np.ones(len(uv))],tri,n)
    ok=hits>=0
    hits,bary=hits[ok],bary[ok]
    def field(values):return interp(np.float32(values),tri,hits,bary)
    xyz=field(p)
    N=unit(field(normals))
    T=unit(field(t))
    B=-np.cross(N,T)*hand[tri[hits,0],None]
    taper=ramp(1.33,9.44,field(distance[:,None]))
    color=np.zeros_like(N)
    tilted=np.zeros_like(N)
    weights=np.zeros((len(xyz),1),'f')
    pigment=base[ok]
    for key in ('front','face','west','east','back'):
        if key!='front' and not (fit.d/'scan'/(key+'-mask.png')).is_file():continue
        data=observe(fit,key,vertices,faces,xyz,N,pigment)
        if not data:continue
        ix,w,detail,seen=data
        w=w[:,None]*(1.85 if key=='front' else .55 if key=='face' else 1.)
        color[ix]+=w*detail
        tilted[ix]+=w*seen
        weights[ix]+=w
    confidence=taper*ramp(.028,.55,weights)
    color/=np.maximum(.01,weights)
    result=base.copy()
    result[ok]=np.clip(result[ok]+np.clip(color,-41.,38.)*confidence,0.,255.)
    tilted=unit(tilted)
    local=np.c_[(tilted*T).sum(1),(tilted*B).sum(1),np.maximum(.26,(tilted*N).sum(1))]
    slopes=np.zeros_like(result)
    slopes[:,:,2]=1.
    slopes[ok]=unit(slopes[ok]+(unit(local)-slopes[ok])*confidence*.69)
    return result,slopes
