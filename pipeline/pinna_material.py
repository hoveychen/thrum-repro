"""Calibrated ear material in the final head UVs.

The four tiles are observations of a clay guide. Retain the posterior
seam from the multi-view bake. Visibility and a topological falloff
prevent an ear from being projected a second time onto the temple.
"""
import json
import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from base import unit,ramp,catmull,subset
from conform import mirror,islands
from raster import read,sample,raster,interp
from bake import blur
from pinna_capture import matrix,patch,origin,ANGLES,SIDES
from multifit import depth_axis,depth_scale

SIZE=768
# HM08 ear interiors, helix and the free rim, excluding the posterior
# attachment and the disconnected scalp and brow poles in the same range.
INTERIOR=np.r_[12011:12143,12164,12167:12321]


def distance(fit,side):
    f,ft,tag=islands()
    ids,_,quad,_=subset(f,ft,tag==0)
    seeds=INTERIOR if side==1 else mirror()[INTERIOR]
    edges=np.unique(np.sort(np.stack([quad.ravel(),np.roll(quad,1,1).ravel()],1),axis=1),axis=0)
    i,j=edges.T
    length=np.linalg.norm(fit.v[ids[i]]-fit.v[ids[j]],axis=1)*100.
    graph=csr_matrix((length,(i,j)),shape=(len(ids),len(ids)))
    dist=dijkstra(graph,directed=False,indices=np.flatnonzero(np.isin(ids,seeds)),min_only=True)
    return ids,quad,np.minimum(dist,45.)


def chart(fit,mesh,side,n):
    ids,quad,dist=distance(fit,side)
    S,_=catmull(len(ids),quad)
    p,uv,norm,tangent,sign,tri,vi=mesh.frame()
    if S.shape[0]!=len(mesh.v):raise ValueError('Ear bake requires the subdivided master cage')
    geodesic=(S@dist)[vi]
    faces=tri[np.min(geodesic[tri],axis=1)<44.]
    c=uv*[n,-n]+[-.5,n-.5]
    x,y=np.maximum(0,np.floor(c[faces].min(axis=(0,1))).astype(int)-2)
    a,b=np.minimum(n,np.ceil(c[faces].max(axis=(0,1))).astype(int)+3)
    q,bar,_=raster(np.c_[c-[x,y],np.ones(len(c))],faces,a-x,b-y)
    v,u=np.where(q>=0)
    hit=q[v,u]
    bc=bar[v,u]
    d=interp(geodesic[:,None],faces,hit,bc)[:,0]
    keep=d<44.
    v,u,hit,bc,d=[k[keep] for k in (v,u,hit,bc,d)]
    def gather(attr):return interp(attr,faces,hit,bc)
    xyz=(p-[0.,fit.eye_y,fit.eye_z])*100.
    points=gather(xyz)
    N=unit(gather(norm))
    T=unit(gather(tangent))
    T=unit(T-N*(T*N).sum(1,keepdims=True))
    B=-np.cross(N,T)*sign[faces[hit,0],None]
    return (v+y,u+x),points,N,T,B,xyz,tri,d


def views(folder):
    files=[folder/('ears'+suffix+'.png') for suffix in ('','-normal','-depth')]
    config=folder/'clay-ears.json'
    if not config.is_file() or not all(p.is_file() for p in files):return
    plate=json.loads(config.read_text())
    if tuple(plate['angles'])!=ANGLES or tuple(plate['sides'])!=SIDES:raise ValueError('Ear camera order changed')
    sheets=[read(f) for f in files]
    if any(a.shape[1]!=a.shape[0] for a in sheets):raise ValueError('Non-square ear macro')
    def tile(a,i,j):
        n=len(a)//2
        return cv2.resize(a[i*n:(i+1)*n,j*n:(j+1)*n],(SIZE,SIZE),interpolation=cv2.INTER_AREA)
    for j,side in enumerate(SIDES):
        for i,angle in enumerate(ANGLES):
            color,normal,depth=[tile(a,i,j) for a in sheets]
            yield side,angle,plate['widthMm'],color,normal,depth


def registration(fit,side,angle,span,xyz,tri,color,normal,depth):
    center,_=origin(fit,side)
    r=matrix(side,angle)
    pitch=SIZE/span
    proj=patch(xyz,center,r,span,SIZE)
    hit,bar,z=raster(proj,tri,SIZE)
    valid=hit>=0
    cover=np.min(color,axis=2)<230
    inside=cv2.distanceTransform(cover.astype('B'),cv2.DIST_L2,5)/pitch
    # Match the outer edge only. The profile has no white gap behind
    # the rim, so compare foreground depth rather than skin colour.
    flow=np.zeros((SIZE,SIZE,2),'f')
    if angle==ANGLES[0]:
        from scipy.ndimage import gaussian_filter1d
        def boundary(mask):
            xx=mask[:,::-side].argmax(1)
            return xx if side<0 else SIZE-1-xx
        error=boundary(cover)-boundary(valid)
        error=gaussian_filter1d(np.clip(error,-pitch*3.,pitch*3.),pitch*.9)
        flow[:,:,0]=error[:,None]*ramp(15.,1.4,abs(np.arange(SIZE)-boundary(valid)[:,None])/pitch)
    raw=depth_axis(depth)
    N=unit((normal.astype('f')/127.5-1.)*[-1.,-1.,1.])
    return center,r,z,inside,N,flow,raw


def occlusion(points,N,xyz,tri,center,span):
    """Cosine-weighted visibility from a fixed low-discrepancy sphere."""
    count=36
    u=(np.arange(count)+.5)/count
    lat=np.arccos(1.-2.*u)
    lon=np.arange(count)*np.pi*(3.-np.sqrt(5.))
    directions=np.c_[np.sin(lat)*np.cos(lon),np.cos(lat),np.sin(lat)*np.sin(lon)]
    visible=np.zeros(len(points))
    total=np.zeros(len(points))
    for L in directions:
        h=unit(np.cross(L,[0.,1.,0.]))
        axes=np.asarray([h,np.cross(h,L),L])
        proj=patch(xyz,center,axes,span*1.6,256)
        _,_,depth=raster(proj,tri,256)
        q=patch(points+.44*N,center,axes,span*1.6,256)
        cosine=np.maximum(0.,N@L)
        seen=ramp(1.38,.22,sample(depth,q[:,:2])-q[:,2])
        visible+=cosine*seen
        total+=cosine
    return visible/np.maximum(total,.001)


def apply(fit,mesh,skin,normal,orm,folder=None):
    info={}
    study=set()
    for side,angle,span,photo,field,depth in views(folder or fit.d/'scan'):
        study.add(side)
        if angle==ANGLES[0]:
            uv,points,N,T,B,xyz,tri,d=chart(fit,mesh,side,len(skin))
            scalp=join(fit,side,uv,points,N,T,B,d,skin,normal,orm)
            rgb=skin[uv].astype('f')
            weight=np.zeros(len(d))
            result=np.zeros((len(d),6))
            coverage=np.zeros(len(d))
        center,r,z,inside,source,flow,dep=registration(fit,side,angle,span,xyz,tri,photo,field,depth)
        pix=patch(points,center,r,span,SIZE)
        xy=pix[:,:2]
        uv0=xy+sample(flow,xy)
        confidence=ramp(.073,.39,N@r[2])*ramp(.91,.18,sample(z,xy)-pix[:,2])
        confidence*=ramp(.14,1.04,sample(inside,uv0))*ramp(.5,3.8,(SIZE*.5-abs(uv0-SIZE*.5).max(1))*span/SIZE)
        # Fit the depth gauge to the pinna only. The scalp and temple
        # can span ten times its depth range, with a different scale.
        ok=(d<2.)&(confidence>.65)
        cal=depth_scale(sample(dep,uv0[ok][::4]),pix[ok,2][::4]) if ok.sum()>400 else (0.,0.,0.)
        if cal[2]>.1:
            mismatch=abs(sample(dep,uv0)*cal[0]+cal[1]-pix[:,2])
            confidence*=1.-.72*cal[2]*ramp(4.5,12.,mismatch)*ramp(6.,1.,d)
        coverage=np.maximum(coverage,confidence)
        # Prefer the lateral study throughout the bowl. A single dominant
        # camera per feature keeps the branching inner fold intact.
        preference=np.maximum(.06,N@r[2])**2.5
        w=confidence*preference*(1. if angle==ANGLES[0] else 4.)
        q=sample(photo.astype('f'),uv0,cv2.INTER_CUBIC)
        area=(confidence>.8)&(d<4.)&(N@r[2]>.5)
        if area.sum()<40:area=confidence>.05
        if not area.any():area=np.ones(len(d),bool)
        old=np.quantile(rgb[area],.6,axis=0)
        new=np.quantile(q[area],.6,axis=0)
        balance=old/np.maximum(12.,new)
        gain=np.clip(.76*balance+.24*np.mean(balance),.65,1.4)
        luma=(q@[.24,.65,.11])
        feature=cv2.cvtColor(photo,cv2.COLOR_RGB2GRAY).astype('f')
        broad=blur(feature,2.4*SIZE/span)
        small=blur(feature,.22*SIZE/span)
        q*=gain
        q+=.34*(luma-sample(small,uv0))[:,None]
        # The macro includes some directional contrast. Leave the low
        # band to the mesh and retain shadowing inside narrow cavities.
        q+=.17*(sample(broad,uv0)-luma)[:,None]
        obs=unit(sample(source,uv0)@r)
        slope=obs-(obs*N).sum(1,keepdims=True)*N
        slope*=ramp(.1,.68,(obs*N).sum(1))[:,None]
        sy,sx=np.gradient(small)
        micro=-np.c_[sample(sx,uv0),sample(sy,uv0),np.zeros(len(d))]@r
        # Store only the measured residual. No camera lookup at runtime.
        delta=.67*slope+np.clip(.013*micro,-.093,.093)
        result+=np.hstack([q,delta])*w[:,None]
        weight+=w
        info[str(side)+'/'+str(int(angle))]=dict(scale=gain.tolist(),depthAgreement=float(cal[-1]))
        if angle!=ANGLES[-1]:continue
        fused=result/np.maximum(1e-8,weight[:,None])
        mask=ramp(12.1,4.7,d)*ramp(.006,.23,weight)*ramp(.05,.81,coverage)*(1.-scalp)
        if not np.any(mask>.25):continue
        ao=occlusion(points,N,xyz,tri,center,span)
        tint=fused[:,:3]*np.clip(1.-.24*(.83-ao),.8,1.015)[:,None]
        skin[uv]=rgb+(tint-rgb)*mask[:,None]
        local=fused[:,3:]
        nt=unit(np.stack([(local*T).sum(1),(local*B).sum(1),np.ones(len(local))],1))
        normal[uv]=unit(normal[uv]+(nt-normal[uv])*mask[:,None])
        occ=orm[uv][:,0].astype('f')
        orm[uv[0],uv[1],0]=occ+(np.minimum(occ,255.*(.25+.75*ao))-occ)*mask
        from pinna_portrait import refine
        improved=refine(fit,points,N,T,B,xyz,tri,d,skin[uv].astype('f'),normal[uv],orm[uv],scalp)
        if improved is not None:
            skin[uv],normal[uv],orm[uv[0],uv[1],0]=improved
        info[str(side)]=dict(texels=int((mask>.5).sum()),meanAO=round(float(ao[mask>.25].mean()),3))
    # Retain the full calibrated macro path whenever it is available.
    # A profile with reliable registered folds can supply material on a
    # missing side, without manufacturing a depth observation.
    if folder is None:
        from profile_ear import apply as profile
        for side in SIDES:
            if side in study:continue
            entry=profile(fit,mesh,side,skin,normal,orm)
            if entry is not None:info[str(side)]=dict(method='profile normals',**entry)
    if info:(fit.cache/'pinna-material.json').write_text(json.dumps(info,indent=2)+'\n')
    return info

def join(fit,side,uv,points,N,T,B,d,skin,normal,orm,*,exclusion=None):
    """Continue the measured scalp *behind* the ear, on its own surface.

    A side camera sees a helix in front of this region. A small registration
    error otherwise stamps a second rim or lobe onto the smooth temple. Fit
    low frequencies in the temporal plane from valid adjacent skin. Recover
    the high band at physical pitch from a hidden-ear-free posterior patch.
    """
    from scipy.spatial import cKDTree
    from conform import EAR_ROOT
    from cameras import camera_matrix,project
    centers=EAR_ROOT if side>0 else mirror()[EAR_ROOT]
    roots=(fit.v[centers]-[0.,fit.eye_y,fit.eye_z])*100.
    near=cKDTree(roots).query(points)[0]
    facing=N[:,0]*side
    pos=points-origin(fit,side)[0]
    x,y,z=(pos*[side,1.,1.]).T
    # Distance along the material is large at an occluded attachment
    # even where its straight-line distance to the rim is very small.
    floor=ramp(.12,.75,facing)*ramp(3.2,9.1,d)
    core=ramp(28.,15.,near)
    # The superior attachment runs forward from the posterior seam and
    # rolls onto the temporal plane. Do not copy the edge of a profile
    # across it. Anchor the taper on the fitted helix, with angular support.
    ids=np.array([12014,12024,12025,12026,12034,12036])
    if side<0:ids=mirror()[ids]
    upper=(fit.v[ids]-[0.,fit.eye_y,fit.eye_z])*100.
    delta=cKDTree(upper).query(points)[0]
    taper=ramp(18.,7.,delta)*ramp(22.,11.,d)
    roll=taper*ramp(.54,.91,facing)*ramp(.3,2.6,d)
    roll=np.maximum(roll,taper*ramp(.79,.98,facing)*ramp(.44,.16,N[:,2]))
    # Incline the chart with the long axis of the head. Include the
    # strip where the rear and side camera support changes rapidly.
    back=ramp(4.,-9.,z+.40*y)*ramp(42.,29.,d)*ramp(45.,26.,abs(y))
    alpha=np.maximum(roll,floor*np.maximum(core,back))
    exposed=facing>.54
    safe=ramp(10.,19.,d)*exposed
    if exclusion is not None:
        # A displaced lobe may extend beyond the usual rear occlusion
        # band. Never include the rejected ear in the replacement tone.
        alpha=np.maximum(alpha,floor*exclusion)
        safe*=1.-exclusion
    if np.count_nonzero(alpha>.25)<32:return np.zeros_like(d)
    # Splat broad tone into a lateral chart in physical units. Ignore
    # the cartilage and cap the leverage of irregular UV density.
    span=360
    pix=(np.c_[z,-y]*2.+span*.5).round().astype(int).clip(0,span-1)
    loc=(pix[:,1],pix[:,0])
    rgb=skin[uv].astype('f')
    canvas=np.zeros((span,span,4),'f')
    np.add.at(canvas,loc,np.c_[rgb,np.ones(len(pix))]*safe[:,None])
    canvas/=np.maximum(1.,canvas[:,:,3:]*.25)
    def average(radius,fallback=None):
        k=blur(canvas,radius*2.)[loc]
        if fallback is None:return k[:,:3]/np.maximum(.001,k[:,3:])
        # If both sides of the neighbourhood were occluded, division by
        # an arbitrarily small support produces black bands. A wider
        # observed region is a prior for those pixels only.
        return (k[:,:3]+fallback*.06)/(k[:,3:]+.06)
    if exclusion is None:
        tone=average(4.6)
        broad=average(10.2)
    else:
        exposed=(safe>.6)&(z<0.)
        if not exposed.any():exposed=(d<4.)&(facing>.25)
        if not exposed.any():return np.zeros_like(d)
        around=np.median(rgb[exposed],axis=0)
        broad=average(10.2,around)
        tone=average(4.6,broad)
    tone=.67*tone+.33*broad
    # Capture an unbroken region at matched scale, away from the head
    # silhouette, scalp boundary and pinna silhouette on the back shot.
    src=read(fit.d/'scan/back.png')
    cam=camera_matrix(fit,180,len(src))
    pt=project(np.array([[0.,fit.eye_y,fit.eye_z]]),cam,len(src))[0,:2]
    px=cam[2]/100.
    ref=np.c_[side*(z*.95+.24*x),-y+9.]
    p=pt+ref*px
    lum=cv2.cvtColor(src,cv2.COLOR_RGB2GRAY).astype('f')
    mid=blur(lum,.31*px)
    hi=lum-mid
    grain=hi+.43*(mid-blur(mid,1.36*px))
    fine=np.clip(sample(grain,p,cv2.INTER_CUBIC),-22.,23.)
    power=.28+.73*ramp(-22.,13.,y)
    power*=1.-.50*ramp(7.,23.,z)
    texture=tone+(fine*power)[:,None]
    skin[uv]=rgb+(texture-rgb)*alpha[:,None]
    sy,sx=np.gradient(blur(grain,.62))
    diff=-np.c_[.24*sample(sx,p),-sample(sy,p),side*sample(sx,p)]
    detail=.0086*diff*power[:,None]
    nt=unit(np.stack([(detail*T).sum(1),(detail*B).sum(1),np.ones(len(d))],1))
    normal[uv]=unit(normal[uv]+(nt-normal[uv])*alpha[:,None])
    orm[uv[0],uv[1],0]=orm[uv][:,0]*(1.-alpha)+244.*alpha
    return np.maximum(roll,alpha*ramp(5.,9.,d))
