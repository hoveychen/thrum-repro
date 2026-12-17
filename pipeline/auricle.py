"""Calibrate the pinna's free rim from the two profile fields.

A silhouette of the whole subject does not constrain the outline of an
ear that appears inside the silhouette. Follow the depth discontinuity
independently in each profile. Units are projected model millimetres.
"""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import unit,ramp,triangles,catmull,subset
from conform import EAR_EDGE,mirror,islands
from cameras import ANGLES,camera_matrix,project
from raster import read,raster,sample
from canthus import path

def cage(fit):
    f,ft,tag=islands()
    ids,_,q,_=subset(f,ft,tag==0)
    M,faces=catmull(len(ids),q)[:2]
    return M@fit.v[ids],triangles(faces)


def sector(fit,key):
    sign=1 if key=='west' else -1
    cam=camera_matrix(fit,ANGLES[key])
    px=cam[2]/100.
    ids=np.asarray(EAR_EDGE)
    if sign<0:ids=mirror()[ids]
    outline=project(fit.v[ids],cam)[:,:2]
    center=np.array([np.max(outline[:,0]*sign)*sign-sign*15.*px,
                     np.mean(outline[[0,-1],1])])
    # The long axis inclines from the helix toward the jaw.
    t=np.linspace(-2.01,2.14,161)
    arc=np.stack([15.7*np.cos(t)-5.8*np.sin(t),25.7*np.sin(t)],1)*[sign,1.]
    return cam,center,arc,px


def contour(depth,normal,center,arc,px):
    """Trace a continuous outer margin through a polar search band."""
    direction=unit(arc)
    offsets=np.linspace(-12.,15.,109)
    radii=np.linalg.norm(arc,axis=1)
    xy=center+(arc[:,None,:]+offsets[None,:,None]*direction[:,None,:])*px
    z=sample(depth,xy)
    z=gaussian_filter1d(z,1.8,axis=0)
    def edge(s):
        return -gaussian_filter1d(z,s,axis=1,order=1,mode='nearest')*s
    jump=edge(2.6)+.76*edge(7.7)
    a=np.percentile(np.max(jump,axis=1),70)
    support=np.clip(jump/max(.0001,a),0.,1.4)
    if normal is not None:
        n=sample(normal,xy)
        # R and G are both inverted in pixel coordinates.
        roll=(-n[:,:,:2]*direction[:,None,:]).sum(2)
        bend=np.abs(gaussian_filter1d(n[:,:,2],2.7,order=1,axis=1))*3.
        support+=.45*np.maximum(0.,roll)+.43*np.minimum(1.,bend)
    # A weak prior controls the ambiguous root, including the gradual
    # transition to skin above the canal. Reject impossible short radii.
    prior=.0038*offsets**2
    score=support-prior[None,:]-2.*ramp(9.,5.,radii[:,None]+offsets)
    index=path(score,offsets*.58)
    radius=radii+gaussian_filter1d(offsets[index],2.35)
    strength=support[np.arange(len(arc)),index]
    return center+px*radius[:,None]*direction,strength


def measure(fit,key,vertices,faces,frame=None):
    from multifit import depth_axis
    cam,center,arc,px=frame if frame is not None else sector(fit,key)
    folder=fit.d/'scan'
    if not (folder/(key+'-depth.png')).is_file():return
    x,y=np.floor(center-51*px).astype(int).clip(0,2047)
    end=np.ceil(center+51*px).astype(int).clip(0,2048)
    width,height=end-[x,y]
    if min(width,height)<65*px:return
    loc=center-[x,y]
    crop=np.s_[y:end[1],x:end[0]]
    dep=depth_axis(read(folder/(key+'-depth.png'))[crop])
    normal=read(folder/(key+'-normal.png'))[crop].astype('f')/127.5-1
    target,wt=contour(dep,normal,loc,arc,px)
    coords=project(vertices,cam)-[x,y,0.]
    _,_,depth=raster(coords,faces,width,height)
    raw,wr=contour(depth,None,loc,arc,px)
    conf=ramp(.21,.76,wt)*ramp(.044,.54,wr)
    return dict(raw=raw+[x,y],target=target+[x,y],center=center,arc=arc,px=px,weights=conf)


def envelope(fit,v,t,sign,*,extended=False):
    """Measure width and the two ends of the ear in the front captures."""
    from skincam import silhouette
    cam=camera_matrix(fit,0)
    s=fit.d/'scan'
    proj=project(v,cam)
    pivot=project(np.array([[0,fit.eye_y,fit.eye_z]]),cam)[0,:2]
    grid=np.arange(-30.,80.,.25) if extended else np.arange(-25.,65.,.25)
    def span(mask,center,px):
        row=np.rint(grid*px+center[1]).astype(int).clip(0,mask.shape[0]-1)
        first=mask[row,::-sign].argmax(axis=1)
        w=((mask.shape[1]-1 if sign>0 else 0)-sign*first-center[0])*sign/px
        return gaussian_filter1d(w,1.76)
    current=span(raster(proj,t,2048)[0]>=0,pivot,cam[2]/100.)
    mask=s/'face-mask.png'
    guide=span(silhouette(read(s/'face.png'),read(mask) if mask.is_file() else None),pivot,cam[2]/100.)
    portrait=span(silhouette(read(fit.d/'front.png'),read(fit.d/'mask.png')),fit.center,fit.scale/100.)
    def ends(x):
        d=gaussian_filter1d(x,5.1,order=1)/.25
        hi=np.argmax(np.where((grid>-21)&(grid<(17 if extended else 8)),d,-100))
        lo=np.argmax(np.where((grid>24)&(grid<(74 if extended else 63)),-d,-100))
        power=ramp(.45,1.62,np.array([d[hi],-d[lo]]))
        if extended:
            # A clipped maximum is not a measured attachment.
            power*=np.array([grid[hi]>-20.5 and grid[hi]<16.5,24.5<grid[lo]<73.5])
        return np.array([grid[hi],grid[lo]]),power
    initial,seen=ends(current)
    a,qa=ends(guide)
    b,qb=ends(portrait)
    weights=.4*qa+.6*qb
    shift=seen*(.4*qa*(a-initial)+.6*qb*(b-initial))/np.maximum(.3,weights)
    return dict(extent=initial,guide=a,photo=b,offset=shift,trust=seen*weights,
                both=np.minimum.reduce([qa,qb,seen]),
                grid=grid,old=current,goal=.4*guide+.6*portrait,widths=(guide,portrait))


def parameters(fit,m,v,t,key):
    sign=1 if key=='west' else -1
    cam,center,arc,px=sector(fit,key)
    src,goal=[(m[k]-center)*[sign,1]/px for k in ('raw','target')]
    conf=m['weights']
    edge=envelope(fit,v,t,sign)
    def spread(k):
        return np.array([np.percentile(k[:,1],2),np.percentile(k[:,1],98)])
    profile=spread(goal)-spread(src)
    # Both profiles and the frontal outline constrain the height. Do not
    # expand a lobe from a unilateral, low-confidence depth discontinuity.
    support=ramp(.45,.87,conf.mean())
    direct=np.clip(edge['offset'],[-8.,-13.],[8.,15.])
    agree=ramp(12.,3.,abs(profile-direct))
    weight=.44*support*agree
    dy=weight*profile+(1.-weight)*direct*edge['trust']
    # Preserve the width of the front silhouette after vertical transport.
    # Measure away from the attachments, where the outline flips to skull.
    ys=edge['grid']
    bounds=edge['extent']
    after=ys+np.interp(ys,bounds,dy)
    delta=np.interp(after,ys,edge['goal'])-edge['old']
    use=(ys>bounds[0]+5)&(ys<bounds[1]-4)
    if not use.any():return
    centres=np.linspace(bounds[0]+6,bounds[1]-5,6)
    widths=np.clip([np.median(delta[use&(abs(ys-y)<7)]) for y in centres],-4.,4.)
    # Smooth corrections through the rim instead of fitting isolated
    # creases of the concha to the wrong side of an edge.
    rise=np.interp(src[:,1],spread(src),dy)
    ray=unit(src)
    x=src[:,0]
    basis=np.c_[np.ones(len(src)),x/16.,src[:,1]/25.]
    design=ray[:,:1]*basis
    residual=((goal-src)*ray).sum(1)-rise*ray[:,1]
    normal=design.T*conf
    values=np.linalg.solve(normal@design+np.diag([17.,8.,38.]),normal@residual)
    values=np.clip(values*support,[-3.,-4.,-3.],[3.,5.,3.])
    return dict(y=bounds,move=dy,dx=widths,ys=centres,dz=values,sign=sign,center=center,
                profile=profile,guide=edge['guide'],photo=edge['photo'],trust=conf.mean())


def warp(fit,v,key,row):
    sign=row['sign']
    cam=camera_matrix(fit,ANGLES[key])
    px=cam[2]/100.
    xyz=v.copy()
    u,b=((project(v,cam)[:,:2]-row['center'])*[sign,1]/px).T
    h=(fit.eye_y-v[:,1])*100.
    x=sign*v[:,0]*100.
    # A shared smooth map in the sagittal plane moves the inner wall
    # and the outer rim together. It has no sharp seam at the root.
    distance=np.hypot((u+.15*b)/24.,b/31.)
    gate=ramp(2.36,1.03,distance)*ramp(31.,57.,x)
    gate*=ramp(45.,26.,abs(u))
    low,high=row['y']
    dy=np.interp(h,[low,high],row['move'])
    a,c,d=row['dz']
    dz=np.clip(a+c*u/16.+d*b/25.,-7.5,7.5)
    dx=np.interp(h,row['ys'],row['dx'])
    xyz[:,2]-=gate*dz*.01
    xyz[:,1]-=gate*dy*.01
    xyz[:,0]+=sign*gate*ramp(55.,71.,x)*dx*.01
    return xyz


def fit_ears(fit):
    """Retain a profile adjustment only if its reprojected rim improves.

    Use the original structure when a capture is incomplete, inconsistent
    or weak. A large change near the lobe must be supported by the front
    span. Do not let a change to the free rim redefine the jaw hinge.
    """
    base=fit.v.copy()
    sites,t=cage(fit)
    result={}
    for key in ('west','east'):
        frame=sector(fit,key)
        measurement=measure(fit,key,sites,t,frame)
        if measurement is None and not (fit.d/'scan'/(key+'-depth.png')).is_file():
            from pinna_span import fit_span
            result[key]=fit_span(fit,sites,t,key,frame)
            continue
        if not measurement or np.mean(measurement['weights'])<.49:
            result[key]=dict(accepted=False,reason='Weak depth boundary')
            continue
        row=parameters(fit,measurement,sites,t,key)
        if row is None:
            result[key]=dict(accepted=False,reason='Missing frontal extent')
            continue
        before=fit.v.copy()
        proposed=warp(fit,fit.v,key,row)
        w=measurement['weights']
        def score(trace):
            d=np.linalg.norm(trace-measurement['target'],axis=1)/measurement['px']
            return float(np.average(d,weights=w))
        initial=score(measurement['raw'])
        # Bound local stretch in three dimensions. In particular do not
        # collapse the short faces behind the lower rim as it drops.
        faces=islands()[0]
        a=faces.ravel()
        b=np.roll(faces,1,1).ravel()
        ref=np.linalg.norm(before[a]-before[b],axis=1)
        use=ref>.00025
        alpha=1.
        while alpha>.1:
            candidate=before+(proposed-before)*alpha
            length=np.linalg.norm(candidate[a]-candidate[b],axis=1)
            ratio=length[use]/ref[use]
            if ratio.min()>.44 and ratio.max()<1.84:break
            alpha*=.75
        fit.v[:]=candidate
        # Reuse the original rays. Recentring on the new helix would
        # compare points at different angles and invalidate the residual.
        changed=measure(fit,key,*cage(fit),frame=frame)['raw']
        final=score(changed)
        accept=final<initial-.08 and alpha>.1
        if not accept:fit.v[:]=before
        result[key]=dict(accepted=bool(accept),beforeMm=initial,afterMm=final if accept else initial,
                         amount=alpha if accept else 0.,widthMm=row['dx'],guideMm=row['guide'],
                         frontMm=row['photo'],priorMm=row['y'],verticalMm=row['move'],
                         profileMm=row['profile'],support=row['trust'])
    result['maxMm']=float(np.max(np.linalg.norm(fit.v-base,axis=1))*100.)
    return result


def ear_extent(fit):
    """Freeze surface distances on the skull before the free rim moves."""
    from pinna_material import distance
    ids,faces,left=distance(fit,1)
    right=distance(fit,-1)[2]
    return ids,faces,np.minimum(left,right)


def stable(before,after,tri):
    """Bound stretch and oriented area on the changed part of a surface."""
    if not len(tri):return True
    def cross(p):
        a,b,c=p[tri].transpose(1,0,2)
        return np.cross(b-a,c-a)
    n,m=cross(before),cross(after)
    area=(n*m).sum(1)/np.maximum(1.e-14,(n*n).sum(1))
    i,j=tri.ravel(),np.roll(tri,1,1).ravel()
    length=np.linalg.norm(before[i]-before[j],axis=1)
    ratio=np.linalg.norm(after[i]-after[j],axis=1)/np.maximum(.00001,length)
    return bool(area.min()>.445 and ratio.min()>.58 and ratio.max()<1.76)


def contain(fit,extent,ear_shift):
    """Release skull and neck tissue affected by the initial ear warp.

    The sagittal projection can include the back of the jaw at the same
    height as the lobe. Keep the ear fitting frame through the subsequent
    outline and relief passes. Then fade only the original displacement
    with intrinsic distance from the helix, preserving all later changes.
    """
    ids,faces,distance=extent
    correction=-ear_shift[ids]*ramp(3.,45.,distance)[:,None]
    peak=float(np.max(np.linalg.norm(correction,axis=1))*100.)
    if peak<.00001:return dict(fraction=0.,peakMm=0.)
    coarse=triangles(faces)
    S,quads=catmull(len(ids),faces)
    fine=triangles(quads)
    base=fit.v[ids]
    def affected(t,shift):
        moving=np.linalg.norm(shift,axis=1)>1.e-10
        return t[moving[t].any(1)]
    coarse=affected(coarse,correction)
    fine=affected(fine,S@correction)
    alpha=1.
    while alpha>.1:
        target=base+alpha*correction
        if stable(base,target,coarse) and stable(S@base,S@target,fine):
            fit.v[ids]=target
            return dict(fraction=alpha,peakMm=alpha*peak)
        alpha*=.75
    return dict(fraction=0.,peakMm=0.)
