"""Recover lower-lid and cheek curvature under compression.

Compare a strip of tissue in the registered camera between two endpoints
whose positions the rig already determines. Remove the chord from every
profile. The unknown depth offset of an expression portrait consequently
cannot shift a globe, lid margin or the outer cheek as a rigid unit.
"""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import unit,ramp,normals
from raster import read,sample
from multifit import depth_scale,depth_axis
from expression_fields import image_normal
from palpebral import chart


def residual(height,phase):
    return height-(height[:1]+(height[-1:]-height[:1])*phase)


def curvature(p,field,xy,dep,gain,depth_trust):
    uv=xy(p)
    ray=sample(field,uv)
    segment=np.diff(p[:,:,:2],axis=0)
    distance=np.linalg.norm(segment,axis=-1)
    arc=np.cumsum(np.r_[np.zeros_like(distance[:1]),distance],0)
    phase=arc/np.maximum(.05,arc[-1])
    # Integrate both gradients. Quads fan away from the lid centre, so a
    # vertical integral alone would wrongly flatten the sides of the eye.
    avg=unit(ray[1:]+ray[:-1])
    dz=-(avg[:,:,:2]*segment).sum(2)/np.maximum(.42,avg[:,:,2])
    z=np.r_[np.zeros_like(dz[:1]),np.cumsum(dz,0)]
    profile=residual(z,phase)
    confidence=ramp(.26,.65,np.percentile(ray[:,:,2],23,axis=0))
    if dep is not None and depth_trust>.01:
        depth=sample(dep,uv)*gain
        observed=residual(depth,phase)
        weight=.34*depth_trust/(1.+((profile-observed)/1.07)**2)
        profile+=weight*(observed-profile)
        confidence*=.72+.28/(1.+np.median(abs(profile-observed),axis=0)**2)
    base=residual(p[:,:,2],phase)
    correction=profile-base
    # Keep the second derivative of the contact roll gentle at either end.
    ease=ramp(0.,.26,phase)*ramp(1.,.72,phase)
    correction=gaussian_filter1d(correction,1.14,axis=0)
    correction=gaussian_filter1d(correction,1.55,axis=1)
    return correction*ease*confidence,base,profile


def smooth_support(fit,mesh):
    """Spread cheek lift outside the narrow rings that maintain eye contact."""
    from conform import neighbor
    W=neighbor(len(mesh.v),mesh.f)
    base=(mesh.v-[0.,fit.eye_y,fit.eye_z])*100.
    x,y,z=base.T
    x=abs(x)
    gate=ramp(-6.3,-13.6,y)*ramp(-30.,-20.,y)*ramp(-31.,-10.,z)
    gate*=ramp(11.9,21.7,x)*ramp(57.,46.,x)
    # Smooth the actual deformation rather than the neutral cheek surface.
    # Ring spacing decreases rapidly inside the lower eyelid. A distance
    # weighting stops this change of resolution becoming a sharp shelf.
    a,b=W.nonzero()
    length=np.linalg.norm(base[a]-base[b],axis=1)
    import scipy.sparse as sp
    A=sp.csr_matrix((1./np.maximum(.45,length),(a,b)),W.shape)
    A=sp.diags(1./np.maximum(1.e-5,np.asarray(A.sum(1)).ravel()))@A
    for key,delta in mesh.shapes.items():
        if not np.any(abs(delta[gate>.02])>1.e-5):continue
        if key.startswith(('eye','__seal','__lid','brow','jaw','nose')):continue
        for _ in range(12):
            delta+=gate[:,None]*(A@delta-delta)*[.43,.58,.58]


def fit_volume(fit,mesh):
    from articulation import pose_weights
    bank=pose_weights()
    smooth_support(fit,mesh)
    eyes=[]
    for center,radius,ring in fit.eyes:
        grid=chart(mesh,ring,center,0)
        if len(grid)<21:return
        # The margin itself and first rows of the eyelid are protected.
        ids=grid[6:23,-np.arange(31)]
        eyes.append((ids,center))
    origin=[0,fit.eye_y,fit.eye_z]
    report={}
    for key in ('neutral','gentle','full','laugh','stretch','compress'):
        pose=fit.studies.get(key)
        if pose is None:continue
        channel='__lid_'+key
        if key not in ('neutral','compress') and channel not in mesh.shapes:continue
        folder=fit.d/'performance'
        normal=folder/(key+'-normal.png')
        depth=folder/(key+'-depth.png')
        if not normal.exists():normal=fit.d/('normal.png' if key=='neutral' else key+'-normal.png')
        if key=='neutral':depth=fit.d/'depth.png'
        if not normal.exists():continue
        weights=bank[key]
        shape=mesh.v+sum(d*weights[k] for k,d in mesh.shapes.items() if k in weights)
        p=(shape-origin)*100.
        contact={}
        if key=='compress':
            from closure import pressure_arc
            contact=pressure_arc(fit,mesh,key,p,read(fit.d/pose['source']))
            shape=mesh.v+sum(d*weights[k] for k,d in mesh.shapes.items() if k in weights)
            p=(shape-origin)*100.
        M=np.array(pose['matrix'])
        inverse=np.linalg.inv(M[:2])
        field=image_normal(normal,736)
        def xy(points):return (points[...,:2]-M[2])@inverse*(736/2048)
        # Re-estimate sign and scale for this photograph. An inconsistent
        # view contributes less and an uninformative depth contributes zero.
        n=normals(p,mesh.f)
        u,v,w=p.T
        use=(abs(v)<58)&(abs(u)<58)&(w>-25.)&(n[:,2]>.53)
        if use.sum()<200:continue
        image=xy(p[use])
        obs=sample(field,image)
        def similarity(signs):return np.median(((obs*signs)*n[use]).sum(1))
        signs=max([(1,1,1),(-1,1,1),(1,-1,1),(-1,-1,1)],key=similarity)
        if similarity(signs)<similarity((1,1,1))+.02:signs=(1,1,1)
        field*=np.float32(signs)
        trust=ramp(.63,.924,similarity(signs))
        dep=None
        gain=confidence=0.
        if depth.exists():
            dep=depth_axis(cv2.resize(read(depth),(736,736),interpolation=cv2.INTER_AREA))
            dep=cv2.GaussianBlur(dep,(0,0),2.3)
            gain,_,confidence=depth_scale(sample(dep,image),p[use,2])
        report[key]=dict(normalTrust=float(trust),depthTrust=float(confidence),normalSign=signs)
        for ids,center in eyes:
            side='Left' if center[0]>0 else 'Right'
            if key=='compress':
                channel='__squeeze'+side
                if channel not in mesh.shapes:continue
            current=p[ids]
            dz,old,new=curvature(current,field,xy,dep,gain,confidence)
            # Do not let an occluded inner corner or a strong highlight push
            # the rim away from the globe. Constrain the central span only.
            local=(current[:,:,0]-center[0]*100)*np.sign(center[0])
            mask=ramp(-16.,-8.,local)*ramp(17.,8.,local)
            cap=1.36 if key=='neutral' else 1.91
            dz=np.clip(dz*.675,-.53,cap)*mask*trust
            # Suppress a thin ridge at the transition onto the cheek.
            dz=gaussian_filter1d(dz,1.53,axis=0,mode='constant')
            dz*=ramp(-.25,2.,np.arange(len(ids))[:,None])*ramp(len(ids)-.38,len(ids)-4.,np.arange(len(ids))[:,None])
            if key=='compress':
                from lid_envelope import limit_volume
                dz,bound=limit_volume(mesh,center,side,ids,channel,dz)
                if bound:report[key].setdefault('clearance',{})[side]=bound
            if key=='neutral':mesh.v[ids,2]+=dz*.01
            else:mesh.shapes[channel][ids,2]+=dz*.01
            report[key][side]=dict(peakMm=round(float(np.max(abs(dz))),4),
                beforeMm=round(float(np.mean(old[6:13,10:21])),4),
                targetMm=round(float(np.mean(new[6:13,10:21])),4),
                changeMm=round(float(np.mean(dz[6:13,10:21])),4))
            if side in contact:report[key][side]['contact']=contact[side]
    import json
    fit.cache.mkdir(parents=True,exist_ok=True)
    (fit.cache/'eyelid-volume.json').write_text(json.dumps(report,indent=2))
    fit.lid_volume=report
