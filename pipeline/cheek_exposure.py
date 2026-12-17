"""Fit the rolling lower lip against paired front and oblique enamel bands.

The lower near arcade can vanish behind an overly straight lip even when
the frontal aperture is exact. The two independent variables are vertical
release and posterior roll of one continuous strip on the existing cage.
No tooth moves and no extra runtime controls are needed.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import ramp,triangles
from raster import raster
from returns import get


def bands(mask,lower,scale):
    """Visible height in mm from the incisor through the near premolars."""
    cols=np.flatnonzero(mask.sum(0)*scale>.47)
    if len(cols)<12:return
    # Exclude tiny stray labels before normalizing the aperture coordinates.
    regions=np.split(cols,np.where(np.diff(cols)*scale>1.3)[0]+1)
    cols=max(regions,key=len)
    if np.ptp(cols)*scale<19.:return
    u=np.linspace(cols[0],cols[-1],101)
    def line(m):
        return np.interp(u,np.arange(mask.shape[1]),gaussian_filter1d(
            m.sum(0).astype(float)*scale,.86/scale))
    return np.array([line(lower),line(mask)])


def support(fit,position,span):
    from lip_rings import BOOTH
    strength=np.zeros(len(position))
    # Carry the wet junction and its adjacent walls together, with a
    # progressively weaker displacement across the dry lip skin.
    row=np.array([.84,.97,1.,1.,.98,.93,.84,.68,.46,.24,.08])
    for ring in BOOTH:
        i=ring[:,12:]
        distance=abs(position[i,0])/(.5*span)
        weight=ramp(.12,.48,distance)*ramp(.96,.68,distance)
        strength[i]=row[:,None]*weight*ramp(12,13.85,np.arange(12,20))
    return strength


def fit_one(parent,shapes,arches,k,w):
    from articulation import aperture,normalised,sample_mesh
    from observations import SAMPLES
    fit=parent.fit
    name='__'+k
    if name not in shapes or w.get(name,0.)<.6:return
    study=get(fit,k,'oblique')
    if not study:return
    m=fit.studies[k]['mouth']
    if m['confidence']<.45 or m['aperture']<5. or m['aperture']>17.:return
    labels,A,B,R,_=study
    truth=bands(np.isin(labels,[3,4,5,6,7]),labels==3,abs(A[1,1]))
    region=slice(44,76)
    if truth is None or truth[0,region].mean()<.36:return
    ids,P,tri=parent.surface
    pose=normalised(fit,sample_mesh(fit,w,shapes))
    origin=(fit.dental_origin-[0,fit.eye_y,fit.eye_z])*100.
    weight=support(fit,pose-origin,m['width'])
    rate=7.
    width,height=560,296
    def project(p):
        return ((p-origin)@R.T)*[rate,-rate,1]+[258.,164.,0.]
    maps=[]
    for mesh in arches:
        p=mesh.v+sum(d*w[key] for key,d in mesh.shapes.items() if w.get(key))
        v=normalised(fit,p)
        points=project(v)
        faces=triangles(mesh.f) if mesh.f.shape[1]==4 else mesh.f
        ii,_,depth=raster(points,faces,width,height)
        if mesh.name=='Teeth':
            idx=faces[ii,0]
            near=(v[idx,0]-origin[0])*np.sign(R[2,0])>0.
            low=np.linalg.norm(mesh.shapes['jawOpen'],axis=1)[idx]>1.e-6
            exposed=low&near&(ii>=0)
        maps.append(depth)
    exposed&=maps[0]>=maps[1]
    wall=np.maximum(*maps)
    front=np.asarray(m['lips'])[2]
    segment=(abs(SAMPLES)>.22)&(abs(SAMPLES)<.77)
    def evaluate(back,drop):
        probe=pose-weight[:,None]*[0.,drop,back]
        skin=raster(project(P@probe[ids]),tri,width,height)[2]
        window=(wall>skin)|(skin<-9999.)
        # The local skin patch is open at its outer boundary. Limit to
        # the aperture by excluding all components on the image border.
        import cv2
        # A grazing far lip can touch the cheek silhouette at this angle.
        # Anchor the far extent to the fixed upper arch. No unprojected
        # background can extend the measured enamel in that direction.
        teeth=np.flatnonzero((maps[0]>skin).any(0))
        if not len(teeth):return
        for inset in (-.5,.65,1.4,2.4):
            window[:,:max(0,teeth[0]+round(inset*rate))]=False
            _,ii,st,_=cv2.connectedComponentsWithStats(window.astype('B'))
            valid=(st[:,0]>0)&(st[:,1]>0)&(st[:,0]+st[:,2]<width)&(st[:,1]+st[:,3]<height)
            if (st[:,4]*valid).max()>25.*rate**2:
                window=ii==np.argmax(st[:,4]*valid)
                break
        else:return
        seen=bands(window,exposed&window,1./rate)
        if seen is None:return
        _,actual=aperture(parent.surface,probe,m)
        deviation=float(np.mean(abs(actual[segment]-front[segment])))
        err=seen[:,region]-truth[:,region]
        tooth=float(np.mean(abs(err[0])))
        gap=float(np.mean(abs(err[1])))
        return np.array([tooth,gap,deviation])
    first=evaluate(0.,0.)
    if first is None:return
    winner,best=first,(0.,0.)
    cost=float(first@[1.,.33,.68])
    for back in (0.,.59,1.08,1.56,2.,2.44):
        for drop in (0.,.19,.39,.61,.8):
            if back==drop==0.:continue
            errors=evaluate(back,drop)
            if errors is None:continue
            if errors[0]>first[0]-.05 or errors[1]>first[1]+.27 or errors[2]>first[2]+.32:continue
            score=float(errors@[1.,.33,.68])+.015*back**2+.148*drop**2
            if score<cost-.006:
                winner,best,cost=errors,(back,drop),score
    back,drop=best
    shapes[name]-=weight[:,None]*[0.,drop,back]*.01/w[name]
    return dict(backMm=back,dropMm=drop,beforeMm=first.round(4).tolist(),afterMm=winner.round(4).tolist())


def refine(parent,shapes):
    from articulation import pose_weights
    from dentition import dentition
    fit=parent.fit
    arches=dentition(fit,{'Head':None},None,0)
    return {k:m for k in ('full','gentle','laugh') if k in fit.studies and
            (m:=fit_one(parent,shapes,arches,k,pose_weights()[k]))}

