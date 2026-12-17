"""Lateral canthus constrained by the span of the visible sclera in profile."""
import numpy as np
from base import triangles,ramp
import cv2
from raster import read,raster,sample
from virtual_camera import registration
from articulation import normalised
from scipy.ndimage import gaussian_filter1d

def guide(fit,c,side,rate=16):
    cam='west' if side=='Left' else 'east'
    path=fit.d/'scan'/(cam+'-mask.png')
    if not path.is_file():return
    record=registration(fit,'neutral',cam)
    if record is None:return
    file,R,M=record
    if not np.isfinite(M).all() or abs(np.linalg.det(M[:2]))<1e-10:return
    q=normalised(fit,np.array([c]))[0]
    px=(R@q)[:2]
    h,w=16*rate,20*rate
    y,z=np.mgrid[0:h,0:w]/float(rate)
    coords=(np.stack([z*R[0,2],8.-y],-1)+px-M[2])@np.linalg.inv(M[:2])
    mask=sample(read(path),coords)
    # Reject the lash fan extending in front of the cap and span small
    # gaps inside it. Look for an unambiguous strip next to the pupil.
    bulbar=(mask[:,:,2]>129)&(mask[:,:,0]<110)&(z<15.21)
    region=cv2.morphologyEx(bulbar.astype('B'),cv2.MORPH_CLOSE,np.ones((round(.82*rate),round(.32*rate)),'B'))
    return region>0

def project(v,f,rate=16):
    return raster(v[:,[2,1,0]]*[rate,-rate,1]+[0.,8.*rate,0.],f,20*rate,16*rate)[2]

def span(d,z=np.arange(4,15),rate=16):
    q=d[:,np.rint(z*rate).astype(int)]
    lo=8.-q.argmax(0)/rate
    hi=-8.+(1.+q[::-1].argmax(0))/rate
    obs=np.where(q.sum(0)[None,:]>2,np.array([lo,hi]),np.nan)
    return obs

Z=np.arange(3.,14.16,.5)
X=np.arange(-4.,12.11,.5)
def target(mask,rate=16):
    ref=span(mask,Z,rate)
    strong=np.where(np.isfinite(ref[0]) & (ref[0]-ref[1]>.62))[0]
    if len(strong)<9:return
    top=ref[0,strong]
    down=ref[1,strong]
    y=np.array([np.interp(Z,Z[strong],v) for v in [top,down]])
    mid=y.mean(0)
    gap=(y[0]-y[1])*ramp(Z[strong[0]]-1.6,Z[strong[0]]+.3,Z)
    gap=gaussian_filter1d(gap,.84)
    center=gaussian_filter1d(mid,1.3)
    return np.vstack([center+.5*gap,center-.5*gap])

def sample_span(visible,columns,rate):
    q=visible[:,columns]
    lo=8.-q.argmax(0)/rate
    hi=-8.+(1.+q[::-1].argmax(0))/rate
    valid=q.sum(0)>1
    if not np.any(valid):return
    mid=np.interp(columns,columns[valid],((lo+hi)*.5)[valid])
    half=np.maximum(0.,lo-hi)*.5
    return gaussian_filter1d(np.array([mid+half,mid-half]),.79,axis=1)
def view(v,f,rate,front=False):
    if front:
        return raster(v*[rate,-rate,1]+[6.*rate,8.*rate,0.],f,21*rate,16*rate)[2]
    return project(v,f,rate)
def surfaces(eye,rate=21):
    caps=[view(*eye,rate,i)for i in [False,True]]
    def evaluate(v,f):
        profile=sample_span(caps[0]>view(v,f,rate),np.rint(Z*rate).astype(int),rate)
        front=sample_span(caps[1]>view(v,f,rate,True),np.rint((X+6.)*rate).astype(int),rate)
        return profile,front
    return evaluate
def basis(v,rings,r):
    # Open and close smoothly around the angular outer rim.
    x,y,z=v.T
    where=ramp(-3.,4.,x)*ramp(r+10.,r+3.,x)*ramp(.56,7.17,z)*ramp(12.6,5.1,abs(y))
    # The annular chart has a common landmark at each end of the rim.
    angle=np.arctan2(x,z)
    angle[rings]=.31*angle[rings]+.69*np.mean(angle[rings[3:8]],axis=0)[None,:]
    layer=np.zeros(len(v))
    layer[rings]=ramp(21.,11.,np.arange(len(rings)))[:,None]
    u=np.arange(rings.shape[1])
    top=np.zeros(len(v))
    top[rings]=np.sign(26.-u)[None,:]*ramp(.3,5.,abs(26.-u))[None,:]*ramp(0,6,np.minimum(u,56-u))
    deep=np.zeros(len(v))
    deep[rings]=ramp(0.,5.,np.arange(len(rings)))[:,None]
    # The frontal and lateral tangent differ. Varying depth without
    # reducing the lining clearance allows both to be fitted together.
    weights=np.exp(-.5*((angle[:,None]-np.deg2rad([26,43,59,73]))/.248)**2)
    weights*=np.minimum(1.,1./np.maximum(.05,weights.sum(1)))[:,None]
    weights*=where[:,None]*layer[:,None]
    outward=np.c_[x,y*0,z]/np.maximum(np.hypot(x,z),1.)[:,None]
    moves=[]
    for group in [np.c_[x*0,top,x*0],np.c_[x*0,np.ones(len(x)),x*0],
                  np.c_[outward[:,2],x*0,-outward[:,0]],.52*outward,
                  np.c_[x*0,.72*top*(deep-.48),x*0]]:
        for p in weights.T:moves.append(group*p[:,None])
    return np.array(moves)

def optimise(v,tri,rings,r,eye,ref,expect=None):
    from scipy.optimize import lsq_linear
    ids,faces=np.unique(tri,return_inverse=True)
    faces=faces.reshape(-1,3)
    base=v[ids]
    moves=basis(v,rings,r)[:,ids]
    test=surfaces(eye)
    start,front=test(base,faces)
    if start is None or front is None:return
    # The masks can count eyelashes as aperture. Move toward the
    # reliable part of their extent and anchor the directly viewed lid.
    mid=ref.mean(0)
    observed=start[0]-start[1]
    pressure=np.clip(.76*(ref[0]-ref[1])-observed,-1.23,1.94)
    focal=ramp(14.1,12.2,Z)*ramp(3.4,7.6,Z)
    pressure=np.where(pressure>0,pressure*ramp(6.4,9.54,Z),pressure)
    dy=np.clip(.48*(mid-start.mean(0)),-.58,.58)*ramp(5.41,8.25,Z)
    goal=start+focal*(dy+np.array([[.5],[-.5]])*pressure)
    target=front
    if expect is not None:
        target=front+np.clip(expect-front,-.16,.16)*.46
    def loss(p):
        s,t=test(p,faces)
        # Discard a direction which loses the aperture completely.
        if s is None or t is None:return
        return np.r_[(s-goal).ravel(),(1.61*(t-target)).ravel()]
    prior=loss(base)
    # Finite differences against the measured aperture so an occluded
    # vertex receives no update from that view.
    step=.34
    def derivative(u):
        a,b=loss(base+u*step),loss(base-u*step)
        if a is None or b is None:return np.zeros_like(prior)
        return (a-b)/(2.*step)
    jac=np.array([derivative(u) for u in moves]).T
    A=np.vstack([jac,np.eye(len(moves))*.435])
    b=np.r_[-prior,np.zeros(len(moves))]
    q=lsq_linear(A,b,bounds=(-.86,.86)).x
    diff=np.einsum('i,ijk->jk',q,moves)
    change=np.zeros_like(v)
    change[ids]=diff
    def check(factor):
        s,t=test(base+factor*diff,faces)
        if s is None or t is None:return np.full(5,np.inf)
        return np.array([abs(s-goal).mean(),abs(t-front).mean(),abs(t-front).max(),abs(t-target).mean(),(s[0]-s[1]).sum()*.5])
    return change,check

def sliding_clearance(m,c,ids,side,v,delta):
    from lid_return import paths,positions
    from swept import contacts
    sc=np.r_[np.sign(c[0])*100.,100.,100.]
    weights,steps,names=paths(side)
    ix=ids[:16].ravel()
    remap=np.full(len(v),-1)
    remap[ix]=np.arange(len(ix))
    faces=remap[triangles(m.f)]
    faces=faces[(faces>=0).all(1)]
    samples=positions(v[ix],{k:d[ix]*sc for k,d in m.shapes.items() if d[ix].any()},weights)
    activity=1.-np.array([w.get('eyeBlink'+side,0.) for w in weights])
    motion=delta[ix]*activity[:,None,None]
    prev=contacts(samples,faces,steps)
    tested=steps
    for step in (1.,.79,.58,.41,.26,.15):
        # If a candidate fails an interval, the next smaller trial is
        # first evaluated there. Only skip the rest on failure.
        if len(tested)<len(steps) and contacts(samples+(1.135*step)*motion,faces,tested).any():continue
        hit=contacts(samples+(1.135*step)*motion,faces,steps)&~prev
        if not hit.any():return step
        tested=steps[hit.any(1)]
    return 0.

def refine(fit,m,c,side,rings,r):
    from anatomy import eye_geometry
    from orbital import X as sourceX
    from character_fit import value
    from scipy.spatial.transform import Rotation
    source=guide(fit,c,side)
    if source is None or (ref:=target(source)) is None:return
    g=next(g for g in eye_geometry(fit,{'EyeLeft':None,'EyeRight':None},0) if g.name=='Eye'+side)
    sign=np.sign(c[0])
    sc=np.r_[sign*100.,100.,100.]
    v=(m.v-c)*sc
    t=triangles(m.f)
    f=t[np.all(abs(v[t])<[34.,31.,38.],axis=(1,2))]
    yaw,pitch=np.radians(value(fit,'eyes.focus',[0.,np.degrees(.016)]))
    R=Rotation.from_euler('XYZ',[-pitch,yaw-.022*sign,0.]).as_matrix()
    globe=(((g.v-c)@R.T)*sc,g.f)
    front=np.array([np.interp(X,sourceX,x)for x in fit.eyeTraces['neutral',side][0]])
    proposal=optimise(v,f,rings,r,globe,ref,front)
    if proposal is None:return
    delta,check=proposal
    before=check(0.)
    best=0.
    for scale in [1.,.82,.64,.48,.32,.16]:
        trial=check(scale)
        if trial[0]>.94*before[0] or trial[1]>.076 or trial[2]>.37 or trial[3]-before[3]>.037:continue
        best=scale
        break
    if best:
        best*=gaze_limit(fit,m,c,side,f,sc,v,best*delta)
    if best:best*=sliding_clearance(m,c,rings,side,v,best*delta)
    after=check(best) if best else before
    if after[0]>before[0]-.008:best=0.;after=before
    m.v+=best*delta/sc
    m.shapes['eyeBlink'+side]-=best*delta/sc
    columns=('profileTargetMaeMm','frontChangeMaeMm','frontMaxChangeMm','frontTargetMaeMm','areaMm2')
    def describe(row):return dict(zip(columns,row.round(3).tolist()))
    return dict(fitted=round(float(best),3),start=describe(before),end=describe(after))

def gaze_limit(fit,mesh,c,side,t,sc,v,delta):
    """Keep side views safe with a rotated cornea on every tessellation."""
    from distance import topology,transition
    from orbital_balance import exposure_limit
    ids,faces=np.unique(t,return_inverse=True)
    faces=faces.reshape(-1,3)
    *_,refine,split=topology(mesh)
    keep,lower=transition(mesh.f,refine,split)
    local=np.full(len(mesh.v),-1)
    local[ids]=np.arange(len(ids))
    coarse=local[keep[lower]]
    coarse=coarse[(coarse>=0).all(1)]
    samples=[]
    for direction in ('Down','Up','Out','In'):
        key='eyeLook'+direction+side
        if key not in mesh.shapes:continue
        for frac in [0.,.25,.48]:
            w={key:1.,'eyeBlink'+side:frac}
            pose=v[ids]+sum(mesh.shapes[k][ids]*sc*a for k,a in w.items())
            samples.append((pose,1.-frac,w))
    scale=1.
    for angle in [48.,74.]:
        scale*=exposure_limit(fit,side,c,samples,faces,delta[ids]*scale,0.,coarse,angle)
        if scale==0.:break
    return scale

