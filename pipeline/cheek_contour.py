"""Recover the turning plane of the cheek during an expressive smile.

A frontal aperture leaves cheek depth underdetermined. Sample the far
silhouette of the registered oblique, then solve for a smooth advance of
the lateral cheek at the Catmull-Clark surface. The projected nose, dental
arch and frontal lip edge are held fixed. All quantities are model mm.
"""
from functools import lru_cache
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
import cv2
from scipy.ndimage import gaussian_filter1d,median_filter
from scipy.optimize import least_squares
from base import ramp
from virtual_camera import registration
from raster import read


def trace(image,matrix,levels):
    """First stable foreground edge from a locally measured backdrop."""
    span=np.arange(-63.,3.,.18)
    if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix[:2]))<1.e-10:return
    px=(np.stack(np.meshgrid(span,levels),axis=-1)-matrix[2])@np.linalg.inv(matrix[:2])
    if not (np.all(px>=0) and np.all(px<np.array(image.shape[1::-1])-1)):return
    sample=cv2.remap(image,px.astype('f'),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype('f')
    backdrop=np.median(sample[:,:33],axis=1,keepdims=True)
    dist=np.linalg.norm(sample-backdrop,axis=2)
    noise=np.percentile(dist[:,:33],85,axis=1)
    foreground=(dist>np.maximum(25.,4.*noise[:,None]))
    label=cv2.morphologyEx(foreground.astype('B'),cv2.MORPH_OPEN,np.ones((1,10),'B'))
    edge=-span[label.argmax(1)]
    center=median_filter(edge,size=5)
    valid=(noise<18.)&(edge>5.)&(edge<51.)&(abs(edge-center)<2.7)&(label.mean(1)>.14)
    if valid.sum()<len(levels)*.81:return
    edge=np.interp(levels,levels[valid],edge[valid])
    if np.max(abs(np.diff(edge)))>3.7:return
    return gaussian_filter1d(edge,.82),valid


def observation(fit,key,levels):
    if key!='neutral' and fit.studies[key].get('obliqueMm',1.e3)>4.4:return
    cal=registration(fit,key,'oblique')
    if cal is None:return
    photo,R,matrix=cal
    if not photo.is_file():return
    detected=trace(read(photo),matrix,levels)
    if detected is None:return
    return (*detected,R[0])


def origins(fit):
    line=np.array(fit.studies['neutral']['mouth']['lips'])
    return float(np.mean(line[1:3,18:23]))


@lru_cache(maxsize=1)
def smoothing(n):
    from conform import islands,neighbor
    from lip_rings import BOOTH
    f,_,tag=islands()
    L=sparse.eye(n)-neighbor(n,f[tag==0])
    lock=np.zeros(n)
    for band in BOOTH:
        lock[band[:3]]=10.
        lock[band[3]]=1.5
    return splu((sparse.diags(1+lock)+5.5*L.T@L).tocsc())


def kernel(v,p,home):
    from lip_rings import BOOTH
    x,y,z=p.T
    x0,y0,z0=v.T
    distance=abs(x0)-abs(v[7192,0])
    w=ramp(-3.2,9.7,distance)*ramp(60.,42.,abs(x0))*ramp(-41.,-17.,z0)
    w*=ramp(-50.,-31.,z)
    for band in BOOTH:
        for i,row in enumerate(band):
            w[row]*=ramp(1.7,7.8,i)
    rel=y-home
    knots=np.arange(-17,35,7)
    weights=np.exp(-.5*((rel[:,None]-knots)/6.7)**2)
    basis=w[:,None]*weights/np.maximum(weights.sum(1,keepdims=True),2.35)
    result=np.maximum(0.,smoothing(len(p)).solve(basis))
    gate=ramp(-51.,-33.,z0)*ramp(66.,52.,abs(x0))*ramp(46.,30.,abs(rel))
    for band in BOOTH:
        gate[band[:3]]=0.
    return result*gate[:,None]


def direction_fn(p):
    x,y,z=p.T
    return np.c_[.41*np.sign(x)*ramp(55.,42.,abs(x)),np.zeros(len(x)),np.full(len(x),.87)]


def arch_limit(fit,teeth,levels,R,width,bilateral=False):
    """Reserve support around the lateral incisor of the far upper arch."""
    from articulation import normalised
    p=normalised(fit,teeth.v)
    upper=np.linalg.norm(teeth.shapes['jawOpen'],axis=1)<1.e-6
    extent=-p[upper]@R
    if bilateral:extent=abs(p[upper,0])*R[0]-p[upper,2]*R[2]
    reach=extent.max()
    cy=p[upper,1][extent>reach-.72].mean()
    return reach+width-.052*(levels-cy)**2


def reserve(fit,key,teeth,levels,R,target):
    # The frontal line can fit while a lateral incisor is left hanging
    # outside the far cheek. Measure the support around exposed crowns.
    from returns import get
    obs=get(fit,key,'oblique')
    if not obs:return
    labels,A,B,_,_=obs
    yy,xx=np.where(labels==7)
    if len(xx)<50:return
    u,v=(np.c_[xx,yy]@A+B).T
    exposed=np.percentile(-u,99.)
    y=np.median(v[-u>exposed-2.])
    margin=np.interp(y,levels,target)-exposed
    if margin<.7 or margin>21.:return
    width=np.clip(.77*margin,3.55,5.3)
    return arch_limit(fit,teeth,levels,R,width,bilateral=True),round(float(margin),2)


def scanlines(surface,p,levels,direction,d,movement=None):
    ids,S,tri=surface
    edge=np.unique(np.sort(np.stack((tri,np.roll(tri,1,1)),axis=2).reshape(-1,2),axis=1),axis=0)
    v=S@p[ids]
    direction3=direction_fn(p) if movement is None else movement
    dx=S@(d[ids]*((-direction3[ids]@direction)[:,None]))
    a,b=edge.T
    lo,hi=np.minimum(v[a,1],v[b,1]),np.maximum(v[a,1],v[b,1])
    use=(lo<levels[-1])&(hi>levels[0])
    a,b,lo,hi=a[use],b[use],lo[use],hi[use]
    idx,lines=np.nonzero((lo[:,None]<=levels)&(levels<hi[:,None]))
    a,b=a[idx],b[idx]
    t=((levels[lines]-v[a,1])/(v[b,1]-v[a,1]))[:,None]
    xyz=v[a]*(1-t)+v[b]*t
    forward=dx[a]*(1-t)+dx[b]*t
    width=-xyz@direction
    def edge_at(control):
        outer=np.full(len(levels),-np.inf)
        np.maximum.at(outer,lines,width+forward@control)
        return outer
    if movement is None:return edge_at
    active=np.full(len(levels),-np.inf)
    np.maximum.at(active,lines,width)
    side=np.zeros(len(levels))
    np.maximum.at(side,lines,abs(xyz[:,0])*(width==active[lines]))
    return edge_at,side


def unobserved(fit,teeth,levels,s,rest,v,home):
    """Without a lateral smile study advance only under-supported tissue.

    Check both projections of the individual's dental arch. The lower
    bound of the measured support range is a soft constraint, never an
    observation. A single smooth bilateral correction preserves asymmetry.
    """
    from capture_set import BASE_ANGLES
    a=np.deg2rad(BASE_ANGLES['obliqueLeft'])
    basis=kernel(rest,v,home)
    zero=np.zeros(basis.shape[1])
    margins=[]
    for sign in (-1,1):
        R=np.array([sign*np.cos(a),0.,-np.sin(a)])
        edge=scanlines(s,v,levels,R,basis)
        floor=arch_limit(fit,teeth,levels,R,3.55)
        margins.append(lambda q,edge=edge,floor=floor:edge(q)-floor)
    def deficit(q):
        return np.maximum(0.,-np.minimum(*(margin(q) for margin in margins)))
    need=deficit(zero)
    if not np.all(np.isfinite(need)) or need.max()<.3:return
    def objective(q):
        return np.r_[deficit(q),.22*q,.37*np.diff(q),.61*np.diff(q,n=2)]
    start=np.full_like(zero,min(4.,need.max()*1.5))
    control=least_squares(objective,start,bounds=(0.,6.),max_nfev=19).x
    after=deficit(control)
    if after.max()>=need.max()-.1:return
    change=basis@control
    return change,dict(estimate='bilateral arch',advanceMm=round(float(change.max()),3),
                       deficitMm=[round(float(x.max()),3) for x in (need,after)])


def refine(fit,shapes,teeth=None):
    from articulation import pose_weights,normalised,sample_mesh,build_surface
    home=origins(fit)
    levels=home+np.arange(-19,34,dtype=float)
    s=build_surface(fit)
    if teeth is None:
        from dentition import dentition
        teeth=dentition(fit,{'Head':None},None,0)[0]
    rest=normalised(fit,fit.v)
    notes={}
    solved={}
    coefficients=pose_weights()
    if fit.identity.get('captureMode')=='compact':
        for k in ('full','laugh','stretch','gentle','jaw'):
            name='__'+k
            w=coefficients[k]
            if k not in fit.studies or name not in shapes or w.get(name,0.)<.6:continue
            v=normalised(fit,sample_mesh(fit,w,shapes))
            solution=unobserved(fit,teeth,levels,s,rest,v,home)
            if solution is None:continue
            change,notes[k]=solution
            shapes[name][s[0]]+=direction_fn(v[s[0]])*change[s[0],None]*.01/w[name]
        return notes
    bias=None
    for k in ('neutral','closedSmile','gentle','full','laugh','jaw'):
        if k not in fit.studies:continue
        obs=observation(fit,k,levels)
        if obs is None:continue
        target,valid,R=obs
        w=coefficients[k]
        v=normalised(fit,sample_mesh(fit,w,shapes))
        basis=kernel(rest,v,home)
        edge=scanlines(s,v,levels,R,basis)
        zero=np.zeros(basis.shape[1])
        before=edge(zero)
        if not np.all(np.isfinite(before)):continue
        if k=='neutral':
            bias=gaussian_filter1d(target-before,2.4).clip(-2.,2.)
            continue
        if bias is None:continue
        name='__'+k
        if name not in shapes or w.get(name,0.)<.6:continue
        q=levels-home
        weights=(.48+.52*np.exp(-((q-2.)/11.)**2))*valid
        weights*=ramp(-20.,-13.,q)*ramp(34.,24.,q)
        desired=target-.46*bias
        guard=reserve(fit,k,teeth,levels,R,target)
        if guard is not None:desired=np.maximum(desired,guard[0])
        need=np.average(np.clip(desired-before,-.1,10.),weights=weights)
        if need<.46 and np.max(desired-before)<2.95:continue
        def residual(p):
            return np.r_[(edge(p)-desired)*weights,
                          .30*p,.44*np.diff(p),.82*np.diff(p,n=2)]
        control=least_squares(residual,np.full_like(zero,np.clip(need*1.52,0.,8.)),
                       bounds=(0,12.),max_nfev=19).x
        change=basis@control
        after=edge(control)
        def error(test):
            return np.average(abs(target-test),weights=weights)
        if error(after)>error(before)-.15 and (guard is None or np.max(guard[0]-before)<1.9):continue
        shapes[name][s[0]]+=direction_fn(v[s[0]])*change[s[0],None]*.01/w[name]
        solved[k]=control
        notes[k]=dict(advanceMm=round(float(change.max()),3),startMm=round(float(error(before)),3),
                      endMm=round(float(error(after)),3),guardMm=guard[1] if guard else None,controlsMm=control.round(3).tolist())
    for k,src in (('stretch','laugh'),):
        name='__'+k
        if k not in fit.studies or src not in solved or name not in shapes:continue
        w=coefficients[k]
        v=normalised(fit,sample_mesh(fit,w,shapes))
        change=kernel(rest,v,home)@solved[src]
        shapes[name][s[0]]+=direction_fn(v[s[0]])*change[s[0],None]*.01/w[name]
        notes[k]=dict(transferredFrom=src)
    return notes

def cheek_support(rest,pose):
    """Vertical modes for the pad between the outer lip and lower eyelid."""
    from lip_rings import BOOTH
    x,y,z=pose.T
    x0,y0,z0=rest.T
    w=ramp(21.,39.,abs(x))*ramp(69.,55.,abs(x))*ramp(-36.,-11.,z)
    h=ramp(-62.,-48.,y)*ramp(-6.,-18.,y)*ramp(-6.,-21.,y0)
    field=w*h*ramp(18.,32.,abs(x0))
    knots=np.arange(-56.,-7.,3.4)
    B=np.exp(-.5*((y[:,None]-knots)/2.95)**2)
    B*=field[:,None]/np.maximum(B.sum(1,keepdims=True),2.)
    moved=B*.72+.28*np.maximum(0.,smoothing(len(pose)).solve(B))
    gate=ramp(-68.,-57.,y)*ramp(-6.,-12.,y)*ramp(-42.,-30.,z0)
    gate*=ramp(18.,28.,abs(x0))*ramp(73.,59.,abs(x0))
    for band in BOOTH:
        gate[band[:5]]=0.
    axis=np.c_[.24*np.sign(x),np.zeros(len(x)),np.full(len(x),.965)]
    return moved*gate[:,None],axis


def cheek_surface():
    from conform import islands,subset,catmull
    from base import triangles
    f,ft,tag=islands()
    ids,_,t,_=subset(f,ft,tag==0)
    S,quads=catmull(len(ids),t)
    return ids,S,triangles(quads)


def crest(fit,shapes):
    """Balance the cheek pad on the visible contour above the dental arch."""
    from articulation import pose_weights,normalised,sample_mesh
    levels=np.arange(-60.,-9.)
    # The smaller dental surface stops below the cheekbone. Using that
    # cutoff as a boundary here creates a flat patch above the nostril.
    s=cheek_surface()
    rest=normalised(fit,fit.v)
    solved={}
    notes={}
    for k in ('gentle','full','laugh','stretch'):
        name='__'+k
        w=pose_weights()[k]
        if k not in fit.studies or name not in shapes or w.get(name,0.)<.6:continue
        pos=normalised(fit,sample_mesh(fit,w,shapes))
        basis,direction=cheek_support(rest,pos)
        if k=='stretch':
            if 'laugh' not in solved:continue
            u=solved['laugh']
            notes[k]=dict(transferredFrom='laugh')
        else:
            obs=observation(fit,k,levels)
            if obs is None:continue
            target,valid,R=obs
            edge,side=scanlines(s,pos,levels,R,basis,direction)
            start=np.zeros(basis.shape[1])
            before=edge(start)
            if not np.all(np.isfinite(before)):continue
            strength=ramp(-58.,-46.,levels)*ramp(-12.,-25.,levels)
            # A large nose can occlude the cheek in a three-quarter view.
            # Only rows visibly supported by lateral skin can steer it.
            strength*=valid*ramp(25.,38.,side)
            if strength.sum()<16.:continue
            curve=lambda x:np.diff(gaussian_filter1d(x,1.18),n=2)
            profile=gaussian_filter1d(target,1.55)
            def residual(ctrl):
                v=edge(ctrl)-profile
                return np.r_[v*strength,
                             2.45*np.diff(v)*np.minimum(strength[1:],strength[:-1]),
                             33.*curve(v)*strength[1:-1],
                             .18*ctrl,.25*np.diff(ctrl),.19*np.diff(ctrl,n=2)]
            u=least_squares(residual,start,bounds=(-2.1,3.8),max_nfev=18).x
            after=edge(u)
            error=lambda x:np.average(abs(target-x),weights=strength)
            def metric(x):return round(float(x),3)
            def bend(x):
                return np.average(abs(curve(x-profile)),weights=strength[1:-1])
            if error(after)>error(before)-.06 or bend(after)>bend(before)+.0001:continue
            solved[k]=u
            notes[k]=dict(startMm=metric(error(before)),endMm=metric(error(after)),
                          bendBefore=round(float(bend(before)),5),bendAfter=round(float(bend(after)),5),
                          minMm=metric((basis@u).min()),maxMm=metric((basis@u).max()))
        advance=direction*(basis@u)[:,None]
        shapes[name][s[0]]+=advance[s[0]]*.01/w[name]
    return notes
