"""Refit the temple and vault after the separate ear and jaw adjustments.

A forward contour does not tell us how far back a change should extend.
Use the silhouettes of the registered orbit to separate the anterior and
posterior parts of each cross section. Only the original portrait votes
at full strength on absolute size. The sculpt-conditioned images supply
direction, depth and curvature. The two check cameras are never sampled.
"""
import cv2,numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree,distance
from base import unit,ramp
from conform import EAR_EDGE,EAR_ROOT,mirror
from multifit import Surface,Observation,CAMERAS,HELD,external,N
from raster import raster


def samples(cam,surface,v,level):
    q,b,_=raster(cam.project(v),surface.tri,N)
    contour=external(q>=0)
    edge=cv2.erode(contour,np.ones((3,3),'B'))<contour
    rows,cols=np.nonzero(edge&(q>=0))
    tri=surface.tri[q[rows,cols]]
    uv=b[rows,cols]
    weights=np.c_[1.-uv.sum(1),uv]
    h=np.sum(v[tri,1]*weights,axis=1)-cam.origin
    e=cam.sdf[rows,cols]-.56/cam.px
    ok=(h>.042)&(abs(e)<10.)&(cols>5)&(cols<N-6)&(rows>5)&(rows<N-6)
    if ok.sum()<28:return
    t=tri[ok]
    C=sparse.csr_matrix((weights[ok].ravel(),(np.arange(len(t)).repeat(3),t.ravel())),
                        shape=(len(t),len(v)))
    jac=cam.gradient[rows[ok],cols[ok]]*[1.,-1.]@cam.r[:2]
    dx=C@surface.stencil
    A=sum(sparse.diags(jac[:,i])@dx@sparse.diags(level[:,i]) for i in range(3))
    return A,e[ok],h[ok]*100.


def control(fit,s):
    # The visible profile of the ear has its own measurement. Fade out
    # near its margin, even when a protruding tip exceeds brow height.
    edge=np.r_[EAR_ROOT,EAR_EDGE]
    edge=np.r_[edge,mirror()[edge]]
    near=cKDTree(fit.v[edge]).query(s.base)[0]*100.
    x,y,z=((s.base-[0.,fit.eye_y,fit.eye_z])*100.).T
    reach=ramp(-1.,18.,y)*ramp(4.,15.,near)
    reach*=np.maximum(ramp(-14.,-49.,z),ramp(32.,70.,y))
    pole=np.array([max(abs(x))*.8, max(y)*.72, abs(min(z))*.5])
    radial=unit(np.column_stack((x,y-max(y)*.29,z-min(z)*.52))/pole**2)
    return unit(.71*s.axis+.29*radial)*reach[:,None],reach


def shared_height(fit,views):
    """Estimate a common vertical error in guide-conditioned yaw captures.

    The same pole is seen in every horizontal orbit camera. Disagreeing
    with the independent portrait by much more than the dispersion across
    those cameras is evidence of a shared bias. Keep the original camera
    matrices, including for all out-of-sample measurements.
    """
    ceiling={}
    for key,camera in views.items():
        if not camera.use or key in HELD or camera.r[1,1]<.999:continue
        if camera.mask is None:continue
        r=np.flatnonzero(camera.mask.any(axis=1))
        if not len(r) or r[0]<=4:continue
        y=camera.project(np.array([[0.,fit.eye_y,fit.eye_z]]))[0,1]
        ceiling[key]=float((y-r[0])/camera.px)
    master=ceiling.pop('front',None)
    if master is None or len(ceiling)<3 or not 50.<master<152.:return 0.,{}
    yaw=np.array(list(ceiling.values()))
    apex=np.median(yaw)
    mad=np.median(np.abs(yaw-apex))
    bias=apex-master
    evidence=ramp(1.05,2.38,abs(bias)/max(1.,mad*2.35))
    return float(evidence),dict(portraitMm=round(master,3),auxiliaryMm=round(float(apex),3),
                   spreadMm=round(float(mad),3),samples=len(yaw),biasMm=round(float(bias),3))


def fit_shell(fit,views=None,iterations=3):
    surface=Surface(fit)
    directions,free=control(fit,surface)
    candidates=['front']+[k for k in CAMERAS if k not in HELD and (fit.d/'scan'/(k+'.png')).exists()]
    if views is None:
        views={k:Observation(fit,k) for k in candidates}
    shared,ceiling=shared_height(fit,views)
    n=len(free)
    D=sparse.diags(.25+.30*(1.-free)+.12/(free+.006))
    support=np.flatnonzero(free>.001)
    if len(support)<16:return dict(accepted=False,reason='No exposed vault')
    coords=100.*surface.base[support]
    # Spread control over physical patches. An independent displacement
    # at every vertex can leave a ridge between two capture directions.
    _,index=np.unique(np.rint(coords/15.),axis=0,return_index=True)
    nodes=coords[index]
    kernel=np.exp(-.5*(distance.cdist(coords,nodes)/(19.-2.*shared))**2)
    kernel/=kernel.sum(1,keepdims=True)
    kernel[kernel<.00028]=0.
    basis=sparse.csr_matrix((kernel.ravel(),(support.repeat(len(nodes)),np.tile(np.arange(len(nodes)),len(support)))),shape=(n,len(nodes)))
    basis.eliminate_zeros()
    reg=basis.T@(D+6.*surface.L.T@surface.L)@basis+sparse.eye(len(nodes))*.67
    current=np.zeros(len(nodes))
    v=surface.v
    stats=[]
    for i in range(iterations+1):
        block=reg
        rhs=-reg@current
        evidence={}
        for key in candidates:
            cam=views[key]
            if not cam.use:continue
            sample=samples(cam,surface,v,directions)
            if sample is None:continue
            A,e,y=sample
            # The auxiliary cameras share one source geometry. They
            # constrain the wrap behind the contour, with less authority
            # on the position of the frontal edge and the apex.
            scalar={'front':5.2,'face':.14,'above':.29,'below':.14,'back':.41}.get(key,1.)
            apex=ceiling.get('portraitMm',100.)
            if key=='front':
                scalar+=shared*11.4*ramp(.41*apex,.83*apex,y)
            else:
                scalar*=1.-(.53+.245*shared)*ramp(.52*apex,.85*apex,y)
            w=scalar/(1.+(e/3.15)**2)
            A=A@basis
            W=A.T@sparse.diags(w)
            block=block+W@A
            rhs-=W@e
            evidence[key]=float(np.mean(abs(e)))
        stats.append(evidence)
        if i==iterations or 'front' not in evidence:break
        motion=spsolve(block.tocsc(),rhs)
        current=np.clip(current+.91*np.clip(motion,-5.,5.),-8.,8.)
        v=surface.stencil@(surface.base+.01*directions*(basis@current)[:,None])
    def error(measure):
        return round(float(measure['front']*2.+np.mean(list(measure.values())))/3.,4)
    if len(stats)<2:return dict(accepted=False,reason='Cropped or missing front silhouette')
    delta=directions*(basis@current)[:,None]
    u,v=surface.faces.ravel(),np.roll(surface.faces,1,1).ravel()
    length=np.linalg.norm(surface.base[u]-surface.base[v],axis=1)
    target=surface.base+delta*.01
    ratio=np.linalg.norm(target[u]-target[v],axis=1)/np.maximum(.00001,length)
    changed=(free[u]+free[v]>.001)&(length>.0001)
    safe=np.all((ratio[changed]>.68)&(ratio[changed]<1.4))
    before,after=map(error,(stats[0],stats[-1]))
    accept=bool(safe and (before-after)>.025)
    curve={}
    if accept:
        fit.v[surface.ids]=target
        from crown_curve import refine
        curve=refine(fit,views)
    return dict(accepted=accept,ceiling=ceiling,curvature=curve,peakMm=round(float(np.linalg.norm(delta,axis=1).max()),4),
                meanBeforeMm=before,meanAfterMm=after,views={key:[round(s[key],3) for s in (stats[0],stats[-1])]
                    for key in stats[0] if key in stats[-1]})

