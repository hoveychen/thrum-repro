"""Lateral canthus and lower-lid creases on the moving strain chart.

Read a front view and optionally a registered three-quarter view of each
pose. Match the projected outer corner before comparing the signed line
signal with neutral. Use the existing strain sampler for all four poses.
The inner rings remain under the control of the separate eyelid material.
"""
import numpy as np
import cv2
from base import ramp
from raster import read,raster,interp,sample
from virtual_camera import registration
from observations import points
from palpebral import chart
from orbital_landmarks import pigment,detect
from articulation import normalised,pose_weights
from orbital import X

def furrows(rgb,M):
    """Signed change in local exposure, conditioned on an elongated ridge."""
    scale=1./np.linalg.norm(M[0])
    lum=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('f')
    value=np.log(lum+23.)
    def blur(a,s):return cv2.GaussianBlur(a,(0,0),max(.48,scale*s))
    a,b,c,d,e=[blur(value,j) for j in (.105,.247,.62,1.34,2.52)]
    dx,dy=(cv2.Sobel(b-d,cv2.CV_32F,i,1-i,scale=.125*scale) for i in (1,0))
    xx,yy,xy=(blur(v,.862) for v in (dx*dx,dy*dy,dx*dy))
    alignment=np.hypot(xx-yy,2*xy)/(xx+yy+.00061)
    strand=(1.34*(a-b)+1.37*(b-c)+.84*(c-d)+.33*(d-e))
    long=ramp(.21,.82,alignment)
    strength=np.clip(.16+.96*long,0.,1.09)
    fine=(1.34*(a-b)+.59*(b-c))*strength
    return np.dstack((strand*strength,fine)).astype('f')

def outside(fit,k,point):
    """Protect the open slit, lash roots, tear edge and tracked pigment."""
    x,y,z=point.T
    radius=abs(x)-fit.cfg.get('pupilSpanMm',62.5)*.5
    bottom=np.zeros(len(y))
    for side,sign in [('Right',-1),('Left',1)]:
        pick=x*sign>0
        arc=fit.eyeTraces.get((k,side),fit.eyeTraces['neutral',side])[0]
        bottom[pick]=np.interp(radius[pick],X,arc[1])
    temporal=ramp(11.9,17.2,radius)*ramp(12.4,5.3,y)*ramp(-20.,-11.,y)
    lower=ramp(.69,2.48,bottom-y)*ramp(-10.,-1.,radius)*ramp(-20.,-12.5,y)
    outer=np.maximum(lower,temporal)
    return outer*ramp(72.,60.1,abs(x))*ramp(-52.,-30.,z)*(1.-pigment(fit,k,point))

def arc_sample(data,M,anchor,sign):
    v,u=np.mgrid[-7.:6.:.2,5.5:17.:.2]
    xy=anchor+np.stack([sign*u,v],2)
    a=sample(data,(xy-M[2])@np.linalg.inv(M[:2]))[:,:,0]
    return np.sqrt(np.mean(np.minimum(abs(a),.2)**2))

def observe(fit,k,tris,shape,p,corners):
    def one(camera):
        reg=registration(fit,k,camera)
        if reg is None:return
        file,R,M=reg
        if not file.is_file():return
        marks=points(file)
        if marks is None or not np.isfinite(marks[[33,263]]).all():return
        if not np.isfinite(M).all() or abs(np.linalg.det(M[:2]))<1.e-9:return
        q=shape@R.T
        pt=p@R.T
        xy=pt[:,:2].copy()
        delta=[]
        mask=np.zeros(len(p))
        photo=read(file)
        data=furrows(photo,M)
        energy=np.zeros(len(p))
        for sign,i in [(-1,33),(1,263)]:
            if camera=='oblique' and R[2,0]*sign<0:continue
            u,v=(corners[sign]@R.T)[:2]
            target=marks[i]@M[:2]+M[2]
            shift=target-[u,v]
            delta.append(dict(camera=camera,side=int(sign),shiftMm=shift.round(2).tolist()))
            if np.linalg.norm(shift)>7.:continue
            r=np.hypot(xy[:,0]-u,xy[:,1]-v)
            a=ramp(39.,8.,r)
            energy[p[:,0]*sign>0]=arc_sample(data,M,target,sign)
            # The attachment lies outward of the visible opening. Preserve
            # the estimated width between the rim and the start of the fan.
            frac=np.array([.56,.86]) if camera=='front' else [.28,.88]
            xy+=shift*frac*a[:,None]
            mask+=ramp(36.,24.,r)*(p[:,0]*sign>0)
        project=lambda v:(v[:,:2]-M[2])@np.linalg.inv(M[:2])
        _,_,z=raster(np.c_[project(q),q[:,2]],tris,data.shape[1],data.shape[0])
        visible=ramp(1.11,.16,sample(z,project(pt))-pt[:,2])
        lifted=sample(data,project(xy),cv2.INTER_CUBIC)
        # Repeated high contrast in the profile can come from a pigment spot.
        if camera!='front':
            for spot in detect(photo,M):
                center=spot['xy']
                distance=np.linalg.norm(xy-center,axis=1)
                visible*=ramp(spot['radius']*.93,spot['radius']*2.35+.91,distance)
        return lifted,mask*visible,delta,energy
    front=one('front')
    if front is None:return
    output,valid,debug,energy=front
    angle=one('oblique') if fit.studies[k].get('obliqueMm',0.)<3.1 else None
    if angle is not None:
        b,seen,other,_=angle
        debug+=other
        alpha=ramp(42.,49.7,abs(p[:,0]))*seen
        output+=(b-output)*alpha[:,None]
        valid=np.maximum(valid,alpha)
    guard=outside(fit,k,p)
    return output,valid*guard,debug,energy

def fill(fit,mesh,atlas,rect,actions,gain=1.):
    if not getattr(fit,'eyeTraces',None):return
    size=atlas.shape[0]
    v,uv,n,_,_,f,vi=mesh.frame()
    rest=normalised(fit,v)
    rings={}
    lock=np.ones(len(mesh.v),'f')
    for center,_,rim in fit.eyes:
        ids=chart(mesh,rim,center,0)
        sign=1 if center[0]>0 else -1
        if ids.shape[0]<14 or ids.shape[1]!=56:return
        # The outer corner is column 26 of the subdivided HM08 rim.
        rings[sign]=ids[6,26]
        lock[ids]=ramp(7.5,13.8,np.arange(len(ids)))[:,None]
    # Only the orbital region of the existing chart is visited.
    loc=(np.c_[uv[:,0],1.-uv[:,1]]-rect[:2])/rect[2:]*size-.5
    near=(abs(rest[:,0])>15.)&(abs(rest[:,0])<69.)&(rest[:,1]<17.)&(rest[:,1]>-24.)&(rest[:,2]>-45.)
    active=f[near[f].any(1)]
    if not len(active):return
    idx,b,_=raster(np.c_[loc,np.ones(len(loc))],active,size)
    y,x=np.where(idx>=0)
    hit,bar=idx[y,x],b[y,x]
    convert=lambda a:interp(a.astype('f'),active,hit,bar)
    home=convert(rest)
    mask=convert(lock[vi,None])[:,0]*outside(fit,'neutral',home)
    mask*=ramp(-.09,.32,convert(n)[:,2])*ramp(4.,25.,np.minimum.reduce([x,y,size-1-x,size-1-y]))
    valid=mask>.001
    if not valid.any():return
    y,x,hit,bar,mask=[a[valid] for a in (y,x,hit,bar,mask)]
    # The frontal portrait can withhold most of the fine structure that
    # a camera looking along the temple records. Recover it toward the sides.
    xx,yy,zz=home[valid].T
    flank=ramp(46.,61.,abs(xx))*ramp(-17.,-7.,yy)
    bank=pose_weights()
    def study(k):
        if k not in bank or k not in fit.studies:return
        w=bank[k]
        shaped=normalised(fit,mesh.v)+sum(100*a*mesh.shapes[j] for j,a in w.items()if j in mesh.shapes and a)
        p=convert(shaped[vi])
        loc={sign:shaped[i]for sign,i in rings.items()}
        return observe(fit,k,f,shaped[vi],p,loc)
    loaded=study('neutral')
    if loaded is None:return
    base,visible,_,_=loaded
    report={}
    for j,k in enumerate(actions):
        result=study(k)
        if result is None:continue
        obs,good,delta,energy=result
        # Contrast at rest already travels on the skin. Use two independent
        # energy estimates, one from each camera-facing orbital fan.
        score=energy.mean()
        expression=ramp(.02,.118,energy)
        alpha=expression.mean()
        tuning=.548+.59*expression
        turn=ramp(51.,62.,abs(xx))*ramp(-13.,-23.,zz)
        power=tuning+(2.46-tuning)*turn
        bottom=ramp(47.,39.,abs(xx))*ramp(-3.,-8.,yy)
        residual=(obs[:,0]*1.41-.56*base[:,0])*power
        response=gain*.32*np.tanh(residual/.32)
        live=(atlas[y,x,j].astype('f')-128.)/216.
        strength=mask*good*visible*np.clip(.66+flank*.36+.19*expression,0.,1.)
        # The lower lid is also in the dynamic socket chart. Retain
        # its broader modelling. Add primarily fine skin deflection here.
        fine=gain*.147*np.tanh((obs[:,1]*1.36-base[:,1]*.45)*power/.147)
        response+=bottom*(.72*live-.51*response+.77*fine)
        out=live+strength*(response-live)
        atlas[y,x,j]=np.clip(np.rint(128+216.*out),1,254).astype('B')
        report[k]=dict(lineContrast=round(float(score),4),response=round(float(alpha),3),
                       views=delta,activePixels=int((strength>.3).sum()),
                       changeStd=round(float(np.std(out-live)),5))
    return report
