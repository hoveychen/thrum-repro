"""Move resting forehead creases with the skin before baking dynamic contrast.

A blend between two well-matched endpoint maps can still show two parallel
folds halfway through a brow raise. Follow sustained horizontal valleys on
the posed geometry. Solve a smooth tangential motion with a robust loss,
leaving new, vanishing and weak lines to the residual material.
"""
import json
import cv2,numpy as np
from scipy import sparse
from scipy.signal import find_peaks
from scipy.sparse.linalg import spsolve
from base import unit,ramp,normals,triangles
from raster import read,raster,interp,sample
from brow_relief import PITCH,ORIGIN,WIDTH,HEIGHT,pixels
from articulation import normalised,pose_weights


def ridges(image):
    log=np.log(image.astype('f')+24.)
    blur=lambda x,y:cv2.GaussianBlur(log,(0,0),x*PITCH,sigmaY=y*PITCH)
    return blur(1.09,1.53)-blur(.83,.174)


def observations(rest,goal):
    """Match mutually nearest profiles along the short axis of a fold."""
    records=[]
    radius=round(2.51*PITCH)
    offsets=np.arange(-radius,radius+1)
    def candidates(line):
        sites=find_peaks(line,prominence=.010,height=.005,distance=1.42*PITCH)[0]
        y=(ORIGIN[1]-sites)/PITCH
        sites=sites[(y>=21.)&(y<=65.)]
        profiles=line[sites[:,None]+offsets]
        curvature=2.*line[sites]-line[sites-1]-line[sites+1]
        sub=.5*(line[sites+1]-line[sites-1])/np.maximum(.00002,curvature)
        return sites+sub.clip(-.5,.5),line[sites],unit(profiles-profiles.mean(1,keepdims=True))
    for j in np.arange(round(WIDTH*.5-51.*PITCH),round(WIDTH*.5+51.*PITCH),8):
        x=(j-WIDTH*.5)/PITCH
        a,ha,pa=candidates(rest[:,j])
        b,hb,pb=candidates(goal[:,j])
        if not len(a) or not len(b):continue
        motion=(a[:,None]-b)/PITCH
        corr=pa@pb.T
        score=corr-.39*(motion/4.)**2+.32*ramp(.006,.078,np.minimum(ha[:,None],hb))
        for i,k in enumerate(np.argmax(score,axis=1)):
            if np.argmax(score[:,k])!=i or abs(motion[i,k])>4.5:continue
            base=(ORIGIN[1]-a[i])/PITCH
            # A change in the brow itself is tracked separately.
            weight=ramp(.43,.88,corr[i,k])*ramp(.006,.034,min(ha[i],hb[k]))
            weight*=ramp(22.,31.,base)*ramp(62.,56.,base)
            if weight>.015:records.append((j,a[i],motion[i,k],weight))
    return np.asarray(records,dtype='f').reshape(-1,4)


def correspondence(fit,mesh,key,shape):
    tri=triangles(mesh.f)
    pts=pixels(shape)
    q,b,_=raster(np.c_[pts,shape[:,2]],tri,WIDTH,HEIGHT)
    valid=q>=0
    rest=np.full((HEIGHT,WIDTH),120.,'f')
    photo=cv2.cvtColor(read(fit.d/'front.png'),cv2.COLOR_RGB2GRAY)
    xy=fit.pixels(interp(mesh.v,tri,q[valid],b[valid]))
    rest[valid]=sample(photo,xy,cv2.INTER_CUBIC)
    pose=fit.studies[key]
    M=np.asarray(pose['matrix']).T*np.float32([[PITCH],[-PITCH]])
    M[:,2]+=ORIGIN
    goal=cv2.warpAffine(cv2.cvtColor(read(fit.d/pose['source']),cv2.COLOR_RGB2GRAY),
                        M,(WIDTH,HEIGHT),flags=cv2.INTER_CUBIC)
    traces=observations(ridges(rest),ridges(goal))
    c,r=np.rint(traces[:,:2]).astype(int).T
    ok=(q[r,c]>=0)
    traces=traces[ok]
    bar=b[r[ok],c[ok]]
    ids=tri[q[r[ok],c[ok]]]
    A=sparse.csr_matrix((np.c_[1.-bar.sum(1),bar].ravel(),
        (np.arange(len(traces)).repeat(3),ids.ravel())),shape=(len(traces),len(shape)))
    return A,traces


def align(fit,mesh):
    """A bounded linearised surface flow. Never move a lid, brow or ear."""
    from conform import neighbor
    rest=normalised(fit,mesh.v)
    x,y,z=rest.T
    normal=normals(rest,mesh.f)
    region=ramp(16.,30.,y)*ramp(73.,59.,y)*ramp(58.,43.,abs(x))
    region*=ramp(.59,.87,normal[:,2])*ramp(-47.,-19.,z)
    use=region>.001
    if use.sum()<12:return {}
    lap=sparse.eye(len(x))-neighbor(len(x),mesh.f)
    lap=lap[:,use]
    weights=pose_weights()
    report={}
    for key in ('surprise','stretch','compress','anger'):
        channel='__'+key
        if key not in fit.studies or channel not in mesh.shapes:continue
        w=weights[key]
        if w.get(channel,0.)<.6:continue
        posed=rest+sum(d*(100*w[k]) for k,d in mesh.shapes.items() if w.get(k))
        A,hits=correspondence(fit,mesh,key,posed)
        if len(hits)<18:continue
        obs=A[:,use]
        valid=(obs@region[use])>.12
        if valid.sum()<18:continue
        obs=obs[valid]
        _,_,delta,weight=hits[valid].T
        prior=sparse.diags(.012+.13*(1.-region[use])**2+.001/(region[use]+.001))
        regular=prior+1.86*lap.T@lap
        dy=np.zeros(use.sum())
        for _ in range(5):
            support=weight/np.sqrt(1.+((obs@dy-delta)/.58)**2)
            weighted=obs.T@sparse.diags(support)
            dy=spsolve((regular+weighted@obs).tocsc(),weighted@delta)
        dy=np.clip(dy,-2.62,2.62)*ramp(0.,.61,region[use])
        ns=normals(posed,mesh.f)[use]
        # Orthogonally project the displacement onto the local skin,
        # preserving normal depth at the moving brow pad.
        axis=np.float32([0.,1.,0.])-ns*ns[:,1:2]
        axis/=np.maximum(.38,axis[:,1:2])
        correction=np.zeros_like(rest)
        correction[use]=dy[:,None]*axis
        u,v=mesh.f.ravel(),np.roll(mesh.f,1,1).ravel()
        step=np.linalg.norm(posed[u]-posed[v],axis=1)
        alpha=1.
        while alpha>.08:
            trial=posed+alpha*correction
            stretch=np.linalg.norm(trial[u]-trial[v],axis=1)/np.maximum(.01,step)
            cut=(use[u]|use[v])&(step>.01)
            if np.all((stretch[cut]>.71)&(stretch[cut]<1.32)):break
            alpha*=.83
        before=np.average(abs(delta),weights=weight)
        after=np.average(abs(obs@dy*alpha-delta),weights=weight)
        accepted=alpha>.08 and before-after>.045
        if accepted:mesh.shapes[channel]+=correction*(.01*alpha/w[channel])
        report[key]=dict(samples=len(delta),accepted=bool(accepted),beforeMm=round(float(before),4),
               afterMm=round(float(after if accepted else before),4),
               peakMm=round(float(np.max(abs(dy))*alpha if accepted else 0.),4))
    return report

