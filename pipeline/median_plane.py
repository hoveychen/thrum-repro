"""Second, low-order fit of the nose, muzzle and chin in the sagittal plane.

The first pass uses normal offsets with the mouth locked. A lip edge is a
grazing surface whose normal points into the seal, so it needs an independent
depth constraint. Use left/right disparity at several yaw angles to estimate
that depth. Constrain it with the silhouette of the actual subdivided mesh.
The reference pair used for evaluation is never admitted to this solve.
"""
import numpy as np
from scipy.optimize import lsq_linear
from base import ramp
from conform import mirror
from raster import raster
from multifit import external, N, SITES
import cv2


def modes(surface,fit):
    s=surface
    pos=(s.cage-[0,fit.eye_y,fit.eye_z])*100.
    x,y,z=pos.T
    x=np.abs(x)
    point=lambda i:pos[s.local[i]]
    mouth=point(474)
    gate=ramp(-40.,-8.,z)*ramp(52.,30.,x)*ramp(point(747)[1]-30.,point(747)[1]-5.,y)
    out={}
    def mode(name,i,width,height,depth,limit,vertical=False,side=0):
        c=point(i)
        u=(x-side)/width
        v=(y-c[1])/height
        w=(z-c[2])/depth
        value=np.exp(-u*u-v*v-w*w)*gate
        delta=np.zeros_like(pos)
        delta[:,1 if vertical else 2]=value
        out[name]=(delta,limit)
    mode('bridge',135,10,14,18,1.42)
    mode('tip',294,13,13,13,1.5)
    mode('sill',317,12,10,13,3.8)
    mode('columella',307,11.,7.,13.,1.32,True)
    mode('wing',7086,9,10,13,1.24,side=abs(point(7086)[0]))
    mode('muzzle',474,34,21,28,2.4)
    mode('labial',474,16,5.4,11,1.24)
    mode('lower',496,15,7,17,1.7)
    mode('corner',7191,13.,14,20,2.3,side=abs(point(7191)[0]))
    mode('sulcus',5337,16.,8,21,1.82)
    mode('chin',733,22,12,22,1.54)
    mode('menton',5162,32,14,37,2.4,True)
    bp=np.stack([m[0] for m in out.values()],axis=-1)
    # The wet edge is fitted against a high-resolution frontal mask later.
    # Preserve its vertical trajectory and avoid separating the lip pair.
    bp[:,1,:]*=ramp(8.,16.,abs(y-mouth[1]))[:,None]
    return list(out),bp,np.array([m[1] for m in out.values()])


def disparity(s,obs,D):
    sites=SITES+[(mirror()[7191],61),(mirror()[7086],98)]
    i,l=np.array(sites).T
    vertex=s.local[i]
    p=s.v[vertex]
    data=[]
    for a,b in [('left30','right30'),('left60','right60')]:
        u,v=obs.get(a),obs.get(b)
        if u is None or v is None or u.lm is None or v.lm is None:continue
        quality=min(u.landmark_confidence,v.landmark_confidence)
        if quality<.12:continue
        def err(o):
            return (o.lm[l]-o.project(p)[:,:2])/o.px
        r=v.r[0,2]-u.r[0,2]
        dz=(err(v)-err(u))[:,0]/r
        # The far nostril and commissure give no second stereo ray.
        # Pair each one with the visible homolog on the opposite side.
        dz[-4:-2]=dz[-2:]=(err(v)[-4:-2,0]-err(u)[-2:,0])/r
        data.append((abs(r)*quality,dz))
    if not data:return None
    w,d=zip(*data)
    target=np.average(d,axis=0,weights=w)
    spread=np.max(abs(d-target),axis=0)
    confidence=1./(1.+(spread/2.65)**2)*min(1.,sum(w)/2.1)
    weight=np.array([.7,.8,.86,1.75,1.05,1.05,1.,1.,.75,.6,.35,.6,.35])
    return D[vertex,2],np.clip(target,-5.,5.),confidence*weight,dict(
        sites=i.tolist(),disparityMm=target.round(4).tolist(),support=confidence.round(3).tolist())


def adjust(fit,s,observations):
    obs={a.key:a for a in observations if a.use}
    names,B,limit=modes(s,fit)
    D=(s.stencil@B.reshape(len(B),-1)).reshape(len(s.v),3,-1)
    stereo=disparity(s,obs,D)
    if stereo is None:return {'applied':False}
    J,goal,support,report=stereo
    rows=[(J,goal,support)]
    front=obs.get('front')
    if front is not None and front.lm is not None:
        # A profile marks the skin under the chin. Frontal landmarks may
        # follow the visible crease instead. Balance the two observations.
        i=s.local[747]
        dy=(front.project(s.v[[i]])[0,1]-front.lm[152,1])/front.px
        rows.append((D[[i],1],np.array([np.clip(dy,-4.,4.)]),np.array([4.3])))
    for k in ('west','east','left60','right60','left30','right30','below','front'):
        o=obs.get(k)
        if o is None:continue
        p=o.project(s.v)
        t,bc,_=raster(p,s.tri,N)
        m=external(t>=0)
        ring=(m-cv2.erode(m,np.ones((3,3),'B')))>0
        y,x=np.nonzero(ring&(t>=0)&(abs(o.sdf)<9.))
        if not len(x):continue
        a=s.tri[t[y,x]]
        b=bc[y,x]
        w=np.c_[1.-b.sum(-1),b]
        grad=o.gradient[y,x]*[1.,-1.]@o.r[:2]
        # An image contour may touch a different vertex at each yaw angle.
        # The point-to-plane residual has no singularity below the nose.
        A=np.einsum('bi,bj,bijp->bp',w,grad,D[a])
        err=.56/o.px-o.sdf[y,x]
        use=np.max(abs(A),axis=1)>.026
        if not use.any():continue
        strength={'west':1.,'east':1.,'front':1.32,'below':.82}.get(k,.63)
        weight=.158*strength/o.px/(1.+(err[use]/3.7)**2)
        rows.append((A[use],np.clip(err[use],-4.,4.),weight))
    A,t,w=(np.concatenate(part) for part in zip(*rows))
    w=np.sqrt(w)
    # Penalise displacement gradients more than translation so that the
    # philtrum, alae and chin stay connected to the face.
    edges=D[s.edges[:,0]]-D[s.edges[:,1]]
    dist=np.maximum(1.,100.*np.linalg.norm(s.v[s.edges[:,0]]-s.v[s.edges[:,1]],axis=1))
    R=(edges/dist[:,None,None]).reshape(-1,len(names))
    R=R[np.max(abs(R),axis=1)>.001]
    M=np.vstack((A*w[:,None],np.diag(.99/limit),.29*R))
    y=np.r_[t*w,np.zeros(len(names)+len(R))]
    result=lsq_linear(M,y,bounds=(-limit,limit),method='bvls')
    coeff=result.x
    motion=B@coeff
    # Bound accumulated compression when several local modes overlap.
    a,b=s.edges.T
    delta=D@coeff
    strain=np.max(np.linalg.norm(delta[a]-delta[b],axis=1)/dist)
    safety=min(1.,.39/max(strain,1.e-6))
    report.update(applied=True,controlsMm={key:round(float(q*safety),4) for key,q in zip(names,coeff)},
                  peakMm=round(float(safety*np.max(np.linalg.norm(motion,axis=1))),4),
                  scale=round(safety,4),residualMm=(goal-safety*J@coeff).round(3).tolist())
    s.base+=.01*safety*motion
    s.step(s.x)
    return report
