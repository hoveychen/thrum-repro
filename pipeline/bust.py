"""Trim the concealed portion of the neck to a stable, closed portrait cut."""
from mesh import Mesh,bone_weight
from base import unit,ramp
import numpy as np
from scipy.spatial import cKDTree

def trim(fit,face,neck,joints):
    p,uv,n,t,hand,tri,vi=neck.frame()
    p=p.copy()
    # The upper shoulders start higher on the older build. Round the
    # lateral profile so the cut stays entirely within the neck surface.
    height=fit.eye_y-p[:,1]
    distance=cKDTree(face.v).query(p)[0]
    older=fit.cfg['age']
    taper=ramp(.449,.89,abs(p[:,0]))*ramp(.75,1.30,height)*ramp(.01,.18,distance)
    p[:,1]-=(.263*older+.025)*taper
    base=fit.eye_y-1.455-.066*older
    inside=p[:,1]>=base
    # Work on UV-split vertices so every crossing interpolates the correct
    # chart. Reuse an inserted vertex on adjacent clipped triangles.
    selections=np.flatnonzero(inside)
    remap=np.full(len(p),-1)
    remap[selections]=np.arange(len(selections))
    crossed={}
    faces=[]
    border=[]
    def on_edge(a,b):
        edge=(min(a,b),max(a,b))
        if edge not in crossed:crossed[edge]=len(selections)+len(crossed)
        return crossed[edge]
    for tr in tri:
        poly=[]
        for a,b in zip(tr,np.roll(tr,-1)):
            if inside[a]:poly.append(remap[a])
            if inside[a]!=inside[b]:poly.append(on_edge(a,b))
        if len(poly)<3:continue
        for i in range(1,len(poly)-1):faces.append([poly[0],poly[i],poly[i+1]])
        for i,a in enumerate(poly):
            b=poly[(i+1)%len(poly)]
            if min(a,b)>=len(selections):border.append([b,a])
    a,b=np.array(list(crossed)).T
    frac=((base-p[a,1])/(p[b,1]-p[a,1]))[:,None]
    def pick(values):
        return np.vstack([values[selections],values[a]+frac*(values[b]-values[a])])
    v=pick(p)
    coords=pick(uv)
    faces=np.asarray(faces)
    if np.setdiff1d(np.arange(len(v)),np.unique(faces)).size:raise ValueError('Loose vertex on bust cut')
    norm=unit(pick(n))
    w=pick(neck.w[vi])
    fade=ramp(.004,.113,v[:,1:2]-base)
    w=fade*w+(1-fade)*bone_weight(joints,len(v),'Neck')
    disp={k:pick(delta[vi])*fade for k,delta in neck.shapes.items()}
    seam=(pick(distance[:,None])[:,0]<1e-6)
    for k in disp:disp[k][seam]=pick(neck.shapes[k][vi])[seam]
    # Neck weights at the seam follow the same head joint as the face.
    w[seam]=pick(neck.w[vi])[seam]
    neck=Mesh('Neck',v,faces,coords,faces,'Neck',w,disp,custom_n=norm)
    pts=v[len(selections):]
    ring=np.asarray(border)-len(selections)
    unique,idx=np.unique(pts.round(7),axis=0,return_inverse=True)
    ring=idx.ravel()[ring]
    if not np.all(np.bincount(ring.ravel())==2):raise ValueError('Open cut contour')
    center=unique.mean(0)
    cap_v=np.vstack([unique,center])
    cap_f=np.c_[ring,np.full(len(ring),len(unique))]
    # A consistent underside orientation also handles small concavities.
    dirs=np.cross(cap_v[ring[:,0]]-center,cap_v[ring[:,1]]-center)
    if np.median(dirs[:,1])>0:cap_f=cap_f[:,::-1]
    cap=Mesh('Base',cap_v,cap_f,cap_v[:,[0,2]],cap_f,'Base',bone_weight(joints,len(cap_v),'Neck'),
             custom_n=np.tile([0.,-1.,0.],(len(cap_v),1)))
    return neck,cap
