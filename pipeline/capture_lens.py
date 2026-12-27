"""Undo the perspective a frontal photograph carries into an orthographic fit.

Every capture is fitted as an orthographic view. A front view redrawn from a
portrait keeps the taper of the portrait lens: the jaw, temples and crown lie
behind the eyes and were photographed smaller. Viewing the fitted head through
a real lens applies that taper twice. With `captureDistanceMm` in the recipe
the finished meshes are scaled about the optical axis in proportion to their
depth behind the pupils, so a camera at that distance sees the front view
again.

This runs on the packaged meshes. Masks, projections and expression solves
stay in the orthographic frame they were measured in.

A viewer adds morph targets linearly, so each vertex keeps the linear part of
the map at its rest position in every pose. Surfaces that close on each other
must share one map, or a sealed lid would open by a few hundredths of a
millimetre. Around each eye and the mouth the perspective is replaced by its
affine expansion: a scale plus a shear with depth. Globes, lashes, teeth and
tongue follow the map of the skin that touches them.
"""
from dataclasses import replace
import numpy as np
from base import ramp

# The depth behind the pupils is taken as it is up to LINEAR and levels off
# by SOFT more. The back of the head is not visible to the frontal camera.
LINEAR=70.
SOFT=20.
EYES=('Eye','Lashes','Lid margin')
ORAL=('Teeth','Gingiva','Tongue','Mouth')
# The corners lie behind the lip landmark. Width is scaled at their depth.
CORNERS=15.
LIPS=6.


class Lens:
    def __init__(self,origin,unit,distance,eyes=(),mouth=None):
        self.origin=np.asarray(origin,float)
        self.unit=float(unit)
        self.distance=float(distance)
        self.eyes=[self.affine(np.asarray(p,float),0.,0.) for p in eyes]
        self.mouth=None if mouth is None else self.affine(np.asarray(mouth,float),CORNERS,LIPS)

    def affine(self,at,across,along):
        """The projection linearised at a point: its centre, matrix and offset.

        The two depths may sit behind that point, in mm.
        """
        q=at-self.origin
        A=np.eye(3)
        c=np.zeros(3)
        for i,back in ((0,across),(1,along)):
            z=q[2]-back*self.unit
            A[i,i]-=z/(self.unit*self.distance)
            A[i,2]=-q[i]/(self.unit*self.distance)
            c[i]=q[i]*z/(self.unit*self.distance)
        return at,A,c

    def level(self,z):
        """Depth used at a height, and its derivative."""
        depth=-z/self.unit
        t=np.tanh(np.maximum(depth-LINEAR,0.)/SOFT)
        return np.minimum(depth,LINEAR)+SOFT*t,np.where(depth>LINEAR,1.-t*t,1.)

    def zones(self,v):
        for eye in self.eyes:
            # The outer canthus is further from the pupil than the inner one.
            x,y,z=((v-eye[0])/self.unit).T
            x=x*np.sign(eye[0][0]-self.origin[0])-2.
            yield ramp(1.4,1.,np.hypot(x/15.5,y/10.))*ramp(-40.,-22.,z),eye
        if self.mouth is not None:
            x,y,z=((v-self.mouth[0])/self.unit).T
            yield ramp(1.5,1.,np.hypot(x/30.,y/13.))*ramp(-70.,-40.,z),self.mouth

    def linear(self,v):
        """Matrix and offset about the origin for skin at each rest position."""
        q=v-self.origin
        depth,rate=self.level(q[:,2])
        A=np.tile(np.eye(3),(len(v),1,1))
        A[:,0,0]=A[:,1,1]=1.+depth/self.distance
        A[:,:2,2]=-q[:,:2]*(rate/(self.unit*self.distance))[:,None]
        c=np.zeros_like(q)
        c[:,:2]=-A[:,:2,2]*q[:,2,None]
        for w,(_,M,o) in self.zones(v):
            A+=(M-A)*w[:,None,None]
            c+=(o-c)*w[:,None]
        return A,c

    def rigid(self,name):
        """The shared map of a part that touches the skin, if it has one."""
        if name.startswith(EYES) and self.eyes:return self.eyes
        if name in ORAL and self.mouth is not None:return [self.mouth]

    def points(self,v):
        v=np.asarray(v,float)
        A,c=self.linear(v)
        out=np.einsum('nij,nj->ni',A,v-self.origin)+c+self.origin
        out[:,2]=v[:,2]
        return out

    def jacobian(self,v):
        e=1.e-3*self.unit
        return np.stack([(self.points(v+d)-self.points(v-d))/(2.*e) for d in np.eye(3)*e],2)

    def normals(self,v,n,J=None):
        """Inverse transpose of the local Jacobian."""
        J=self.jacobian(v) if J is None else J
        out=np.linalg.solve(J.transpose(0,2,1),np.asarray(n,float)[:,:,None])[:,:,0]
        return out/np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-12)

    def undo(self,v,n):
        """Exported points and normals back in the orthographic frame."""
        v=np.asarray(v,float)
        source=v.copy()
        for _ in range(40):source=source+v-self.points(source)
        normal=np.einsum('nji,nj->ni',self.jacobian(source),np.asarray(n,float))
        return source,normal/np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)

    def mesh(self,m):
        fixed=self.rigid(m.name)
        if fixed is None:
            A,c=self.linear(m.v)
            v=self.points(m.v)
        else:
            near=np.argmin([np.linalg.norm(m.v-at,axis=1) for at,_,_ in fixed],0)
            A=np.array([M for _,M,_ in fixed])[near]
            c=np.array([o for _,_,o in fixed])[near]
            v=np.einsum('nij,nj->ni',A,m.v-self.origin)+c+self.origin
        move=lambda d:np.einsum('nij,nj->ni',A,d)
        return replace(m,v=v,shapes={k:move(d) for k,d in m.shapes.items()},
                       custom_n=None if m.custom_n is None else self.normals(m.v,m.custom_n,None if fixed is None else A))


def lens(fit):
    distance=float(fit.cfg.get('captureDistanceMm',0.) or 0.)
    if not distance:return
    if not 400.<=distance<=10000.:raise ValueError('captureDistanceMm must be between 400 and 10000')
    eyes=np.array([p for p,_,_ in fit.eyes],float)
    span=np.linalg.norm(eyes[0]-eyes[1])
    mouth=fit.v[474] if hasattr(fit,'v') else None
    return Lens(eyes.mean(0),span/fit.cfg.get('pupilSpanMm',62.5),distance,eyes,mouth)
