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

A viewer adds morph targets linearly, so each vertex keeps the scale of its
rest position in every pose. Surfaces that close on each other must share one
scale or a sealed lid would open by a few hundredths of a millimetre. The
eyes stay as fitted (their depth is the reference) and the lips, mouth lining
and teeth take the scale of the lip plane. Both regions blend into the skin.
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


class Lens:
    def __init__(self,origin,unit,distance,eyes=(),mouth=None):
        self.origin=np.asarray(origin,float)
        self.unit=float(unit)
        self.distance=float(distance)
        self.eyes=[np.asarray(p,float) for p in eyes]
        self.mouth=None if mouth is None else np.asarray(mouth,float)

    def level(self,z):
        depth=(self.origin[2]-z)/self.unit
        over=np.maximum(depth-LINEAR,0.)
        return np.minimum(depth,LINEAR)+SOFT*np.tanh(over/SOFT)

    def gain(self,v):
        """Scale about the axis for skin at a rest position."""
        depth=self.level(v[:,2])
        for eye in self.eyes:
            r=np.linalg.norm(v-eye,axis=1)/self.unit
            depth=depth*ramp(19.,32.,r)
        if self.mouth is not None:
            x,y,z=((v-self.mouth)/self.unit).T
            near=ramp(1.5,1.,np.hypot(x/36.,y/18.))*ramp(-70.,-40.,z)
            depth=depth+(self.level(self.mouth[2])-depth)*near
        return 1.+depth/self.distance

    def rigid(self,name):
        """The shared scale of a part that touches the skin, if it has one."""
        if name.startswith(EYES):return 1.
        if self.mouth is not None and name in ORAL:
            return 1.+float(self.level(self.mouth[2]))/self.distance

    def apply(self,v,g):
        out=np.array(v,float)
        out[:,:2]=self.origin[:2]+(out[:,:2]-self.origin[:2])*np.reshape(g,(-1,1))
        return out

    def points(self,v):
        v=np.asarray(v,float)
        return self.apply(v,self.gain(v))

    def slope(self,v):
        e=1.e-3*self.unit
        return np.stack([(self.gain(v+d)-self.gain(v-d))/(2.*e) for d in np.eye(3)*e],1)

    def jacobian(self,v,g=None):
        J=np.zeros((len(v),3,3))
        if g is None:
            g=self.gain(v)
            J[:,:2]=(v[:,:2]-self.origin[:2])[:,:,None]*self.slope(v)[:,None]
        J[:,0,0]+=g
        J[:,1,1]+=g
        J[:,2,2]=1.
        return J

    def normals(self,v,n,g=None):
        """Inverse transpose of the local Jacobian."""
        out=np.linalg.solve(self.jacobian(v,g).transpose(0,2,1),np.asarray(n,float)[:,:,None])[:,:,0]
        return out/np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-12)

    def undo(self,v,n):
        """Exported points and normals back in the orthographic frame."""
        v=np.asarray(v,float)
        source=v.copy()
        for _ in range(30):source=self.apply(v,1./self.gain(source))
        normal=(self.jacobian(source).transpose(0,2,1)@np.asarray(n,float)[:,:,None])[:,:,0]
        return source,normal/np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)

    def mesh(self,m):
        fixed=self.rigid(m.name)
        g=self.gain(m.v) if fixed is None else np.full(len(m.v),fixed)
        shapes={}
        for k,d in m.shapes.items():
            shapes[k]=np.array(d,float)
            shapes[k][:,:2]*=g[:,None]
        return replace(m,v=self.apply(m.v,g),shapes=shapes,
                       custom_n=None if m.custom_n is None else self.normals(m.v,m.custom_n,None if fixed is None else g))


def lens(fit):
    distance=float(fit.cfg.get('captureDistanceMm',0.) or 0.)
    if not distance:return
    if not 400.<=distance<=10000.:raise ValueError('captureDistanceMm must be between 400 and 10000')
    eyes=np.array([p for p,_,_ in fit.eyes],float)
    span=np.linalg.norm(eyes[0]-eyes[1])
    mouth=fit.v[474] if hasattr(fit,'v') else None
    return Lens(eyes.mean(0),span/fit.cfg.get('pupilSpanMm',62.5),distance,eyes,mouth)
