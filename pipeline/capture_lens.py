"""Undo the perspective a frontal photograph carries into an orthographic fit.

Every capture is fitted as an orthographic view. A front view redrawn from a
portrait keeps the taper of the portrait lens: the jaw, temples and crown lie
behind the eyes and were photographed smaller. Viewing the fitted head through
a real lens applies that taper twice. With `captureDistanceMm` in the recipe
the finished meshes are scaled about the optical axis in proportion to their
depth behind the pupils, so a camera at that distance sees the front view
again.

This runs on the packaged meshes. Masks, projections and expression solves
stay in the orthographic frame they were measured in. The map is continuous
and one to one, so surfaces that were clear of each other stay clear.
"""
from dataclasses import replace
import numpy as np

# The depth behind the pupils is taken as it is up to LINEAR and levels off
# by SOFT more. The back of the head is not visible to the frontal camera.
LINEAR=70.
SOFT=20.


class Lens:
    def __init__(self,origin,unit,distance):
        self.origin=np.asarray(origin,float)
        self.unit=float(unit)
        self.distance=float(distance)

    def gain(self,z):
        """Scale about the axis and its derivative along z."""
        depth=(self.origin[2]-z)/self.unit
        over=np.maximum(depth-LINEAR,0.)
        t=np.tanh(over/SOFT)
        value=1.+(np.minimum(depth,LINEAR)+SOFT*t)/self.distance
        slope=np.where(depth>LINEAR,1.-t*t,1.)
        return value,-slope/(self.distance*self.unit)

    def points(self,v):
        v=np.asarray(v,float)
        g,_=self.gain(v[:,2])
        out=v.copy()
        out[:,:2]=self.origin[:2]+(v[:,:2]-self.origin[:2])*g[:,None]
        return out

    def normals(self,v,n):
        """Inverse transpose of the local Jacobian."""
        g,d=self.gain(v[:,2])
        out=np.array(n,float)
        out[:,:2]/=g[:,None]
        out[:,2]-=((v[:,:2]-self.origin[:2])*d[:,None]*out[:,:2]).sum(1)
        return out/np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-12)

    def undo(self,v,n):
        """Exported points and normals back in the orthographic frame."""
        g,d=self.gain(v[:,2])
        source=np.array(v,float)
        source[:,:2]=self.origin[:2]+(v[:,:2]-self.origin[:2])/g[:,None]
        normal=np.array(n,float)
        normal[:,2]+=((source[:,:2]-self.origin[:2])*d[:,None]*normal[:,:2]).sum(1)
        normal[:,:2]*=g[:,None]
        return source,normal/np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)

    def mesh(self,m):
        v=self.points(m.v)
        return replace(m,v=v,shapes={k:self.points(m.v+d)-v for k,d in m.shapes.items()},
                       custom_n=None if m.custom_n is None else self.normals(m.v,m.custom_n))


def lens(fit):
    distance=float(fit.cfg.get('captureDistanceMm',0.) or 0.)
    if not distance:return
    if not 400.<=distance<=10000.:raise ValueError('captureDistanceMm must be between 400 and 10000')
    eyes=np.array([p for p,_,_ in fit.eyes],float)
    span=np.linalg.norm(eyes[0]-eyes[1])
    return Lens(eyes.mean(0),span/fit.cfg.get('pupilSpanMm',62.5),distance)
