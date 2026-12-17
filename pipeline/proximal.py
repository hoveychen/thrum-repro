"""Close proximal contacts without merging two adjacent crowns.

Convex support planes between neighbours are stored in the arch frame.
Distances are in fitting millimetres. Each arch moves as one rigid array.
"""
import numpy as np
from base import ramp

def plane(p,q):
    # A tilted seating plane leaves room for a canted crown. The coarse
    # search followed by local refinements is reproducible across LODs.
    center=.5*(p.min(0)+p.max(0))
    delta=.5*(q.max(0)+q.min(0))-center
    yaw=np.arctan2(delta[2],delta[0])
    tilt=0.
    for cone in (.58,.119,.024,.0048):
        x,y=np.meshgrid(yaw+cone*np.linspace(-1,1,13),tilt+cone*np.linspace(-.65,.65,9))
        x,y=x.ravel(),y.ravel().clip(-.29,.29)
        axis=np.c_[np.cos(x)*np.cos(y),np.sin(y),np.sin(x)*np.cos(y)]
        F=p@axis.T;G=q@axis.T
        gap=G.min(0)-F.max(0)
        i=np.argmax(gap)
        yaw=x[i];tilt=y[i]
    return axis[i],gap[i]

def arrange(crowns,lower,diastema=0.):
    """Refine the two shoulders sharing each contact, retaining the centre
    and incisal edge. A signed plane separation proves that even the hidden
    proximal triangles cannot intersect across that contact.
    """
    raw=[t[0] for t,bottom in crowns if bottom==lower]
    p=raw[6::-1]+raw[7:]
    if len(p)!=14:raise ValueError('Expected seven teeth per quadrant')
    for j,(a,b) in enumerate(zip(p,p[1:])):
        direction,space=plane(a,b)
        wanted=.035 if j!=6 or lower else max(.045,diastema*.72)
        move=.5*np.clip(space-wanted,-2.14,1.22)
        for cloud,outward in ((a,direction),(b,-direction)):
            signed=cloud@outward
            span=np.ptp(signed)
            at=(signed.max()-signed)/span
            w=(1.-np.minimum(1.,at/.48))**1.53
            cloud+=np.outer(move*w,outward)
        if (b@direction).min()-(a@direction).max()<.012:
            raise ValueError(f'Adjacent crowns {j}, {j+1} need more space. Check arch width and alignment.')

