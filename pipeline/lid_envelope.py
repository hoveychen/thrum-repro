"""Adapt closed lid travel to the actual globe and protect the cheek fold."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, distance_transform_edt
from scipy.spatial.transform import Rotation
from base import triangles,ramp,unit


def reserve(pos,radius,gaze):
    """Radial deficit for a closed polyline including its chord midpoints.

    The eye generator uses a sphere with a 1.25 mm cap along the gaze
    axis. Bound that cap in radial coordinates as the globe rotates.
    """
    def depth(p):
        r=np.linalg.norm(p,axis=1)
        return radius+1.25*ramp(.842,1.,unit(p)@gaze)-r
    mid=depth((pos[:-1]+pos[1:])*.5)
    return np.maximum.reduce([depth(pos),np.r_[mid,0.],np.r_[0.,mid]])


def ordered_lift(points,amount,sign):
    """Keep the original order of the eyelid knots near both corners.

    A radial shift can move an interior knot past the canthus. Propagate
    the lateral component outwards, including across near-tangent ends.
    No point moves back into the globe and both arcs use this same field.
    """
    curve=amount[:,None]*unit(points)
    dx=curve[:,0]*sign
    curve[:,0]=sign*(np.maximum.accumulate(np.maximum(dx,0.))+
                     np.minimum.accumulate(np.minimum(dx,0.)[::-1])[::-1])
    return curve


def close(fit,mesh,ids,center,radius,side,up,low,merge):
    """Advance the blink only where the cornea reaches the joining curve."""
    from character_fit import value
    yaw,pitch=np.radians(value(fit,'eyes.focus',[0.,np.degrees(.016)]))
    sign=np.sign(center[0])
    key='eyeBlink'+side
    seam=ids[0]
    closed=(mesh.v[seam]+mesh.shapes[key][seam]-center)*100.
    # Both sides of the contact line must move by the same vector, even
    # at the two extra knots of the lower arc.
    mid=lambda p:.5*(p[up]+p[-low])
    needed=np.zeros(len(up))
    for k,dx,dy in [('',0.,0.),('Out',.28,0.),('In',-.28,0.),('Down',0.,.21),('Up',0.,-.21)]:
        posed=closed if not k else closed+mesh.shapes['eyeLook'+k+side][seam]*100.
        axis=Rotation.from_euler('XYZ',[dy-pitch,yaw+sign*(dx-.022),0.]).as_matrix()[:,2]
        needed=np.maximum(needed,reserve(mid(posed),100.*radius[0],axis))
    if not needed.any():return 0.
    # Carry the whole folded tarsus together. A sharp step between the
    # rim and its return can make the two surfaces change places.
    amount=gaussian_filter1d(maximum_filter1d(needed,5),2.,mode='nearest')
    change=merge(ordered_lift(mid(closed),amount,sign))
    falloff=ramp(20.,8.,np.arange(len(ids)))
    mesh.shapes[key][ids]+=.01*falloff[:,None,None]*change
    return float(np.linalg.norm(change,axis=1).max())


def limit_volume(mesh,center,side,ids,channel,offset):
    """Keep normal-derived depth from folding the moving lower eyelid.

    The lash edge fixes the closure independently. Sweep the additional
    curvature on the full strip before accepting it. Backtrack only the
    new depth near a new contact, preserving every previously clear arc.
    """
    from lid_return import paths,positions
    from swept import contacts
    if not np.any(offset):return offset,{}
    region=np.zeros(len(mesh.v),bool)
    region[ids]=True
    tri=triangles(mesh.f)
    active=tri[region[tri].any(1)]
    active_ids,rev=np.unique(active,return_inverse=True)
    t=rev.reshape(-1,3)
    weights,segments,_=paths(side)
    factors=np.array([w.get(channel,0.) for w in weights])
    seg=segments[factors[segments].max(1)>0.]
    if not len(seg):return offset,{}
    rest=(mesh.v[active_ids]-center)*100.
    delta={k:m[active_ids]*100. for k,m in mesh.shapes.items() if m[active_ids].any()}
    base=positions(rest,delta,weights)
    idx=np.searchsorted(active_ids,ids)
    def test(d,cases):
        sample=base.copy()
        sample[:,idx,2]+=factors[:,None,None]*d
        return contacts(sample,t,cases)
    hits=test(offset,seg)
    if not hits.any():return offset,{}
    before=contacts(base,t,seg)
    added=hits&~before
    if not added.any():return offset,{}
    guard=np.zeros(len(rest),bool)
    guard[t[added.any(0)]]=True
    # Support the transition across the adjacent subdivision rings.
    fade=ramp(5.,1.,distance_transform_edt(~guard[idx]))
    record=dict(newIntervals=int(added.any(1).sum()))
    for local in (fade,1.):
        for fraction in (.25,.5,.75,1.):
            proposed=offset*(1.-local*fraction)
            watch=added.any(1)
            if np.any(test(proposed,seg[watch])&~before[watch]):continue
            if np.any(test(proposed,seg)&~before):continue
            record['changeMm']=float(np.max(abs(proposed-offset)))
            return proposed,record
    return np.zeros_like(offset),record
