"""Seat the side wall beside the back teeth in an open smile.

The outer cheek follows the moving mouth corner. Transferring that entire
excursion behind the lip can open a sightline past the last molar to the
pharynx. Move only the inner lining that can support such a sightline.
Use the actual arch on each side, preserving the lip turn and the dental
surfaces. All lengths are in the same model millimetres as the mouth fit.
"""
import numpy as np
from scipy.ndimage import maximum_filter1d,gaussian_filter1d
from base import ramp
from lining_clearance import CORRIDOR,Clearance,intervals,smile_paths

RATE=10


def side_wall(poses,rail,center,span):
    """Return a transverse proposal relative to this smile's dental arch."""
    side,band,nodes,_=rail
    v=poses['Mouth'][0]
    teeth=np.vstack([poses[k][0] for k in ('Teeth','Gingiva')])
    length=center[2]-teeth[:,2].min()
    if length<=span:return np.zeros(len(v))
    # A running outer envelope bridges individual cusps and gaps in
    # tessellation. Keep the lining behind the lip turn, tapering to zero
    # at the last tooth so that the floor and throat stay undisturbed.
    pitch=span/7.
    columns=np.arange(0.,-teeth[:,2].min()+2*pitch,pitch)
    peak=np.zeros(len(columns))
    at=np.clip(np.rint(-teeth[:,2]/pitch).astype(int),0,len(columns)-1)
    np.maximum.at(peak,at,side*teeth[:,0])
    arch=gaussian_filter1d(maximum_filter1d(peak,5),1.)
    x,y,z=v.T
    gap=side*x-np.interp(-z,columns,arch)
    depth=center[2]-z
    gate=ramp(span/4.,span,depth)*ramp(length,length/2.,depth)
    gate*=ramp(2.5*span,.75*span,abs(y-center[1]))*ramp(.68,1.,side*x/arch.max())
    gate[band]=0.
    gate[nodes]=0.
    return gate*np.maximum(gap-.5*pitch,0.)


def exposure(poses,center,side,span,rate=RATE):
    """Track rays that pass all the way behind the last tooth."""
    from buccal import camera
    image=camera(poses,center,side,False,rate)
    if image is None:return
    project,arc,front,fields,opening=image
    back=poses['Teeth'][0][:,2].min()-center[2]
    band=opening&((np.arange(front.shape[1])/rate-27.)>arc[:,1].max()-span)
    behind=band&(fields['Mouth']==front)&(front<back)
    teeth=band&((fields['Teeth']==front)|(fields['Gingiva']==front))
    v,t=poses['Mouth']
    def measure(shift):
        moved=v.copy()
        moved[:,0]-=side*shift
        z=project(moved,t)
        return (np.count_nonzero(behind&(z<back))/rate**2,
                np.count_nonzero(teeth&(z>front))/rate**2)
    return behind.sum()/rate**2,measure


def propose(poses,rail,center,span):
    """Choose the least occluding return among the supported positions."""
    checked=exposure(poses,center,rail[0],span)
    if checked is None:return
    opening,measure=checked
    # A one-pixel error across part of a posterior crown can look like
    # a gap. Leave a smaller signal or an already backed corner alone.
    uncertainty=span/(2.*RATE)
    if opening<=uncertainty:return
    move=side_wall(poses,rail,center,span)
    best=opening
    chosen=None
    for gain in np.linspace(.05,1.,20):
        trial=move*gain
        deep,covered=measure(trial)
        if covered>uncertainty:continue
        loss=deep+covered
        if loss<best and loss+uncertainty<opening:
            best=loss
            chosen=trial
    if chosen is None:return
    return chosen,opening,measure,uncertainty


def conflicts(meshes,ids,frames,links,shift):
    """Locate vertices of every interfering triangle over active intervals.

    Test the whole smile pair at once. The support includes only changes
    on the inner wall. An existing contact pins the entire triangle.
    """
    touched=np.zeros(len(shift[0]),bool)
    fixed=np.zeros_like(touched)
    for start in range(0,len(links),137):
        part,pairs=intervals(frames,links,slice(start,start+137))
        guard=Clearance(meshes,part,pairs,ids,margin=.014)
        locks=guard.test().any(0)
        fixed[guard.faces[locks]]=True
        motion=np.asarray([[w.get(k,0.) for k in CORRIDOR] for w in part])@shift
        delta=np.zeros_like(guard.base)
        delta[:,:,0]=motion
        hits=guard.test(delta).any(0)&~locks
        touched[guard.faces[hits]]=True
        del guard
    return fixed,touched


def fit(meshes,rails,pivots,span,steps=53):
    """Fit either side independently and test their joint motion."""
    from articulation import pose_weights
    v,t,_=meshes['Mouth']
    shift=np.zeros((len(CORRIDOR),len(v)))
    accepted=[]
    for i,k in enumerate(CORRIDOR):
        w=pose_weights()[k.removeprefix('__buccal_')]
        base={key:(p+sum(u*d[a] for a,u in w.items() if a in d),tri)
              for key,(p,tri,d) in meshes.items()}
        for rail,center in zip(rails,pivots(w)):
            result=propose(base,rail,center,span)
            if result is None:continue
            move,opening,measure,uncertainty=result
            ids=move>0.
            shift[i,ids]=-rail[0]*move[ids]
            accepted.append((i,rail[0],ids,opening,measure,uncertainty))
    if not accepted:return {}
    frames,links,_=smile_paths(steps)
    if not len(links):raise ValueError('Missing smile contacts')
    for iteration in range(6):
        ids=np.flatnonzero(np.any(shift,axis=0))
        if not len(ids):return {}
        fixed,hit=conflicts(meshes,ids,frames,links,shift)
        again=np.any((fixed|hit)[ids])
        if again:
            shift[:,fixed]=0.
            # Retract the interfering patch with a soft transition to its
            # neighbours. Keep both smile endpoints on the same trajectory.
            if hit.any():
                near=np.unique(t[hit[t].any(1)])
                shift[:,near]*=.8
                shift[:,hit]*=.65 if iteration<3 else 0.
        for i,side,mask,opening,measure,uncertainty in accepted:
            if not np.any(shift[i,mask]):continue
            deep,covered=measure(np.where(mask,-side*shift[i],0.))
            if covered>uncertainty or deep+covered+uncertainty>=opening:
                shift[i,mask]=0.
                again=True
        if not again:
            result={}
            for k,dx in zip(CORRIDOR,shift):
                if not dx.any():continue
                result[k]=np.zeros_like(v)
                result[k][:,0]=dx
            return result
    # The original wall stays eligible if no continuously clear placement
    # can be demonstrated. Never export the last untested adjustment.
    return {}
