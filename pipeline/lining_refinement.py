"""Resolve a lip return against its neighbours over the entire motion.

The endpoints can fit on their own and still pass through each other or
a tooth in a mixture. Keep the public controls unchanged. All adjustments
here are on the inside of the lip and use model millimetres.
"""
import numpy as np
from base import ramp
from lining_clearance import channels


def coefficients(frames,keys):
    indices=[k for key in keys for k in channels(key)]
    return np.array([[w.get(k,0.) for k in indices] for w in frames])


def recover(guard,frames,batches,rail,locked,keys):
    """Rescue paired openings when every shortlisted transition collided.

    Try a common displacement for both poses first. Otherwise pull back
    only the small neighbourhood of each swept contact. A shortened fold
    still has to support the corner in both projections after export.
    """
    _,_,nodes,where=rail
    weight=coefficients(frames,keys)
    trial=np.zeros_like(guard.base)

    def collision(bundle):
        trial[:,nodes]=(weight@bundle.reshape(4,-1)).reshape((len(weight),)+bundle.shape[1:])
        return guard.test(trial)&~locked

    a,b=[np.stack(row[0][1:]) for row in batches]
    for pose in (a,b,(a+b)*.5):
        common=np.concatenate((pose,pose))
        if not collision(common).any():return common
    for first,second,amount in ((0.,0.,1.),(.14,.14,.7),(.31,.31,.0),(.07,.53,.42),(.57,.06,1.)):
        a,b=[row[int((len(row)-1)*fraction)] for row,fraction in zip(batches,(first,second))]
        shifts=np.array([a[1],a[2]*amount,b[1],b[2]*amount])
        scale=np.ones_like(where)
        for _ in range(10):
            candidate=shifts*scale[None,:,:,None]
            flags=collision(candidate)
            if not flags.any():return candidate
            hit=np.isin(nodes,guard.vertices(flags))
            if not hit.any():break
            distance=np.min(abs(where[...,None]-where[hit]),axis=-1)
            scale*=.61+.39*ramp(0.,2.3,distance)
            scale[scale<.095]=0.
    return None


def steer(guard,frames,choices,nodes,locked,keys,seed):
    """Move a crest around a cusp without changing the paired opening.

    Try earlier and later motion along the depth, lateral and vertical
    components of the adjustment. Recheck mixed intervals on each update.
    A cached witness can reject a collision, never certify clearance.
    """
    weight=coefficients(frames,keys)
    move=np.zeros_like(guard.base)
    answer=seed.copy()
    timing=((0.,0.,0.),(-.28,-.32,-.28),(.16,.24,.18),(.37,-.35,.17),
            (-.32,.42,-.22),(.44,.45,.44),(-.57,-.56,-.56),(.0,-.69,.0),(.0,.0,-.52))
    for j in (0,1):
        axis=2*j
        pairs=[]
        count=0
        # The unchanged candidate is last and has passed every interval.
        for _,shift,swing in choices[j][:-1]:
            different=shift-answer[axis]
            if np.linalg.norm(different)<.01:continue
            for change in timing:
                candidate=answer.copy()
                candidate[axis]=shift
                candidate[axis+1]=swing+different*change
                d=candidate.reshape(4,-1)
                if any(query(coeff@d) for query,coeff in pairs):continue
                move[:,nodes]=(weight@d).reshape((len(weight),)+candidate.shape[1:])
                flags=guard.test(move)&~locked
                if not flags.any():
                    answer=candidate
                    break
                count+=1
                if count>25:break
                steps=np.flatnonzero(flags.any(1))
                for idx in np.unique([steps[0],steps[-1],steps[len(steps)//2],flags.sum(1).argmax()]):
                    ends=guard.links[idx]
                    layer=guard.interval(*ends)
                    test=layer.witness(nodes,locked)
                    if test is not None:pairs.insert(0,(test,weight[ends]))
                del pairs[24:]
            else:continue
            break
    return answer
