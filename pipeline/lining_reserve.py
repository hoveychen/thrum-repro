"""Free a pinned inner cheek knot only after resolving a near contact.

A tooth just inside the fitting margin in one blend can freeze an entire
strip in unrelated poses. Deep contacts belong to the original mouth and
stay pinned. For a graze, try a minute outward movement of the interior
in the contributing pose. A contact needs a second, bounded test that
clears the whole patch in motion. Nothing on the wet edge moves.
"""
import numpy as np
from base import ramp
from lining_clearance import Clearance,active_paths,channel_paths,intervals,paths
from voice_lining import GAP_MM,KEYS,evaluate,support


def isolated(tri,close,contact):
    """Separate grazes from actual contact patches and their neighbours."""
    near=close.any(0)
    if not near.any():return near
    pinned=contact.any(0)
    while True:
        touch=near&np.isin(tri,np.unique(tri[pinned])).any(1)
        if not (touch&~pinned).any():return near&~pinned
        pinned|=touch


def driver(samples,available):
    """A reserve must have leverage at both ends of every tight interval."""
    strengths={k:min(f.get(k,0.) for f in samples) for k in sorted(available)}
    if not strengths:return
    key=max(strengths,key=strengths.get)
    if strengths[key]>=.5:return key


def patches(tri,close):
    """Split by shared vertex, across the entire trajectory."""
    remaining=close.any(0)
    while remaining.any():
        group=np.zeros_like(remaining)
        group[remaining.argmax()]=True
        while True:
            more=remaining&np.isin(tri,np.unique(tri[group])).any(1)
            if not (more&~group).any():break
            group|=more
        remaining&=~group
        yield group


def full_band(nodes,u):
    """Include the last *interpolated* sample on each buccal edge.

    The vowel fold stops one row short of the end of the subdivision.
    A tooth can intersect the triangle spanning that last row. Moving a
    subset of its corners can leave the intersection in the next triangle.
    Both original edge endpoints remain fixed.
    """
    from buccal import FRACTIONS
    if nodes.shape[1]!=len(FRACTIONS)-1 or not (np.diff(nodes,axis=1)==1).all():
        raise ValueError('Unexpected inner lip subdivision')
    step=(u[:,-1]-u[:,0])/(FRACTIONS[-2]-FRACTIONS[0])
    return np.c_[nodes,nodes[:,-1]+1],np.c_[u,u[:,-1]+step*(FRACTIONS[-1]-FRACTIONS[-2])]


def adjust(meshes,rail,steps):
    """Return a change only if every affected interval clears the margin."""
    side,_,nodes,u=rail
    active=support(nodes,u)
    _,_,shapes=meshes['Mouth']
    frames,links,names=active_paths(['A'],steps)
    guard=Clearance(meshes,frames,links,active,margin=GAP_MM)
    close=guard.test()
    if not close.any():return
    guard.margin=0.
    tri=guard.faces
    graze=isolated(tri,close,guard.test())
    del guard
    poses={'__'+k for k in paths(steps)}&shapes.keys()
    attempts=[(False,graze)] if graze.any() else []
    attempts.extend((True,group) for group in patches(tri,close&~graze))
    for contact,target in attempts:
        blocked=np.flatnonzero(close[:,target].any(1))
        ids=links[blocked]
        key=driver([frames[i] for i in np.unique(ids)],poses)
        if not key:continue
        touching=np.isin(nodes,tri[target])&np.isin(nodes,active)
        if not touching.any():continue
        controls,where=full_band(nodes,u) if contact else (nodes,u)
        # A patch touching the seal or reaching beyond the subdivision
        # belongs to the underlying oral anatomy and must stay pinned.
        if contact and not np.isin(tri[target],support(controls,where)).all():continue
        change=clear(meshes,steps,key,side,controls,where,np.median(u[touching]),
                     tri[target],tri[close.any(0)&~target],contact,{names[i] for i in blocked})
        if change is not None:return key,controls,change


def clear(meshes,steps,key,side,nodes,u,center,faces,pinned,contact,blocked):
    """Use a local bound and the entire channel, including inactive vowels."""
    active=support(nodes,u)
    weight=ramp(2.,0.,abs(u-center))*np.isin(nodes,active)
    weight*=~np.isin(nodes,pinned)
    if not weight.any():return
    candidates=[GAP_MM*size*weight[...,None]*np.array([side,0.,front])
                for size in (1.,2.,3.) for front in (1.,0.)]
    if contact:
        # Allow at most one neutral subdivision interval, scaled by the
        # observed local wall thickness. Search neighbouring directions
        # on the dental arch. A failure at this scale leaves the patch fixed.
        v=meshes['Mouth'][0][nodes[weight.any(1)]]
        room=np.median(np.linalg.norm(np.diff(v,axis=1),axis=2))
        directions=np.array([[side,0.,0.],[side,0.,1.],[side,-1.,0.],[side,-1.,1.]])
        directions/=np.linalg.norm(directions,axis=1,keepdims=True)
        candidates=[weight[...,None]*axis*amt for amt in np.linspace(.25*room,room,4)
                    for axis in directions]
    # The selected pose may influence additional directions and speech
    # frames where the original open-vowel guard was inactive.
    frames,links,names=channel_paths([key],steps)
    # Reject at the known contacts first. The remainder still has to
    # pass, including entry and exit where only one endpoint is active.
    near=np.array([k in blocked for k in names],bool)
    for group_ids in (np.flatnonzero(near),np.flatnonzero(~near)):
        for start in range(0,len(group_ids),256):
            seq,pairs=intervals(frames,links,group_ids[start:start+256])
            candidates=check(meshes,seq,pairs,active,faces,weight,nodes,key,candidates)
            if not candidates:return
    return candidates[0]


def check(meshes,seq,pairs,active,faces,weight,nodes,key,candidates):
    group=Clearance(meshes,seq,pairs,active,margin=GAP_MM)
    before=group.test()
    # Identify by vertex indices, independent of the frame batch.
    nearby=np.isin(group.faces,faces).any(1)
    moved=np.isin(group.faces,nodes[weight>0]).any(1)
    coeff=np.asarray([f.get(key,0.) for f in seq])
    trial=np.zeros_like(group.base)
    keep=[]
    for change in candidates:
        trial[:,nodes]=coeff[:,None,None,None]*change
        after=group.test(trial)
        if (after&~before).any() or after[:,nearby|moved].any():continue
        # Leave one fitting margin of working room around the
        # released knot. Merely touching the acceptance boundary
        # leaves the strip unable to start its inward turn.
        if nearby.any():
            group.margin=2.*GAP_MM
            blocked=group.test(trial)[:,nearby].any()
            group.margin=GAP_MM
            if blocked:continue
        keep.append(change)
    return keep


def fit(meshes,rails,pivots,steps=53):
    """Retry a missing open fold. Never trade away an existing one."""
    import voice_lining
    prior=voice_lining.fit(meshes,rails,pivots,steps)
    v,t,ds=meshes['Mouth']
    vowel=paths(steps)['A'][-1]
    zero=np.zeros_like(v)
    for j,rail in enumerate(rails):
        nodes=rail[2]
        if prior.get(KEYS[0],zero)[nodes].any():continue
        quality=evaluate(meshes,rail,pivots(vowel)[j],vowel,replace_strip=True,row_width=True)
        if not quality:continue
        missing,width,_=quality(zero[nodes],True)
        if missing<.03 and width>=2.25:continue
        change=adjust(meshes,rail,steps)
        if change is None:continue
        key,controls,delta=change
        updated=prior.get(key,ds[key]).copy()
        updated[controls]+=delta
        attempt={**meshes,'Mouth':(v,t,{**ds,key:updated})}
        new=voice_lining.fit(attempt,rails,pivots,steps,only=j)
        if not new.get(KEYS[0],zero)[nodes].any():continue
        prior[key]=updated
        for k,motion in new.items():
            prior.setdefault(k,zero.copy())[nodes]=motion[nodes]
    return prior
