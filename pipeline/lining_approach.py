"""Seat the lining before the open jaw or vowel reaches its final pose.

The jaw and the smile pass opposite sides of the rear cusp. Their early
approaches need different trajectories, even with the same final vowel.
Solve only within the support of the existing fold. Keep every knot of
the wet margin, the outer skin and all rigid surfaces fixed.
"""
import numpy as np
from scipy.stats import qmc

from buccal import exclusion
from lining_clearance import Clearance,paths
from voice_lining import inner_sweep,evaluate,Sweep,GAP_MM


STUDIES={
    '__liningLead_A':(('hinge',8),('hinge',9),('hinge',10),('jaw',8),('A',16),('surprise',17)),
    '__liningTurn_A':(('full.A',17),('full.A',19),('full.A',21),
                      ('stretch.A',16),('stretch.A',18),('laugh.A',17))
}


def choices(rail,delta,limit):
    """Reuse the fitted contour before trying a localised rise or lean."""
    side,_,nodes,u=rail
    main=delta['__lining_A'][nodes]
    arc=delta['__liningArc_A'][nodes]
    for strength in (1.,.945,.862,.81,.72,.68,.59,.5,.4):
        for swing in (.6,.39,.2,.08,.75,-.19):
            yield (main-arc*swing)*strength*limit[...,None]
    for row in qmc.Sobol(d=10,scramble=True,seed=59).random_base2(10):
        strength=.72+row[0]*.45
        swing=(row[1]-.12)*.93
        spring=(row[2]-.5)*.24
        rise=(row[3]-.41)*.32
        crest=25.8+row[4]*4.4
        span=2.85+row[5]*5.85
        lean=(row[6]-.5)*.085*(u-crest)
        across=np.array([.59+row[7]*.76,1.,.56+row[8]*.78])
        weight=np.exp(-.5*((u-crest)/span)**2)*strength*limit*across
        d=main-arc*swing
        d[...,0]-=side*(spring+lean)*main[...,2]
        d[...,1]+=(rise+lean*(row[9]-.48))*main[...,2]
        yield d*weight[...,None]


def fit(meshes,rails,pivots,key,steps=53):
    v,_,delta=meshes['Mouth']
    if '__lining_A' not in delta or '__liningArc_A' not in delta:return {}
    moving=[np.any(b!=0.,1) for k,b in delta.items() if k.endswith('_A') and k.startswith('__lining')]
    active=np.flatnonzero(np.logical_or.reduce(moving))
    if not len(active):return {}
    layers=list(inner_sweep(meshes,active,steps,lambda w:w.get(key,0.)))
    if not layers:return {}
    pinned=np.unique(np.concatenate([g.faces[b].ravel() for g,_,b in layers]))
    seq=paths(25)
    poses=[seq[k][i] for k,i in STUDIES[key]]
    weight=np.array([w.get(key,0.) for w in poses])
    changes=np.zeros_like(v)
    peak=Clearance(meshes,poses,np.column_stack([np.arange(len(poses))]*2),active,margin=GAP_MM)
    blocked=peak.test()
    for j,rail in enumerate(rails):
        _,_,nodes,u=rail
        near=[evaluate(meshes,rail,pivots(w)[j],w,8,replace_strip=True) for w in poses]
        fixed=np.isin(nodes,pinned)|~np.isin(nodes,active)
        limit=exclusion(u,np.isin(nodes,pinned))*(~fixed)
        if not limit.any() or not all(near):continue
        trial=np.zeros_like(peak.base)
        check=Sweep(layers,nodes)

        def read(mod):
            return np.array([f(c*mod,True) for c,f in zip(weight,near)])

        def score(mod):
            # The first four poses drive the solve. The others guard
            # against regressions as the mouth turns in another direction.
            val=np.array([near[k](weight[k]*mod) for k in range(4)])
            return float(val.sum()+.55*val[0]+.5*val.min()-.019*np.max(np.linalg.norm(mod,axis=2)))

        prior=score(changes[nodes])
        current=read(changes[nodes])
        ranked=[]
        for mod in choices(rail,delta,limit):
            trial[:,nodes]=weight[:,None,None,None]*mod
            if (peak.test(trial)&~blocked).any():continue
            q=score(mod)
            if q>prior+.8:ranked.append((q,mod))
        for _,mod in sorted(ranked,key=lambda p:-p[0])[:531]:
            if check.tests>100:break
            revised=read(mod)
            if (revised[:,0]>np.maximum(.04,current[:,0]+.013)).any():continue
            if check.accepts(mod[None]):
                if np.any(mod[fixed]):raise RuntimeError('Moved a pinned inner cheek triangle')
                changes[nodes]=mod
                break
    return {key:changes} if changes.any() else {}
