"""Preserve the cheek beneath the last tooth as the jaw takes over from speech.

The vowel and the free opening can each be correct while the path
between them leaves a gap. Adjust the inward swing of the hinge, then
the base of the vowel with an equal and opposite change at its peak.
Neither refinement changes the smile or the fully open endpoints.
"""
import numpy as np
from scipy.stats import qmc

from base import ramp
from buccal import exclusion
from lining_clearance import Clearance,active_paths,channels,paths
from voice_lining import evaluate,support,Sweep,GAP_MM,inner_sweep


def candidates(rail,allow,delta):
    """Gently displace a short part of the existing fold, inside its support."""
    side,_,nodes,u=rail
    fold=delta['__lining_hinge'][nodes]
    voice=delta['__lining_A'][nodes]
    crest=np.maximum(fold[...,2],voice[...,2])
    weights=ramp(.015,1.05,crest)*allow*ramp(20.,22.,u)*ramp(33.,31.,u)
    for p in qmc.Sobol(d=7,scramble=True,seed=139).random_base2(10):
        knot=23.9+p[0]*6.4
        span=.59+p[1]*3.26
        lift=(p[2]-.5)*3.
        lead=.08+p[3]*1.98
        push=(p[4]-.42)*1.95+.49*lead
        across=np.array([.5*p[5]-.08,1.,.53*p[6]-.06])
        offset=np.exp(-.5*((u-knot)/span)**2)*weights*across
        yield offset[...,None]*np.array([-side*push,lift,lead])


def edge(rail,allow,delta):
    """Truncate the spatial basis at the boundary of the existing vowel."""
    side,_,nodes,u=rail
    main=delta['__lining_A'][nodes]
    touched=np.linalg.norm(main,axis=2)
    f=ramp(.05,.87,touched)*allow
    for row in qmc.Sobol(d=9,scramble=True,seed=278).random_base2(11):
        center=23.+row[0]*7.3
        sigma=.41+row[1]*2.05
        lift=(row[2]-.37)*1.98
        advance=(row[3]-.12)*1.47
        push=(row[4]-.42)*1.36+.44*advance+lift*(row[5]-.5)*.8
        across=np.array([.52*row[6]-.085,1.,.51*row[7]-.082])
        band=np.exp(-.5*((u-center)/sigma)**2)*f*across
        yield (.046+.76*row[8]**2)*band[...,None]*np.array([-side*push,lift,advance])


def gain(w):
    return w.get('__lining_A',0.)-w.get('__liningEnd_A',0.)


def optimize(meshes,rails,pivots,steps,*,vowel):
    v,_,d=meshes['Mouth']
    if '__lining_A' not in d:return {}
    if vowel:
        key,tail='__lining_A','__liningEnd_A'
        active=np.flatnonzero(np.any(d[key]!=0.,1))
        if not len(active):return {}
        # Cover the hand-off from the early rise, including the first
        # interval where the arch carries most of the opening on its own.
        poses=[w for w in paths(25)['hinge'] if gain(w)>.0 and
               .35<=w.get('jawOpen',0.)<.88]
        if not poses:return {}
        coeff=np.array([gain(w) for w in poses])
        sample,cap,penalty,final=edge,350,.16,.092
        tolerance,depth=.036,2.25
    else:
        fold,key=channels('hinge')
        if fold not in d or key not in d:return {}
        poses=paths(25)['hinge'][14:24]
        coeff=np.array([w[key] for w in poses])
        sample,cap,penalty,final=candidates,85,.014,.018
        tolerance,depth=.022,2.4
    corrections=np.zeros_like(v)
    layers=None
    for i,rail in enumerate(rails):
        _,_,nodes,u=rail
        near=[evaluate(meshes,rail,pivots(w)[i],w,8,replace_strip=True,row_width=vowel) for w in poses]
        if not all(near):continue
        zeros=np.zeros((*nodes.shape,3))
        base=np.array([f(zeros,True) for f in near])
        if base[:,0].max()<tolerance and base[:,1].min()>depth:continue
        if vowel:
            if layers is None:
                layers=list(inner_sweep(meshes,active,steps,gain,stride=9,jump=.15))
        else:
            active=support(nodes,u)
            frames,links,_=active_paths(['hinge'],steps)
            guard=Clearance(meshes,frames,links,active,margin=GAP_MM)
            weights=np.array([[w.get(key,0.)] for w in frames])
            layers=[(guard,weights,guard.test().any(0))]
        if not layers:continue
        fixed=np.isin(nodes,np.concatenate([g.faces[b].ravel() for g,_,b in layers]))
        limit=exclusion(u,fixed)
        if not limit.any():continue
        sweep=Sweep(layers,nodes)
        # Discard collisions at the two weakest poses before considering
        # the remaining frames. Rank by the worst view and the mean.
        def loss(values):
            return 4.*values[:,0]+np.maximum(0.,depth-values[:,1])
        probe=np.argsort(-loss(base) if vowel else -base[:,0])[:2]
        partial=Clearance(meshes,[poses[j] for j in probe],np.array([[0,0],[1,1]]),
                          active,margin=GAP_MM)
        blocked=partial.test()
        trial=np.zeros_like(partial.base)
        def scores(step,subset):
            vals=[near[j](step*coeff[j]) for j in subset]
            score=min(vals)+.5*np.mean(vals)
            if vowel:
                reads=np.array([near[j](step*coeff[j],True) for j in subset])
                score-=2.*loss(reads).max()
            return score

        score=scores(zeros,probe)
        top=[]
        for mod in sample(rail,limit,d):
            trial[:,nodes]=coeff[probe,None,None,None]*mod
            if (partial.test(trial)&~blocked).any():continue
            val=scores(mod,probe)-penalty*np.max(np.linalg.norm(mod,axis=2))
            if val>score:top.append((val,mod))
        ranking=[]
        for _,mod in sorted(top,key=lambda r:-r[0])[:cap]:
            observed=np.array([f(mod*w,True) for f,w in zip(near,coeff)])
            if np.any(observed[:,0]>np.maximum(.024,base[:,0]+.003)):continue
            if np.any(observed[:,1]<np.minimum(2.4,base[:,1])):continue
            if vowel:
                if loss(observed).max()>loss(base).max()-.003:continue
            elif observed[:,0].max()>base[:,0].max()-.003:continue
            score=scores(mod,range(len(poses)))
            if score<-12.:continue
            value=score-final*np.max(np.linalg.norm(mod,axis=2))-2.*observed[:,0].max()
            ranking.append((value,mod))
        for _,mod in sorted(ranking,key=lambda r:-r[0]):
            if sweep.accepts(mod[None]):
                if np.any(mod[fixed]):raise RuntimeError('Moved a pinned inner cheek triangle')
                corrections[nodes]=mod
                break
    if not corrections.any():return {}
    result={key:d[key]+corrections}
    if vowel:result[tail]=d.get(tail,0.)-corrections
    return result


def fit(meshes,rails,pivots,steps=53):
    """Follow the hinge between 56 and 92 percent of its opening."""
    return optimize(meshes,rails,pivots,steps,vowel=False)


def seat(meshes,rails,pivots,steps=53):
    """Seat the returning lip where it first passes the back molars."""
    return optimize(meshes,rails,pivots,steps,vowel=True)
