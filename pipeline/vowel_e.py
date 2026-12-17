"""Support the shallow opening for the spread E vowel.

An exposed rear tooth can block a ray at the corner while a slit stays
open below it. Seat a short rise of the lower lining behind the cusp.
Use the same front and profile projections and moving clearance tests
as the open vowel. The skin, lip seam and teeth stay fixed.
"""
import numpy as np
from scipy.stats import qmc

from base import ramp
from buccal import exclusion
from lining_clearance import Clearance,channels,paths
from voice_lining import banks,evaluate,refine,support,Sweep,GAP_MM


def shapes(rail,limit):
    side,_,_,u=rail
    # Move the inner crest more than its neighbours across the fold.
    # Its ends remain on the existing medial wall.
    for row in qmc.Sobol(d=13,scramble=True,seed=171).random_base2(12):
        crest=29.1+row[0]*3.65
        span=.48+row[1]*2.33
        taper=ramp(23.1+row[2]*4.3,29.,u)*ramp(34.85-row[3]*1.3,32.24,u)
        height=1.98+row[4]*4.54
        amp=np.exp(-.5*((u-crest)/span)**2)*height*limit*taper
        tilt=-.33+row[5]*.84
        dalpha=-.24+row[6]*1.62
        beta=(row[7]-.5)*.34
        x=tilt+(row[8]-.5)*.15*(u-crest)
        axis=np.array([.08+row[9]*.5,1.,.18+row[10]*.38])
        y=amp*axis
        z=(dalpha+(u-crest)*beta)*y
        horizontal=-side*(x*y+amp*[-.01,.0,.03])
        d=np.stack((horizontal,y,z),axis=2)
        arc=np.stack((-side*y*(row[11]-.31)*.39,y*(row[12]-.54)*.35,np.zeros_like(z)),axis=2)
        yield d,arc


def alternatives(d,arc,sign,more):
    stride=np.array([[-.055*sign,-.05,-.045],[0.,0.,0.],[-.12*sign,.068,-.16],
                     [-.083*sign,-.139,-.04],[.03*sign,.072,-.09],
                     [-.16*sign,-.16,-.16],[-.035*sign,-.13,.14]])
    if more:
        options=qmc.Sobol(d=3,scramble=True,seed=360).random_base2(4)
        stride=np.vstack([stride,(options-.58)*[.31*sign,.45,.46]])
    yield .48*arc
    yield arc
    yield from d[...,1:2]*stride[:,None,None,:]


def fit(meshes,rails,pivots,steps=53):
    from lining_section import coverage
    layers=banks(meshes,rails,steps,'E')
    vowel=paths(steps)['E'][-1]
    poses={name:(v+sum(ds[k]*a for k,a in vowel.items() if k in ds),t)
           for name,(v,t,ds) in meshes.items()}
    keys=channels('E')
    output={k:np.zeros_like(meshes['Mouth'][0]) for k in keys}
    pinned=np.unique(np.concatenate([g.faces[b].ravel() for g,_,b in layers]))
    for j,rail in enumerate(rails):
        sign,_,nodes,u=rail
        near=evaluate(meshes,rail,pivots(vowel)[j],vowel,replace_strip=True)
        if not near:continue
        fixed=np.isin(nodes,pinned)
        limit=exclusion(u,fixed)
        if not limit.any():continue
        check=Sweep(layers,nodes)
        peak=Clearance(meshes,[vowel],np.array([[0,0]]),support(nodes,u,'E'),margin=GAP_MM)
        nochange=peak.test()
        trial=np.zeros_like(peak.base)
        visible=coverage(poses,rail,pivots(vowel)[j])
        def rank_move(move):
            grade=near(move)
            if grade<-90.:return (False,grade)
            missing,width,notch=near(move,True)
            # First seat the lining. Among supported options prefer the
            # smallest visible patch below the cusp, avoiding a red wedge
            # across the tooth row when viewed from the front.
            safe=missing<.018 and width>2.55
            if safe and visible:
                cut,area,span=visible(move)
                grade=-cut-.4*area-.2*span-.12*notch
            return (safe,grade-.005*np.max(np.linalg.norm(move,axis=2)))
        score0=rank_move(trial[0,nodes])
        ranked=[]
        for d,arc in shapes(rail,limit):
            trial[0,nodes]=d
            if (peak.test(trial)&~nochange).any():continue
            score=rank_move(d)
            if score>(score0[0],score0[1]+.002):ranked.append((score,d,arc))
        for rank,(grade,d,arc) in enumerate(sorted(ranked,key=lambda a:a[0],reverse=True)):
            if rank>530 or check.tests>125:break
            for swung in alternatives(d,arc,sign,rank<32):
                if check.accepts(np.stack((d,swung))):break
            else:continue
            if not grade[0]:
                d,arc=refine(rail,d,swung,limit,check,peak,nochange,[near])
            else:arc=swung
            for key,move in zip(keys,(d,arc)):
                if np.any(move[fixed]):raise RuntimeError('Moved a pinned inner cheek triangle')
                output[key][nodes]=move
            break
    return {k:d for k,d in output.items() if d.any()}
