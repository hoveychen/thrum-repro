"""Coordinate the cheek fold through an open-to-spread vowel change.

A rear knot of the open vowel can block the neighbouring spread crest
halfway through a word. When that prevents supporting the spread lip,
reserve its space, then refit the open return on the remaining strip.
"""
import numpy as np

from base import ramp
from buccal import exclusion
from lining_clearance import Clearance,channels,paths
from voice_lining import KEYS,GAP_MM,Sweep,banks,evaluate,refine,support


def margin(near,move):
    loss,width,_=near(move,True)
    return 4.*loss+max(0.,2.25-width)


def taper(u,opened,spread):
    """Retreat toward the first crest by a few local edge intervals.

    The folds share a triangulated strip. Leave the coincident end
    knot clear and try the shortest supported transition first.
    """
    mass=np.sum(spread**2,axis=(1,2))
    if not mass.any():return
    end=np.average(u[:,1],weights=mass)
    open_mass=np.sum(opened**2,axis=(1,2))
    if not open_mass.any():return
    start=np.average(u[:,1],weights=open_mass)
    direction=np.sign(end-start)
    if direction==0:return
    overlap=(np.linalg.norm(opened,axis=2)*np.linalg.norm(spread,axis=2))
    if not overlap.any():return
    for retreat in (.5,1.,0.):
        edge=end-direction*retreat
        for span in (3.,4.,5.,6.):
            yield ramp(edge,edge-direction*span,u)[...,None]


def refit(meshes,rails,pivots,prior,spread,side,steps):
    rail=rails[side]
    _,_,nodes,u=rail
    layers=banks(meshes,rails,steps)
    pinned=np.unique(np.concatenate([g.faces[b].ravel() for g,_,b in layers]))
    fixed=np.isin(nodes,pinned)
    limit=exclusion(u,fixed)
    if not limit.any():return
    sweep=Sweep(layers,nodes)
    tracks=paths(steps)
    vowel=tracks['A'][-1]
    cases=[vowel,tracks['surprise'][-1],tracks['hinge'][steps//2]]
    near=[evaluate(meshes,rail,pivots(w)[side],w,8,replace_strip=True,row_width=True)
          for w in cases]
    if not all(near):return
    peak=Clearance(meshes,[vowel],np.array([[0,0]]),support(nodes,u),margin=GAP_MM)
    blocked=peak.test()
    opened,arc=(prior[k][nodes] for k in channels('A'))
    proposed=[]
    for fade in taper(u,opened,spread[nodes]):
        d,a=opened*fade,arc*fade
        if d[fixed].any() or a[fixed].any() or not sweep.accepts(np.stack((d,a))):continue
        proposed.append((min(f(d) for f in near),d,a))
    for _,d,a in sorted(proposed,key=lambda q:-q[0])[:2]:
        d,a=refine(rail,d,a,limit,sweep,peak,blocked,near)
        last,_=refine(rail,d,a,limit,sweep,peak,blocked,near[:2],base=d)
        if max(margin(f,m) for f,m in zip(near,(last,last,d)))<=.12:
            return d,a,last-d


def coordinate(meshes,rails,pivots,steps=53):
    """Keep good sides intact. Only commit a contact-tested pair."""
    from vowel_e import fit
    v,t,prior=meshes['Mouth']
    current=fit(meshes,rails,pivots,steps)
    if not all(k in prior for k in channels('A')):return current
    w=paths(steps)['E'][-1]
    key,arc=channels('E')
    zero=np.zeros_like(v)
    retry=[]
    for j,r in enumerate(rails):
        near=evaluate(meshes,r,pivots(w)[j],w,8,replace_strip=True,row_width=True)
        if near and margin(near,current.get(key,zero)[r[2]])>.12:retry.append((j,near))
    if not retry:return current
    # Hold the paired jaw and smile fixed. Solve each side against the
    # same geometry the primary open-vowel stage receives.
    other={k:value for k,value in prior.items() if k not in KEYS}
    trial={**meshes,'Mouth':(v,t,other)}
    free=fit(trial,rails,pivots,steps)
    if key not in free:return current
    for j,near in retry:
        nodes=rails[j][2]
        if margin(near,free[key][nodes])>.12:continue
        updated={**trial,'Mouth':(v,t,{**other,**free})}
        result=refit(updated,rails,pivots,prior,free[key],j,steps)
        if result is None:continue
        for k,move in zip(KEYS,result):
            if k not in current:current[k]=prior.get(k,zero).copy()
            current[k][nodes]=move
        for k in (key,arc):
            if k not in current:current[k]=zero.copy()
            current[k][nodes]=free.get(k,zero)[nodes]
    return {k:d for k,d in current.items() if d.any()}
