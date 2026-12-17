"""An alternative section through the moving inner cheek.

If the usual roll loses support while clearing a cusp, use the actual apex
of the opening in profile. The deepest point of the *inner* boundary can
sit well behind or below that apex. Keep the two shoulders of the fold
independent to leave room for the returning lip.
"""
import numpy as np
from scipy.stats import qmc
from base import ramp


def sections(v,center,rail,arc,reach,samples=11):
    side,band,nodes,u=rail
    z0=arc[:,1].min()
    y0=np.median(arc[arc[:,1]<z0+.25,0])
    # Locate the corner on the same 39-knot boundary as the wet margin.
    y=v[band,1]-center[1]
    index=22+np.argmin(abs(y[22:32]-y0))
    yy=v[nodes,1]-center[1]-y0
    z=v[nodes,2]-center[2]
    for q in qmc.Sobol(d=13,scramble=True,seed=132).random_base2(samples):
        shift=-1.35+3.45*q[0]
        height=yy*(.6+.76*q[1])+shift
        goal=z0+2.55+q[2]*max(0.,reach-2.15)+(.001+.113*q[3])*height**2
        dz=np.clip(goal-z,0.,13.)
        mid=index+(q[4]-.5)*3.
        up=ramp(max(14.,mid-11.+q[5]*5),mid-2.,u)
        lower=ramp(min(mid+6.+q[6]*4.,34.),mid+2.,u)
        dx=dz*(.255+.465*q[7]+(q[8]-.5)*.24*ramp(23,31,u))
        weight=np.array([.22+.32*q[9],1.,.22+.32*q[10]])
        inward=dx*weight+dz*np.array([(.5-q[11])*.18,.0,q[12]*.23-.04])
        yield (up*lower)[...,None]*np.stack([-side*inward,(height-yy)*weight,dz*weight],-1)


def approaches(d,side):
    """Swing into the available cavity before advancing towards the lip."""
    arc=np.zeros_like(d)
    arc[:,:,0]=-side*(d[:,:,2]*[.16,.13,.2])
    arc[:,:,1]=d[:,:,1]*.2
    yield arc
    yield arc-.12*d
    yield arc+[0.,0.,.04]*d
    yield np.zeros_like(d)
    yield .4*arc


def coverage(poses,rail,center,rate=8,*,yaw=0.,blade=False):
    """Measure what the fold actually covers from the front.

    Remove the candidate strip from the depth comparison. Otherwise a
    previous displacement can hide the enamel we are trying to protect.
    Distances are in model mm and areas in square model mm.
    """
    from buccal import camera
    side,_,nodes,_=rail
    if yaw:
        angle=np.radians(yaw)*side
        c,s=np.cos(angle),np.sin(angle)
        rotation=np.array([[c,0.,s],[0.,1.,0.],[-s,0.,c]])
        poses={name:((p-center)@rotation+center,t) for name,(p,t) in poses.items()}
    v,t=poses['Mouth']
    patch=np.isin(t,nodes).any(1)
    movable=t[patch]
    fixed={**poses,'Mouth':(v,t[~patch])}
    image=camera(fixed,center,side,False,rate)
    if not image:return
    project,_,front,parts,gap=image
    enamel=gap&(front==parts['Teeth'])
    if blade:tongue=gap&(front==parts['Tongue'])
    live=v.copy()
    def measure(move):
        live[nodes]=v[nodes]+(move@rotation if yaw else move)
        depth=project(live,movable)
        draw=(depth>front+.016)&gap
        areas=float((enamel&draw).sum()/rate**2),float(draw.sum()/rate**2),float(draw.sum(1).max()/rate)
        if not blade:return areas
        covered=tongue&draw
        return (*areas,float(covered.sum()/rate**2),bowed_edge(covered,rate))
    return measure


def bowed_edge(mask,rate):
    """Largest inward excursion beyond the chord across a visible fold."""
    rows=np.flatnonzero(mask.any(1))
    if len(rows)<3:return 0.
    # Both sides of the head are projected with the midline at the left.
    edge=mask[rows].argmax(1)
    line=np.interp(rows,rows[[0,-1]],edge[[0,-1]])
    return float((line-edge).max()/rate)


def reseat(meshes,rail,guard,locked,limit,keys,frames,studies,answer,reach):
    """Try another cross-section only if a paired fit leaves an open tip.

    The motion, lip seam and collision constraints are identical. An
    already supported opposite side is independent of the failing one.
    """
    from buccal import camera,pair_fit
    from voice_lining import evaluate
    side,_,nodes,u=rail
    sets=[]
    for i,(peak,poses,centers) in enumerate(studies):
        center=centers[0 if side<0 else 1]
        inspect=evaluate(meshes,rail,center,frames[peak],8,replace_strip=True)
        if inspect is None:return answer
        sets.append((inspect,peak,poses,center))

    def deficit(candidate):
        if candidate is None:return np.inf
        reading=[f(candidate[2*i],True) for i,(f,*_) in enumerate(sets)]
        return max(4.*gap+max(0.,2.55-width) for gap,width,_ in reading)

    before=deficit(answer)
    if before<=.16:return answer
    batches=[]
    for i,(quality,peak,poses,center) in enumerate(sets):
        profile=camera(poses,center,side,True,10)
        visible=coverage(poses,rail,center)
        if not profile or not visible:return answer
        v=poses['Mouth'][0]
        query=guard.peak(peak)
        trial=np.zeros_like(query.base)
        options=[]
        for move in sections(v,center,rail,profile[1],reach):
            move*=limit[...,None]
            trial[0,nodes]=move
            if (query.test(trial)&~locked).any():continue
            score=quality(move)
            if score<-90.:continue
            missing,width,_=quality(move,True)
            if missing>.07 or width<2.55:continue
            cut,area,span=visible(move)
            penalty=.17*cut+.022*area+.08*span+.023*abs(move).max()
            options.append((4.*score-penalty,move))
        choices=[]
        for score,move in sorted(options,key=lambda a:-a[0])[:24]:
            for rank,arc in enumerate(approaches(move,side)):
                choices.append((score-rank*.02,move,arc))
        if answer is not None:
            current=answer[2*i:2*i+2]
            missing,width,_=quality(current[0],True)
            if missing<.04 and width>2.55:
                choices.append((max((a[0] for a in choices),default=0.)+.1,*current))
        if not choices:return answer
        batches.append(sorted(choices,key=lambda a:-a[0]))
    trial=pair_fit(guard,frames,batches,nodes,locked,keys)
    return trial if deficit(trial)<before else answer
