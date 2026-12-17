"""Fit the moving inner lip in half-open jaws, speech and surprise.

Only the subdivided lining can move. Fit a shared return and inward turn
first. An optional final rise under the cusp is active in the rounded-off
vowel, where the space above the fold differs from a free jaw opening.
The exported clips and the live driver use the same control weights.
"""
from itertools import product

import cv2
import numpy as np
from scipy.stats import qmc

from base import ramp
from buccal import camera,crosses_skin,exclusion
from lining_clearance import Clearance,active_paths,channels,intervals,paths

KEYS=(*channels('A'),'__liningEnd_A')
GAP_MM=.014


def batches(steps,key='A'):
    """Check fast and well-opened intervals first. Retain every interval."""
    frames,links,names=active_paths([key],steps)
    fold=channels(key)[0]
    primary=('hinge','A','surprise','jaw','full.A') if key=='A' else ('E','E.F','E.M','E.O','A.E')
    groups=[[],[],[]]
    for i,((k,j),edge) in enumerate(zip(names,links)):
        a,b=[frames[q].get(fold,0.) for q in edge]
        probe=k in primary and j%5==1
        if abs(a-b)>.22 or (max(a,b)>.19 and (probe or j%17==0)):
            groups[0].append(i)
        elif max(a,b)>.02 and j%4==0:groups[1].append(i)
        else:groups[2].append(i)
    for group in groups:
        for i in range(0,len(group),310):
            yield intervals(frames,links,group[i:i+310])


def support(nodes,u,key='A'):
    """The mobile portion of the shared 39-knot oral boundary."""
    if key=='E':return nodes[(u>22.)&(u<35.)]
    return nodes[(u>20.)&(u<33.)]


def banks(meshes,rails,steps,key='A'):
    keys=KEYS if key=='A' else channels(key)
    nodes=np.concatenate([support(n,u,key) for _,_,n,u in rails])
    checks=[]
    for frames,links in batches(steps,key):
        test=Clearance(meshes,frames,links,nodes,margin=GAP_MM)
        weights=np.array([[w.get(k,0.) for k in keys] for w in frames])
        checks.append((test,weights,test.test().any(0)))
    return checks


def inner_sweep(meshes,active,steps,weight,*,stride=16,jump=.18):
    """Recheck only the intervals a secondary vowel correction can affect.

    All the subsidiary controls are supported on the A or A-arc interval.
    Test steep changes first, then every remaining active interval. Keep
    both end slices even at a transition through zero.
    """
    frames,links,names=active_paths(['A'],steps)
    ends=np.array([weight(w) for w in frames])[links]
    ids=np.flatnonzero(np.any(ends!=0.,axis=1))
    fast=np.abs(ends[:,0]-ends[:,1])>jump
    quick=np.array([i for i in ids if fast[i] or names[i][1]%stride==0],int)
    for row in (quick,np.setdiff1d(ids,quick)):
        for i in range(0,len(row),264):
            seq,pair=intervals(frames,links,row[i:i+264])
            guard=Clearance(meshes,seq,pair,active,margin=GAP_MM)
            tracked=np.array([[weight(w)] for w in seq])
            yield guard,tracked,guard.test().any(0)


class Sweep:
    """A past collision can exclude a candidate, never certify it as safe."""
    def __init__(self,layers,nodes):
        self.nodes=nodes
        self.layers=list(layers)
        self.witness=[]
        self.tests=0

    def accepts(self,move):
        coeff=move.reshape(len(move),-1)
        for i,(query,weight) in enumerate(self.witness):
            if query(weight[:,:len(move)]@coeff):
                if i:self.witness.insert(0,self.witness.pop(i))
                return False
        self.tests+=1
        for i,(guard,co,locked) in enumerate(self.layers):
            motion=np.zeros_like(guard.base)
            delta=co[:,:len(move)]@coeff
            motion[:,self.nodes]=delta.reshape((len(co),)+move.shape[1:])
            flags=guard.test(motion)&~locked
            if not flags.any():continue
            failed=np.flatnonzero(flags.any(1))
            ids=failed[np.linspace(0,len(failed)-1,min(len(failed),8)).astype(int)]
            for idx in np.unique(np.r_[ids,flags.sum(1).argmax()]):
                pair=guard.links[idx]
                probe=guard.interval(*pair).witness(self.nodes,locked)
                if probe is not None:self.witness.insert(0,(probe,co[pair]))
            del self.witness[100:]
            if i>=1:self.layers.insert(1,self.layers.pop(i))
            return False
        return True


def row_clearance(aperture,rate):
    """Measure from each row's own lip, including on an oblique return.

    Measuring from the deepest point anywhere on the lip credits the
    cheek for a wedge of solid skin outside the aperture. Ignore thin
    silhouette slivers before choosing the rows around the turn.
    """
    size=2*max(1,int(round(.13*rate)))+1
    kernel=np.ones((size,size),'B')
    def clean(mask):
        return cv2.morphologyEx(mask.astype('B'),cv2.MORPH_OPEN,kernel).astype(bool)
    window=clean(aperture)
    rows=np.flatnonzero(window.any(1))
    if not len(rows):return
    right=window.shape[1]-1-window[rows,::-1].argmax(1)
    tip=right>=right.max()-.25*rate
    middle=abs(rows-np.median(rows[tip]))<=1.5*rate
    if not middle.any():middle=tip
    use=rows[middle]
    end=right[middle]
    def measure(sky):
        open_rows=clean(sky&window)[use]
        last=window.shape[1]-1-open_rows[:,::-1].argmax(1)
        return np.median(np.where(open_rows.any(1),(end-last)/rate,8.))
    return measure


def evaluate(meshes,rail,center,w,rate=8,*,replace_strip=False,row_width=False):
    """Score the *same* surface in profile and front, never a camera mask."""
    side,_,nodes,_=rail
    poses={name:(v+sum(ds[k]*a for k,a in w.items() if k in ds),t)
           for name,(v,t,ds) in meshes.items()}
    stationary=poses
    if replace_strip:
        # A previous fit can already cover the opening. It cannot
        # keep blocking the background after being moved away.
        p,t=poses['Mouth']
        stationary={**poses,'Mouth':(p,t[~np.isin(t,nodes).any(1)])}
    lat=camera(stationary,center,side,True,rate)
    direct=camera(poses,center,side,False,rate)
    if not lat or not direct:return
    cast,_,front,_,aperture=lat
    head,_,seen,parts,_=direct
    empty=aperture&(front<-9999.)
    end=aperture.shape[1]-1-aperture[:,::-1].argmax(1)
    end[~aperture.any(1)]=-1
    tip=np.flatnonzero(end>=end.max()-.2*rate)
    y=(np.arange(len(aperture))-np.median(tip))/rate
    x=(end.max()-np.arange(aperture.shape[1]))/rate
    centerline=abs(y)<1.55
    clearance=row_clearance(aperture,rate) if row_width else None
    aim=empty*(.65+.65*ramp(4.1,.2,x))*ramp(5.4,3.8,x)
    v,t=poses['Mouth']
    t=t[np.isin(t,nodes).any(1)]
    vertices=v.copy()
    band=aperture&(x<2.6)
    weight=1./max(aim.sum(),rate**2)
    if band.sum()<.5*rate**2:return
    core=band&(cv2.erode(aperture.astype('B'),np.ones((3,3),'B'))>0)
    if core.sum()>.25*rate**2:band=core
    cost=(seen>-9999.)*((seen==parts['Teeth'])*.024+(seen==parts['Tongue'])*.012)/rate**2
    cost+=.002*((seen==parts['Mouth'])&(seen>-9999.))/rate**2
    lower=np.flatnonzero((y>-.01)&(y<9.5))
    upper=np.flatnonzero((y<.01)&(y>-5.5))[::-1]

    def notch(right,subset):
        q=right[subset]
        distance=((end.max()-q[q>=0])/rate).clip(0.,8.5)
        return float(np.max(np.maximum.accumulate(distance)-distance,initial=0.))

    def quality(motion,inspect=False):
        vertices[nodes]=v[nodes]+motion
        facial=head(vertices,t)
        if not inspect and crosses_skin(parts['Face'],facial,rate,center):return -100.
        cover=cast(vertices,t)>-9999.
        loss=cost[facial>seen+.08].sum()
        sky=empty&~cover
        right=sky.shape[1]-1-sky[:,::-1].argmax(1)
        right[~sky.any(1)]=-1
        nearest=(end.max()-right.max())/rate
        below=notch(right,lower)
        above=notch(right,upper)
        overlap=.145*max(0.,below-.4)+.132*max(0.,above-.35)
        middle=clearance(sky) if clearance else np.median(np.min(np.where(sky[centerline],x,8.),axis=1))
        missing=(sky&band).sum()/band.sum()
        if inspect:return missing,middle,max(above,below)
        # Reward a continuous return, then limit width. A long spike can
        # fill the centre while leaving both ends unsupported.
        return float(aim[cover].sum()*weight*.52-4.1*missing-.123*min(1.,max(0.,(missing-.025)*30.))
                     +.126*min(3.,nearest)+.086*min(3.75,middle)-loss-overlap-.044*max(0.,middle-5.))
    return quality


def shapes(rail,limit,v,landmark):
    """Sample both a profile-following wall and a short local crest.

    Fixed Sobol sequences bound build time and preserve repeatability.
    The second family can clear a particular molar when an entire
    side of the projected opening cannot move as one.
    """
    side,band,nodes,u=rail
    _,y0,z0=((v[band]-landmark)*[side,1.,1.]).T
    center=20+np.argmin(z0[20:32])
    ymid=y0[center]
    zmin=z0[center]
    _,ynear,znear=((v[nodes]-landmark)*[side,1.,1.]).transpose((2,0,1))
    for row in qmc.Sobol(d=12,scramble=True,seed=23).random_base2(11):
        reach=3.85+row[0]*4.52
        slope=.435+row[1]*.408
        tilt=(row[2]-.5)*.212
        lower=.036+row[3]*.14
        upper=.028+row[4]*.12
        shift=-.94+row[5]*2.05
        stretch=.605+row[6]*.76
        start=23.95+row[7]*2.4
        stop=28.99+row[8]*2.
        edge=20.+row[9]*2.25
        back=32.94-row[10]*1.8
        phase=(row[11]-.5)*.5
        yy=ynear-ymid
        target=yy*stretch+shift
        zgoal=zmin+reach+np.where(target>0.,upper,lower)*target**2
        fade=ramp(edge,start,u)*ramp(back,stop,u)*limit
        amp=np.clip((zgoal-znear),.0,12.5)*fade
        dy=(target-yy)*fade
        sigma=slope+tilt*ramp(23.,31.,u)
        xmove=-side*amp*(sigma*[.42,1.,.51]+np.array([.025,.018,.052]))
        y=dy*[.36,1.,.35]
        d=np.stack((xmove,y,amp*[.36,1.,.38]),axis=2)
        arc=np.stack((-side*amp*np.array([.055,.15,.082]),y*.18+phase*fade,np.zeros_like(xmove)),axis=2)
        yield d,arc


    x=ramp(21.,29.,u)
    for row in qmc.Sobol(d=12,scramble=True,seed=12).random_base2(11):
        center=25.9+row[0]*3.35
        span=1.9+row[1]*3.52
        lead=8.02+row[2]*5.05
        tilt=.46+.355*row[3]
        dx=tilt+(row[4]-.5)*.24*(x-.5)
        dy=(-.073+.25*row[5])+(-.06+.35*row[6])*(x-.7)
        start=23.8+row[7]*2.45
        stop=29.2+row[8]*1.65
        width=.05+row[9]*.13
        taper=ramp(20.3+row[10]*2.7,start+1.,u)*ramp(32.96-row[11]*1.3,stop-.2,u)
        amp=np.exp(-.5*((u-center)/span)**2)*lead*taper*limit
        z=amp*[.36,1.,.38]
        xmove=-side*amp*(dx*[.36,1.,.38]+np.array([.25*width,.02,width]))
        y=-amp*dy*[.42,1.,.44]
        d=np.stack((xmove,y,z),axis=2)
        arc=np.stack((-side*amp*np.array([.055,.15,.082]),y*.18,np.zeros_like(xmove)),axis=2)
        yield d,arc


def corrections(rail,d,limit,pass_id,finish):
    """Shift the central fold only, then lift its upper edge if still open."""
    side,_,_,u=rail
    loaded=np.linalg.norm(d,axis=2)
    if finish:
        crest=np.min(u[:,1][d[:,1,2]>1.35],initial=27.)
        for row in qmc.Sobol(d=8,scramble=True,seed=23+pass_id).random_base2(11):
            knot=crest-1.6+row[0]*4.03
            span=.42+row[1]*1.67
            lift=-.5+row[2]*4.8
            advance=-.58+row[3]*4.8
            push=(row[4]-.5)*2.1+.55*advance+lift*(row[5]-.5)*.8
            across=np.array([.36*row[6]-.11,1.,.36*row[7]-.11])
            band=np.exp(-.5*((u-knot)/span)**2)*limit*across
            band*=ramp(.0,.56,loaded)
            yield band[...,None]*np.array([-side*push,lift,advance])
        return
    crest=u[np.argmax(loaded[:,1]),1]
    choices=product((-2.31,-1.34,-.6,.0,.73,1.5,2.4),(.58,1.26,2.17),
                    (-1.75,-.75,0.,.85,1.92),(-1.56,-.56,.0,.85,1.98),(-1.07,-.44,.0,.57,1.17))
    for shift,span,lift,advance,push in choices:
        band=np.exp(-.5*((u-crest-shift)/span)**2)*limit*[0.,1.,0.]
        band*=ramp(.05,1.,loaded)
        yield band[...,None]*np.array([-side*(push+.42*advance),lift,advance])


def refine(rail,d,arc,limit,check,peak,zero,near,*,base=None):
    """Refine the support without changing the hinge to fit a final vowel."""
    finish=base is not None
    trial=np.zeros_like(peak.base)
    for step in range(3):
        readings=[f(d,True) for f in near]
        if finish:
            if all(gap<.025 and width>2.5 for gap,width,_ in readings):break
        elif all(gap<.042 and notch<.9 for gap,_,notch in readings):break
        prior=sum(f(d) for f in near)
        proposals=[]
        for change in corrections(rail,d,limit,step,finish):
            v=d+change
            if (abs(v[:,:,0]).max()>11.6 or abs(v[:,:,2]).max()>16.
                    or abs(v[:,:,1]).max()>6.98):continue
            trial[0,rail[2]]=v
            if (peak.test(trial)&~zero).any():continue
            score=sum(f(v) for f in near)-.003*np.max(np.linalg.norm(change,axis=2))
            if score>prior+(.009 if finish else .025):proposals.append((score,v))
        previous=d
        begun=check.tests
        for _,v in sorted(proposals,key=lambda p:-p[0]):
            if finish:
                if check.accepts(np.stack((base,arc,v-base))):d=v
            else:
                for bend in (.0,.12,-.16,.31):
                    swung=arc+bend*(v-d)
                    if check.accepts(np.stack((v,swung))):
                        d,arc=v,swung
                        break
            if d is not previous or check.tests-begun>(18 if finish else 14):break
        if d is previous:break
    return d,arc


def fit(meshes,rails,pivots,steps=53,*,only=None):
    """Fit against the opening of this head with the wider folds in place."""
    layers=banks(meshes,rails,steps)
    tracks=paths(steps)
    vowel=tracks['A'][-1]
    cases=[vowel,tracks['surprise'][-1],tracks['hinge'][steps//2]]
    p,_,delta=meshes['Mouth']
    actual=p+sum(delta[k]*a for k,a in vowel.items() if k in delta)
    output={k:np.zeros_like(p) for k in KEYS}
    pinned=np.unique(np.concatenate([g.faces[b].ravel() for g,_,b in layers]))
    for j,rail in enumerate(rails):
        if only is not None and j!=only:continue
        _,_,nodes,u=rail
        near=[evaluate(meshes,rail,pivots(w)[j],w) for w in cases]
        if not all(near):continue
        fixed=np.isin(nodes,pinned)
        limit=exclusion(u,fixed)
        if not limit.any():continue
        check=Sweep(layers,nodes)
        peak=Clearance(meshes,[vowel],np.array([[0,0]]),support(nodes,u),margin=GAP_MM)
        nochange=peak.test()
        trial=np.zeros_like(peak.base)
        ranked=[]
        for d,arc in shapes(rail,limit,actual,pivots(vowel)[j]):
            trial[0,nodes]=d
            if (peak.test(trial)&~nochange).any():continue
            score=sum(f(d) for f in near)
            if score>-90.:ranked.append((score,d,arc))
        choices=[]
        for _,d,arc in sorted(ranked,key=lambda a:-a[0]):
            for bend in (.37,.52,.76,.26,1.,1.24,1.58,.15):
                if check.accepts(np.stack((d,bend*arc))):break
            else:continue
            d,arc=refine(rail,d,arc*bend,limit,check,peak,nochange,near)
            final,_=refine(rail,d,arc,limit,check,peak,nochange,near[:2],base=d)
            # A crest that clears all teeth can still leave a slot just
            # below the last cusp. Keep a few alternatives in that case.
            # The hinge never receives the final rise of the vowel.
            scores=np.array([f(t,True) for f,t in zip(near,(final,final,d))])
            loss=np.max(4*scores[:,0]+np.maximum(0.,2.55-scores[:,1]))
            choices.append((loss,d,arc,final-d))
            if loss<.154 or len(choices)>=6:break
        if not choices:continue
        best=min(choices,key=lambda a:a[0])
        for key,move in zip(KEYS,best[1:]):
            if np.any(move[fixed]):raise RuntimeError('Moved a pinned inner cheek triangle')
            output[key][nodes]=move
    return {k:d for k,d in output.items() if d.any()}
