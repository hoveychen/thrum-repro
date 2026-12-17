"""Keep a continuous lip return without draping it over a wide vowel.

The cross section chosen to back the lip in profile can form a shelf in
front of the last visible tooth. Narrow its projection from the front and
oblique directions. All motion stays on the already mobile inner strip.
"""
import numpy as np
from scipy.stats import qmc
from buccal import exclusion
from lining_clearance import Clearance,paths
from lining_section import coverage
from voice_lining import inner_sweep,evaluate,Sweep,GAP_MM

KEY='__liningEase_A'
RATE=8


def variants(rail,d,limit,iteration):
    """Scale and centre the search on this side's fitted cheek motion."""
    side,_,nodes,u=rail
    mag=np.linalg.norm(d,axis=2)
    if not mag.any():return
    level=mag.max()
    center=np.average(u,weights=mag)
    extent=1.+np.sqrt(np.average((u-center)**2,weights=mag))
    reach=limit*(mag/level)**.69
    # A smooth lean around the crown with different amounts of travel on
    # each row. Neither the lip itself nor the last attached row can move.
    for q in qmc.Sobol(d=12,scramble=True,seed=22+iteration).random_base2(10):
        at=(u-center)/extent-(q[0]-.43)*2.5
        spread=.17+q[1]*.83
        across=np.array([.88*q[2],.62+q[3]*.71,.59*q[4]])
        amp=(.79**iteration)*(.04+.96*q[9]**1.45)
        taper=np.exp(-.5*(at/spread)**2)*across*reach*amp
        rise=(q[5]-.5)*.51+at*(q[11]-.5)*.3
        depth=(q[6]-.71)*.4+at*(q[10]-.5)*.35
        out=(.16+.63*q[7])+at*(q[8]-.51)*.35
        yield taper[...,None]*np.stack((side*out,rise,depth),2)*level


def score(readings):
    enamel,area,width,hidden,point=readings.T
    return float(np.sum(enamel+area*.5+width+hidden+point*2.))


def preserves(before,after):
    """No new visible cut. Allow one sample of raster quantisation."""
    return (np.all(after[:,[0,3]]<=before[:,[0,3]]+1./RATE**2) and
            np.all(after[:,[2,4]]<=before[:,[2,4]]+1./RATE))


def profile_ok(before,after):
    """Protect the same open-corner criteria as the approach solve."""
    gap,width,notch=after
    return (gap<=max(.021,before[0]+.001) and width>=min(2.6,before[1])
            and notch<=max(2.5,before[2]+1./RATE))


def probes():
    cases=paths(25)
    yield cases['A'][-1]
    yield cases['surprise'][-1]
    # Check entry from a smile and a free jaw, and the handoff to E.
    for name in ('full.A','stretch.A','laugh.A','jaw.A','A','A.E'):
        row=cases[name]
        for fraction in (.25,.55,.85):
            yield min(row,key=lambda w:abs(w.get(KEY,0.)-fraction))


def relieve(meshes,rail,j,pivots,frames,steps):
    from spread_vowel import posed
    ds=meshes['Mouth'][2]
    amp=ds['__lining_A']+ds.get('__liningEnd_A',0.)
    side,_,nodes,u=rail
    motion=amp[nodes]
    if not motion.any():return
    w=frames[0]
    v=posed(meshes,w)
    views=[coverage(v,rail,pivots(w)[j],RATE,yaw=a,blade=True) for a in (0.,25.)]
    if not all(views):return
    def measure(move):return np.array([f(move) for f in views])
    move=np.zeros_like(motion)
    initial=measure(move)
    if initial[:,[0,3]].max()<=1./RATE**2:return
    active=nodes[np.any(motion!=0.,-1)]
    layers=list(inner_sweep(meshes,active,steps,lambda w:w.get(KEY,0.),stride=13))
    if not layers:return
    locked=np.concatenate([g.faces[b].ravel() for g,w,b in layers])
    limit=exclusion(u,np.isin(nodes,locked))*np.isin(nodes,active)
    if not limit.any():return
    sweep=Sweep(layers,nodes)
    peak=Clearance(meshes,[w],np.array([[0,0]]),active,margin=GAP_MM)
    trial=np.zeros_like(peak.base)
    blocked=peak.test()
    near=[]
    for frame in frames:
        gain=frame.get(KEY,0.)
        if not gain:continue
        quality=evaluate(meshes,rail,pivots(frame)[j],frame,RATE,replace_strip=True,row_width=True)
        if not quality:
            if frame is w:return
            continue
        near.append((quality,gain,quality(move,True)))
    now=initial
    def supported(proposal):
        # A troublesome intermediate pose tends to reject consecutive
        # proposals. Check it first next time, never skip a passing pose.
        for i,(f,g,b) in enumerate(near):
            step=g*proposal
            if not profile_ok(b,f(step,True)) or f(step)<-90.:
                if i:near.insert(0,near.pop(i))
                return False
        return True
    for step in range(5):
        candidates=[]
        for delta in variants(rail,motion+move,limit,step):
            proposal=move+delta
            trial[0,nodes]=proposal
            if (peak.test(trial)&~blocked).any():continue
            val=measure(proposal)
            loss=score(val)+np.linalg.norm(delta,axis=2).max()/RATE
            if loss>=score(now)-1./RATE or not preserves(initial,val):continue
            candidates.append((loss,proposal,val))
        count=sweep.tests
        previous=now
        for _,proposal,val in sorted(candidates,key=lambda x:x[0]):
            if not supported(proposal):continue
            if sweep.accepts(proposal[None]):
                move,now=proposal,val
                break
            if sweep.tests-count>=18:break
        if now is previous:break
    # A crease can have enough room laterally even when every change of
    # its profile would hit a cusp. Seek a smooth release in X alone.
    # Constrain the actual swept triangles again at every accepted step.
    from lining_span import release
    for _ in range(2):
        if now[:,[0,3]].max()<=1./RATE**2:break
        step=release(rail,motion,limit,move,layers)
        if step is None:break
        candidates=[]
        for gain in np.linspace(1.,.04,13):
            proposal=move+gain*step
            val=measure(proposal)
            if not preserves(now,val) or not preserves(initial,val):continue
            loss=score(val)+gain*np.linalg.norm(step,axis=2).max()/RATE
            if loss<score(now)-1./RATE:candidates.append((loss,proposal,val))
        for _,proposal,val in sorted(candidates,key=lambda x:x[0]):
            if supported(proposal) and sweep.accepts(proposal[None]):
                move,now=proposal,val
                break
        else:break
    if not move.any():return
    print('  open vowel',int(side),'front and oblique [enamel, wall, width, tongue, bow]',
          initial.round(3).tolist(),'to',now.round(3).tolist(),flush=True)
    return move


def fit(meshes,rails,pivots,steps=53):
    ds=meshes['Mouth'][2]
    if '__lining_A' not in ds:return {}
    frames=list(probes())
    out=np.zeros_like(ds['__lining_A'])
    for j,rail in enumerate(rails):
        move=relieve(meshes,rail,j,pivots,frames,steps)
        if move is not None:out[rail[2]]=move
    return {KEY:ds.get(KEY,0.)+out} if out.any() else {}
