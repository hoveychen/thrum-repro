"""Fit a small, rounded mouth opening on the final subdivided cage.

When only a few vertices span a vowel, the broad lip solve can leave a
triangular notch. Slide knots along the existing profile and refit the
two projected margins. Keep the inner lining and the outer band fixed.
The displacement belongs only to the fitted pose corrective.
"""
from functools import lru_cache
import json
import subprocess
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import ROOT,ramp,triangles
from lip_seal import margins
from swept import contacts


def contour(m):
    if not m or m.get('confidence',0)<.55 or not 1.<m.get('aperture',0)<8.:
        return
    if not 16.<m.get('width',0)<86. or m['left']>=m['right']:return
    values=np.asarray(m.get('lips',[]))
    if values.shape!=(4,41) or not np.isfinite(values).all():return
    upper,lower=values[1:3]
    edge=np.flatnonzero(upper-lower>.22)
    if not len(edge) or (np.diff(edge)>1).any():return
    if not (8<=edge[0]<=17 and 23<=edge[-1]<=32):return
    return np.linspace(m['left'],m['right'],41),upper,lower,edge


def shape(p,paths,m,move=.68,press=1.,arc=.32):
    guide=contour(m)
    if guide is None:return p
    out=p.copy()
    grid,upper,lower,edge=guide
    center=grid[20]
    gap=upper-lower
    span=m['aperture']
    bounds=[]
    for i,sign in zip((edge[0],edge[-1]),(-1,1)):
        j=i+sign
        bounds.append(np.interp(.18,[gap[j],gap[i]],[grid[j],grid[i]]) if j in range(len(grid)) else grid[i])
    top,bot=np.array([.78*c+.22*gaussian_filter1d(c,1.) for c in (upper,lower)])
    # Subpixel corners must remain open and follow the same contact arc.
    for sign,ix in zip((1,-1),paths):
        x,y,z=p[ix].transpose(2,0,1)
        ref=x[4]
        # The far corners may turn back in projection. Only the central
        # lip is constrained by this camera.
        radii=abs(ref-center)/(.5*m['width'])
        section=np.flatnonzero(radii<.86)
        if len(section)<9 or (np.diff(ref[section])<=0).any():return p
        d=ref-center
        half=np.where(d>0,bounds[1]-center,center-bounds[0])
        gate=ramp(.72,.41,abs(d)/(.5*m['width']))
        # Concentrate points on the turn into the wet margin.
        step=abs(np.arange(len(ref))-len(ref)//2)
        dx=np.zeros_like(d)
        if sign==-1:
            aim=np.interp(step,[0,1,2,3,4],[0,.27,.68,1.04,1.52])
            dx=np.clip(np.sign(d)*aim*half-d,-1.06,1.06)*ramp(4.4,2.7,step)*move
        r=np.arange(len(ix))[:,None]
        fall=ramp(.2,2.81,r)*ramp(11.9,4.2,r)
        slip=x+fall*dx
        if (np.diff(slip[4,section])<=0).any():return p
        curve=top if sign==1 else bot
        goal=np.interp(slip[4],grid,curve)
        if sign==-1:
            radius=abs(slip[4]-center)/half
            smooth=lower[20]+.785*span*radius**2
            goal+=(smooth-goal)*arc*ramp(.68,.24,radius)
        step_height=goal-y[4]
        dy=gate*np.clip(step_height*press,-1.1,1.1)
        offset=fall*dy
        for j in range(1,len(ix)):
            limit=np.interp(slip[j],slip[4,section],(y[4]+dy)[section])
            if j in [1,2,3,5,6]:
                old=sign*(y[j]-np.interp(x[j],ref[section],y[4,section]))
                minimum=np.clip(old,.045,.36)
                offset[j]+=gate*sign*np.maximum(0.,minimum-sign*(y[j]+offset[j]-limit))
        # Adjust the material knot without changing the existing profile.
        out[ix,0]=slip
        out[ix,1]+=offset
        for j,run in enumerate(ix):
            order=np.argsort(x[j])
            out[run,2]+=np.interp(slip[j],x[j,order],z[j,order])-np.interp(x[j],x[j,order],z[j,order])
    return out


def flanks(p,paths,m):
    """Press together only the measured, closed parts of a rounded vowel.

    The two wet margins have different knot spacing. Solve the distance at
    the union of their abscissae, pinning the open section and both corners.
    Leave a small positive separation for finite precision. The last fold
    curves away in depth, so taper the pressure before it turns back.
    """
    guide=contour(m)
    if guide is None:return p
    grid,upper,lower,edge_idx=guide
    center=grid[20]
    width=m['width']
    # The sealing strip is one row deeper than the visible highlight.
    lines=[strip[3] for strip in paths]
    lines=[a[np.abs(p[a,0]-center)<.46*width] for a in lines]
    if any(len(a)<7 or np.min(np.diff(p[a,0]))<.01 for a in lines):return p
    idx=np.concatenate(lines)
    x,y=p[idx,:2].T
    r=abs(x-center)/width
    expanse=np.interp(x,grid,upper-lower)
    gate=ramp(.21,.018,expanse)*ramp(.454,.391,r)
    active=gate>.01
    if not active.any():return p
    # Difference of the two linear interpolation operators.
    sep=np.zeros((len(idx),len(idx)))
    for sign,knots in zip((1,-1),np.split(np.arange(len(idx)),[len(lines[0])])):
        j=np.searchsorted(x[knots],x).clip(1,len(knots)-1)
        lo,hi=knots[j-1],knots[j]
        alpha=((x-x[lo])/(x[hi]-x[lo])).clip(0,1)
        sep[np.arange(len(idx)),lo]+=sign*(1-alpha)
        sep[np.arange(len(idx)),hi]+=sign*alpha
    delta=sep@y
    # Never collapse an unexpected large gap without stronger evidence.
    safe=(delta>-.02)&(delta<.85)
    loss=gate*safe*1400.
    A=sep*gate
    b=np.maximum(.011,delta*(1.-gate)+.011*gate)
    solve=np.linalg.solve(np.eye(len(idx))+(A.T*loss)@A,A.T@(loss*(b-delta)))
    shift=solve.clip(-.32,.32)*gate
    for _ in range(10):
        worst=np.flatnonzero((sep@(y+shift)<.006)&active)
        if not len(worst):break
        for i in worst:
            correction=.006-sep[i]@(y+shift)
            step=A[i]@A[i]
            if correction>0 and step>1.e-6:shift+=gate*A[i]*(correction/step)
    if np.max(abs(shift))>.44:return p
    out=p.copy()
    out[idx,1]+=shift
    # Carry the displacement to the adjacent wet tissue. Preserve the
    # ridge of the vermilion and the outside skin.
    for sign,knots in zip((1,-1),lines):
        strip=paths[0] if sign==1 else paths[1]
        for j,gain in ((1,.19),(2,.68),(4,.9),(5,.52),(6,.19)):
            use=strip[j]
            u=p[use,0]
            pressure=np.interp(u,p[knots,0],out[knots,1]-p[knots,1],left=0.,right=0.)
            next_y=p[use,1]+gain*pressure
            limit=np.interp(u,out[knots,0],out[knots,1])
            fix=sign*np.maximum(0.,.037-sign*(next_y-limit))
            edge=ramp(.226,.024,np.interp(u,grid,upper-lower))*ramp(.45,.402,abs(u-center)/width)
            out[use,1]=next_y+edge*fix
    # Leave rolling room beside the first open knot. The adjacent margin
    # moves inward early in a transition from a closed smile.
    distance=np.maximum(grid[edge_idx[0]]-p[:,0],p[:,0]-grid[edge_idx[-1]])
    out[:,1]=p[:,1]+(out[:,1]-p[:,1])*(.24+.76*ramp(0.,5.,distance))
    return out


@lru_cache(maxsize=3)
def trajectories(steps=24):
    """Use the same interpolation as the player, including the jaw arc."""
    command="""import {studyPoses,mixPose} from './web/poses.js'
    import {resolveMouth} from './web/performance.js'
    const steps=Number(process.argv[1])
    const tracks=Object.entries(studyPoses).filter(([k])=>k!=='U').map(([k,pose])=>
        Array.from({length:steps+1},(_,i)=>resolveMouth(mixPose(pose,studyPoses.U,i/steps))))
    console.log(JSON.stringify(tracks))"""
    tracks=json.loads(subprocess.check_output(
        ['node','--input-type=module','-e',command,str(steps)],cwd=ROOT))
    frames=[w for track in tracks for w in track]
    indices=np.arange(len(frames)).reshape(-1,steps+1)
    return frames,np.stack((indices[:,:-1].ravel(),indices[:,1:].ravel()),1)


def release(mesh,change):
    """Limit contact on both rolls and around the edge of the moving patch."""
    from lid_return import positions
    weights,steps=trajectories()
    t=triangles(mesh.f)
    moving=np.flatnonzero(np.any(change,axis=1))
    near=np.unique(t[np.isin(t,moving).any(1)])
    faces=t[np.isin(t,near).any(1)]
    idx=np.unique(faces)
    faces=np.searchsorted(idx,faces)
    p=positions(mesh.v[idx],{k:v[idx] for k,v in mesh.shapes.items()},weights)
    delta=change[idx]*np.array([w.get('__U',0.) for w in weights])[:,None,None]
    prior=None
    for fraction in (1.,.8,.55,.3):
        touch=contacts(p+fraction*delta,faces,steps)
        if not touch.any():return fraction
        if prior is None:prior=contacts(p,faces,steps)
        if not (touch&~prior).any():return fraction
    return 0.


def refine(fit,mesh,ids,q):
    from articulation import pose_weights,normalised
    m=fit.studies.get('U',{}).get('mouth')
    w=pose_weights().get('U',{})
    if '__U' not in mesh.shapes or w.get('__U',0)<.5 or contour(m) is None:return
    p=normalised(fit,mesh.v+sum(d*w[k] for k,d in mesh.shapes.items() if w.get(k)))
    paths=margins(ids,q,False,band=True)
    shaped=shape(p,paths,m)
    change=(shaped-p)*(.01/w['__U'])
    if not np.any(change):return
    fraction=release(mesh,change)
    mesh.shapes['__U']+=fraction*change
    posed=p+fraction*(shaped-p)
    seal=(flanks(posed,paths,m)-posed)*(.01/w['__U'])
    press=release(mesh,seal) if np.any(seal) else 0.
    mesh.shapes['__U']+=press*seal
    print('  Rounded vowel | contact-safe fraction',fraction,'sides',press,flush=True)


@lru_cache(maxsize=1)
def lower_strip():
    """A fixed part of the shared cage. All subjects keep the same slots."""
    from conform import islands
    from base import subset
    f,t,tag=islands()
    ids,_,q,_=subset(f,t,tag==0)
    _,lower=margins(ids,q,False,band=True)
    mid=lower.shape[1]//2
    return lower[2:7,mid-6:mid+7]


def lip_edges(tri):
    """Refine the wide lower roll in the lateral direction only."""
    strip=lower_strip()
    column=np.full(tri.max()+1,-1)
    column[strip]=np.arange(strip.shape[1])
    start=column[tri]
    end=np.roll(start,-1,1)
    return (start>=0)&(end>=0)&(start!=end)


def bend(fit,head,edges,mask):
    """Distribute the measured roll over the new lateral and diagonal edges.

    All closed and unconstrained states keep the original contact surface.
    Only the open part of the received curve can move in the rounded pose.
    """
    from articulation import pose_weights,normalised
    from scipy.interpolate import PchipInterpolator
    m=fit.studies.get('U',{}).get('mouth')
    guide=contour(m)
    if guide is None or '__U' not in head.shapes or not mask.any():return
    grid,upper,lower,_=guide
    w=pose_weights()['U']
    p=normalised(fit,head.v+sum(d*w[k] for k,d in head.shapes.items() if w.get(k)))
    strip=lower_strip()
    c0=np.arange(strip.shape[1])
    row,col=np.indices(strip.shape)
    cross=np.zeros((len(p),2))
    cross[strip]=np.stack((row,col),-1)
    a,b=edges[mask].T
    j=np.flatnonzero(mask)+len(head.v)-len(edges)
    r,c=.5*(cross[a]+cross[b]).T
    x=p[strip[2],0]
    if np.min(np.diff(x))<=.04:return
    g=PchipInterpolator(grid,lower)
    # Subtract the endpoint residual. Already fitted edge positions must
    # not be counted twice, including pressure and collision adjustments.
    u=np.interp(c,c0,x)
    chord=g(u)-np.interp(c,c0,g(x))
    gap=np.interp(u,grid,upper-lower)
    gate=ramp(.23,.91,gap)*ramp(0,1.3,r)*ramp(4,2.1,r)
    correction=np.clip(chord,-.54,.48)*gate
    change=np.zeros_like(p)
    change[j,1]=.01*correction/w['__U']
    if np.max(abs(correction))<.015:return
    fraction=release(head,change)
    head.shapes['__U']+=fraction*change
    print('  Rounded vowel | lower edge',int(mask.sum()),round(float(np.max(abs(correction))),3),fraction,flush=True)

