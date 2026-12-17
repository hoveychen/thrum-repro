"""Compare a frontal casting portrait to its hairless neutral.

Only pose-stable, bilateral relationships can contribute. A lock of hair
on one side must not dent the other cheek. Reject a profile, different
expression, head tilt or inconsistent scale. These are relative guides in
the model's eye frame, never calibrated physical measurements of the sitter.
"""
import numpy as np
from base import ramp
from portrait_pigment import measurements,span

LEFT=[234,93,132,58,172,136,150,149]
RIGHT=[454,323,361,288,397,365,379,378]


def frame(p,scale):
    v=p[473]-p[468]
    length=np.linalg.norm(v)
    if length<100:return
    x,y=v/length
    if x<.943:return
    return (p-p[[473,468]].mean(0))@np.array([[x,y],[y,-x]])*scale/length


def eye_line(p):
    pairs=[]
    for a,b,u,l,i in ((33,133,159,145,468),(362,263,386,374,473)):
        center=p[i]-.5*np.array([p[a,0]+p[b,0],p[u,1]+p[l,1]])
        pairs.append([*center,p[b,0]-p[a,0],p[u,1]-p[l,1]])
    return np.asarray(pairs)


def compare(concept,front,scale):
    a=frame(concept,scale)
    b=frame(front,scale)
    if a is None or b is None:return
    for p in (a,b):
        if abs(p[1,0])>.098*scale or abs(p[13,1]-p[14,1])>.043*scale:return
        if not 1.26*scale<-p[152,1]<2.21*scale:return
        if np.max(abs(p[LEFT,0]+p[RIGHT,0]))>.22*scale:return
    stable=[1,6,33,133,263,362,13,14,61,291]
    err=np.linalg.norm(a[stable]-b[stable],axis=1)
    if np.median(err)>.064*scale or err.max()>.137*scale:return
    first,second=eye_line(a),eye_line(b)
    if min(first[:,3].min(),second[:,3].min())<.064*scale:return
    if np.max(abs(first[:,2:]-second[:,2:]))>.061*scale:return
    dx=.5*((a[RIGHT,0]-a[LEFT,0])-(b[RIGHT,0]-b[LEFT,0]))
    y=.5*(b[RIGHT,1]+b[LEFT,1])
    if not (np.diff(y)<0).all() or abs(dx).max()>.117*scale:return
    return dict(y=y,width=dx,eyes=first[:,:2]-second[:,:2],scale=scale)


def evidence(fit):
    if hasattr(fit,'casting_comparison'):return fit.casting_comparison
    fit.casting_comparison=None
    if not all((fit.d/(k+'.points.json')).is_file() for k in ('concept','front')):return
    a,b=measurements(fit.d,'concept'),measurements(fit.d,'front')
    result=compare(a,b,fit.cfg.get('pupilSpanMm',62.5))
    if result:
        result.update(concept=a)
        fit.casting_comparison=result
    return result


def direct(fit,optics):
    """Preserve convergence. Correct only shared shifts observed in both eyes."""
    q=evidence(fit)
    if not q:return
    offsets=q['eyes']
    scale=q['scale']
    from pupil import measure
    from raster import read
    p=q['concept']
    pitch=span(p)/scale
    rgb=read(fit.d/'concept.png')
    study=[measure(rgb,p[i],pitch,np.clip(np.ptp(p[i+1:i+5,0])/(2.*pitch),5.3,6.4)) for i in [468,473]]
    support=np.minimum(np.min([s['support'] for s in study],axis=0),optics['support'])
    reliability=ramp(.22,.58,support[0])*ramp(.18,.37,support[1])
    if reliability<.15:return
    common=offsets.mean(0)
    agree=ramp(.97,.28,np.ptp(offsets,0))
    correction=np.clip(common,-.68,.68)*agree*reliability*ramp(.12,.32,abs(common))
    if np.max(abs(correction))<.055:return
    radius=np.mean([r[0] for _,r,_ in fit.eyes])*100.+1.25
    optics['focus']=np.clip(optics['focus']+np.degrees(np.arctan2(correction,radius)),[-3.,-2.8],[3.,3.])
    pupil=np.mean([s['pupilMm'] for s in study])
    shift=np.clip(pupil-optics['pupilRadius'],-.32,.32)*reliability
    optics['pupilRadius']=np.clip(optics['pupilRadius']+shift,1.38,2.77)
    return dict(correctionMm=correction.round(4),pupilDeltaMm=round(float(shift),4),
                observedMm=offsets.round(4),confidence=float(reliability))


def refine(fit):
    """A low-frequency lateral shape constraint in the outer mobile cheek."""
    q=evidence(fit)
    if not q:return dict(applied=False,reason='No stable frontal portrait pair')
    scale=q['scale']
    width=q['width']
    stats=dict(applied=False,halfWidthChangeMm=width.round(4))
    # Require consistent evidence across the buccal and zygomatic arcs.
    baseline=np.median(width[:4])
    support=ramp(.012,.036,abs(baseline)/scale)*ramp(.029,.008,np.std(width[:4])/scale)
    if support<.12:return dict(stats,reason='Within uncertainty or inconsistent contour')
    from conform import islands
    f,_,tag=islands()
    ids=np.unique(f[tag==0])
    x,y,z=((fit.v[ids]-[0.,fit.eye_y,fit.eye_z])*100.).T
    # Keep the orbital hardware, ear attachment, jaw hinge, oral surfaces
    # and front of the chin fixed. Fall off over several support rings.
    ax=np.abs(x)/scale
    weight=ramp(.48,.91,ax)*ramp(1.13,.989,ax)
    # Keep the zygoma constrained by the registered obliques. The lower
    # lateral soft tissue is more exposed in the frontal casting than in
    # those cameras. Ease the correction into the jaw below the cheekbone.
    weight*=ramp(-.38,-.99,y/scale)*ramp(-1.48,-1.14,y/scale)
    weight*=ramp(-1.29,-.74,z/scale)*ramp(-.18,-.56,z/scale)
    smooth=np.convolve(np.pad(width,1,mode='edge'),[.25,.5,.25],mode='valid')
    curve=np.interp(y,q['y'][::-1],smooth[::-1])
    delta=weight*np.sign(x)*support*np.clip(.72*curve,-.022*scale,.022*scale)
    base=fit.v.copy()
    fit.v[ids,0]+=.01*delta
    a,b=f.ravel(),np.roll(f,1,1).ravel()
    length=np.linalg.norm(base[a]-base[b],axis=1)
    ok=length>.0001
    strain=np.linalg.norm(fit.v[a]-fit.v[b],axis=1)[ok]/length[ok]
    if strain.min()<.81 or strain.max()>1.19:
        fit.v[:]=base
        return dict(stats,reason='Local strain')
    return dict(stats,applied=True,peakMm=float(abs(delta).max()),support=float(support))
