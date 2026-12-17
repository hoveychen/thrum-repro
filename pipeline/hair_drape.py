"""Resting garment fit. Inputs are head-local master guides in millimetres."""
from dataclasses import replace
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from base import unit, ramp
from hair_segments import resolve


def lengths(p):
    return np.linalg.norm(np.diff(p,axis=1),axis=2).sum(1)


def settle(contact,p):
    """Slide obstructed ends over the upper envelope, preserving curl and arc length.

    Compare a lifted path and several outward slides with the original cut-back.
    Smooth the displacement rather than the hair. Limit travel for buried locks
    and reject a slide that stretches the hair or creates a long chord.
    """
    from hair_guides import sample
    baseline=p.copy()
    count=contact.trim(baseline)
    changed=np.flatnonzero((baseline!=p).any((1,2)))
    info=dict(obstructed=count,bent=0,fallback=count)
    if not len(changed):return baseline,info
    q=p[changed]
    cut=baseline[changed]
    arc=np.linalg.norm(np.diff(q,axis=1),axis=2)
    total=arc.sum(1)
    run=np.cumsum(np.c_[np.zeros(len(q)),arc],axis=1)
    gap=contact.height(q)+2.4-q[...,1]
    gap[:,:2]=-np.inf
    hit=np.argmax(gap>0,axis=1)
    start=run[np.arange(len(q)),hit]
    influence=ramp(-24.,10.,run-start[:,None])*ramp(0,14,run)
    radial=q[:,:,[0,2]]-contact.center[[0,2]]
    direction=unit(gaussian_filter1d(radial,3.,axis=1,mode='nearest'))
    # Retain the existing conservative solution when a shoulder is too high.
    best=cut.copy()
    cost=np.maximum(0,total-lengths(cut))
    used=np.zeros(len(q),bool)
    for shift in (0.,7.,15.,24.,32.):
        test=q.copy()
        test[:,:,[0,2]]+=direction*(shift*influence)[...,None]
        rise=np.maximum(0.,contact.height(test)+3.6-test[...,1])
        rise[:,:2]=0.
        lift=gaussian_filter1d(maximum_filter1d(rise,5,axis=1),1.25,axis=1,mode='nearest')
        test[:,:,1]+=np.maximum(lift,rise)*ramp(0.,10.,run)
        d=lengths(test)
        # Reparameterise along the bent path, never extending beyond the tip.
        test=sample(test,np.linspace(0,1,q.shape[1])*np.minimum(1.,total/np.maximum(d,1.e-6))[:,None])
        test[:,0]=q[:,0]
        safe=(contact.height(test[:,2:])+2.5<=test[:,2:,1]).all(1)
        dev=np.linalg.norm(test-q,axis=2)
        loss=np.maximum(0,total-lengths(test))
        score=loss+.20*dev.max(1)+.08*np.abs(total-d)
        take=safe&(score<cost)&(dev.max(1)<45)&(d<1.17*total)
        best[take]=test[take]
        cost[take]=score[take]
        used|=take
    baseline[changed]=best
    info.update(bent=int(used.sum()),fallback=int(count-used.sum()),
                cutBackMm=round(float((total-lengths(cut)).sum()),2),
                retainedMm=round(float((lengths(best)-lengths(cut)).sum()),2))
    return baseline,info


def guard_spans(s,p,cubic=True):
    """Catch chords spanning an open seam or a thin collar between height samples."""
    surface=getattr(getattr(s,'contacts',None),'outfit',None)
    if surface is None:return 0
    from hair_guides import sample
    ids=np.arange(len(p))
    changed=0
    for attempt in range(6):
        q=p[ids]
        bad=surface.trace(q,0.)>=0
        if cubic:bad|=surface.curves(q,0.)[0]>=0
        hit=bad.any(1)
        if not hit.any():return changed
        ids=ids[hit]
        if not attempt:changed=len(ids)
        q=q[hit]
        end=bad[hit].argmax(1)
        if not end.all():raise ValueError('Outfit reaches a hair root')
        arc=np.cumsum(np.linalg.norm(np.diff(q,axis=1),axis=2),axis=1)
        length=arc[np.arange(len(ids)),end-1]
        fraction=(length/np.maximum(arc[:,-1],1.e-6))[:,None]
        fitted=sample(q,fraction*np.linspace(0,1,q.shape[1]))
        fitted[:,0]=q[:,0]
        resolve(s,fitted,4 if cubic else 1)
        p[ids]=fitted
    raise ValueError('Unable to clear the outfit between guide samples')


def dress(s,master):
    """Make an outfit-specific copy. Neither the cut nor the bindings are edited."""
    if not getattr(s,'contacts',None):return master
    p,stats=settle(s.contacts,master.points)
    s.drape=stats
    s.trimmed=stats['fallback']
    ids=np.flatnonzero((p!=master.points).any((1,2)))
    if len(ids):
        q=s.clear(p[ids],.4,rooted=s.cfg['volume'])
        q[:,0]=master.points[ids,0]
        resolve(s,q)
        p[ids]=q
    extra=guard_spans(s,p)
    if extra:stats['spanCorrections']=extra
    if not len(ids) and not extra:return replace(master,points=p)
    ratio=np.minimum(1.,lengths(p)/np.maximum(.001,lengths(master.points)))
    return replace(master,points=p,soft=master.soft*ratio**1.56,
                   release=np.minimum(1.,master.release/np.maximum(.001,ratio)))
