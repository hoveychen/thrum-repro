"""Seat a spread vowel without running the lower lining across a tooth.

A clean profile can hide a flap in front of the last visible crown. When
there is room behind the incisors, part of the opening can be backed by
the raised blade of the tongue. This is inference, never a new observation.
The same moving surfaces are used in every camera and portable export.
"""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import qmc
from base import ramp
from buccal import camera
from lining_clearance import channels,paths
from lining_section import coverage
from spread_contact import CHANNELS,Passage,contacts_on_blade,moving,MARGIN_MM
from voice_lining import Sweep,banks,row_clearance


def exposed(poses,rail,center,rate=10):
    """The same fold can be hidden head-on but cut a cusp in an oblique view."""
    views=[coverage(poses,rail,center,rate,yaw=a) for a in (0.,25.)]
    if not all(views):return
    def measure(move):
        return max(f(move)[0] for f in views)
    return measure


def withdraw(meshes,rails,pivots,steps):
    """Keep the greatest return that stays behind the visible crowns.

    Check the full transition after each reduction. A smaller excursion
    is not necessarily safe during handoff to a neighbouring shape.
    """
    v,t,ds=meshes['Mouth']
    cheek=channels('E')
    key,arc=cheek
    if key not in ds or arc not in ds:return
    vowel=paths(steps)['E'][-1]
    anchor=pivots(vowel)
    still={k:a for k,a in vowel.items() if k not in cheek}
    poses=posed(meshes,still)
    layers=None
    changes={k:ds[k].copy() for k in cheek}
    study=[]
    for j,r in enumerate(rails):
        nodes=r[2]
        motion=np.stack([ds[k][nodes] for k in cheek])
        extent=np.linalg.norm(motion[0],axis=2).max()
        if not extent:continue
        measure=exposed(poses,r,anchor[j])
        if not measure:continue
        start=measure(motion[0])
        # Ignore a sub-pixel contour difference at the working scale.
        if start<=.01:continue
        if layers is None:layers=banks(meshes,rails,steps,'E')
        pinned=np.unique(np.concatenate([g.faces[b].ravel() for g,_,b in layers]))
        if motion[:,np.isin(nodes,pinned)].any():continue
        check=Sweep(layers,nodes)
        # One projection sample per step. Preserve an existing return
        # on a different side and both of its original control curves.
        count=int(np.ceil(extent*10.))
        for fraction in np.arange(count-1,-1,-1)/count:
            cut=measure(fraction*motion[0])
            if cut>.01 or not check.accepts((fraction-1.)*motion):continue
            for k,change in zip(cheek,fraction*motion):changes[k][nodes]=change
            study.append(dict(side=int(r[0]),initialMm2=start,finalMm2=cut,
                              retained=float(fraction)))
            break
    if not study or not all(d.any() for d in changes.values()):return
    return changes,study


def posed(meshes,w):
    return {name:(v+sum(ds[k]*a for k,a in w.items() if k in ds),t)
            for name,(v,t,ds) in meshes.items()}


def support(poses,center,side,rate):
    """Projected clearance at the actual turn, omitting the previous tongue."""
    view=camera(poses,center,side,True,rate)
    if not view:return
    project,_,_,fields,gap=view
    measure=row_clearance(gap,rate)
    if not measure:return
    front=np.maximum.reduce([d for k,d in fields.items() if k!='Tongue'])
    aperture=(front<-9999.)&gap
    end=np.flatnonzero(gap.any(0))[-1]
    band=gap&(end-np.arange(gap.shape[1])<2.6*rate)
    core=cv2.erode(gap.astype('B'),np.ones((3,3),'B')).astype(bool)&band
    if core.sum()>.25*rate**2:band=core
    t=poses['Tongue'][1]
    def backing(v):
        unbacked=aperture&(project(v,t)<-9999.)
        return float((unbacked&band).sum()/band.sum()),float(measure(unbacked))
    return backing


def acceptable(readings):
    return all(gap<.018 and width>=2.25 for gap,width in readings)


def exposure(poses,center,rate):
    """Newly visible tongue area and newly occluded enamel, both halves."""
    views=[]
    t=poses['Tongue'][1]
    for side in (-1,1):
        view=camera(poses,center,side,False,rate)
        if not view:return
        project,_,_,fields,_=view
        front=np.maximum.reduce([d for k,d in fields.items() if k!='Tongue'])
        covered=front>=fields['Tongue']
        half=np.arange(front.shape[1])>=27.*rate
        views.append((project,front,covered&half,front==fields['Teeth']))
    def measure(v):
        area=cut=0
        for project,front,masked,enamel in views:
            new=(project(v,t)>front)&masked
            area+=new.sum()
            cut+=(new&enamel).sum()
        return float(area/rate**2),float(cut/rate**2)
    return measure


def proposals(poses,meshes,free):
    """Use the current blade sections and the lingual wall of the incisors."""
    teeth=poses['Teeth'][0]
    jaw=meshes['Teeth'][2].get('jawOpen')
    if jaw is None:return
    lower=np.linalg.norm(jaw,axis=1)>.0001
    incisors=teeth[lower&(abs(teeth[:,0])<4.)]
    if not len(incisors):return
    wall=incisors[:,2].min()
    edge=incisors[:,1].max()
    x,y,z=poses['Tongue'][0].T
    if z.max()>=wall:return
    along=z.max()-z
    pivot=x[along<3.].mean()
    cap=np.arange(0.,39.,.8)
    bounds=[]
    for a in cap:
        use=abs(along-a)<2.5
        if not use.any():use=abs(along-a)<4.
        if not use.any():return
        bounds.append([*np.percentile(y[use],[8,94]),max(.1,abs(x[use]).max())])
    lo,top,width=[np.interp(along,cap,gaussian_filter1d(b,1.5)) for b in np.array(bounds).T]
    section=np.clip((y-lo)/np.maximum(top-lo,4.7),0.,1.1)
    fore=ramp(34.,7.,along)*free
    column=x-pivot
    center=fore*ramp(18.,7.,abs(column))
    # Sample spread, height, leading edge and the angle below the tip.
    # This is a bounded search in millimetres, not a population average.
    for a,b,c,d,e,f,g in qmc.Sobol(7,scramble=True,seed=421).random_base2(10):
        reach=wall-z.max()+1.75-5.*a
        height=2.+6.*b
        tip=edge+.4-6.*c
        lift=.37+.53*d
        gathering=.51+.48*e
        curl=-.8+3.*f
        retreat=3.1*g
        goal=height+(tip-height)*np.exp(-.5*((along+curl)/3.3)**2)
        goal-=np.minimum(4.,(column/(.58*width))**2)*1.3
        rise=(goal-top)*(lift+(1.-lift)*section)*fore
        side=(pivot*(1.-ramp(16.,28.,along))+column)*(gathering-1.)*fore
        yield np.c_[side,rise,reach*center-fore*retreat*(1.-section)]


def candidate_score(v,edges,lengths,delta,measure):
    """Prefer a small reveal and low strain. Never obscure another tooth."""
    q=v+delta
    area,cut=measure(q)
    if cut>0.:return
    strain=np.linalg.norm(q[edges[:,0]]-q[edges[:,1]],axis=1)/lengths
    if not np.all(strain>0.):return
    stretch=np.abs(np.log(strain))
    score=.28*area+3.*np.percentile(stretch,98)+.85*stretch.max()
    return float(score+.035*np.linalg.norm(delta,axis=1).max()),area


def coordinate(meshes,rails,pivots,study=None,steps=53):
    """Keep the supported initial fit if no fully checked alternative exists."""
    # Do not replace a resolved, photographed tongue contour. A captured
    # exterior with no visible tongue still has an inferred interior.
    if study and len(study.get('mouth',{}).get('regions',{}).get('tongue',[]))>=4:return
    v,t,ds=meshes['Tongue']
    if any(k in ds for k in CHANNELS):return
    result=withdraw(meshes,rails,pivots,steps)
    if result is None:return
    changes,report=result
    p,faces,oral=meshes['Mouth']
    trial={**meshes,'Mouth':(p,faces,{**oral,**changes})}
    w=paths(steps)['E'][-1]
    poses=posed(trial,w)
    corners=pivots(w)
    views=[support(poses,c,s,12) for c,(s,*_) in zip(corners,rails)]
    measure=exposure(poses,corners.mean(0),12)
    if not all(views) or not measure:return
    current=poses['Tongue'][0]
    before=[f(current) for f in views]
    outcome=dict(side=report,afterRetraction=before)
    if acceptable(before):
        return changes,{},dict(**outcome,mode='lining')
    guard=Passage(trial,steps)
    free=guard.available(current)
    edges=np.unique(np.sort(np.stack((t,np.roll(t,-1,1)),axis=2).reshape(-1,2),1),axis=0)
    lengths=np.linalg.norm(current[edges[:,0]]-current[edges[:,1]],axis=1)
    if not np.all(lengths>0.):return
    ranked=[]
    key,arc=CHANNELS
    frame=[[0,0]]
    for delta in proposals(poses,trial,free):
        after=[f(current+delta) for f in views]
        if not acceptable(after):continue
        grade=candidate_score(current,edges,lengths,delta,measure)
        if grade is None:continue
        # Reject the inexpensive single-frame contacts first. Even the
        # best remaining score still needs the entire continuous sweep.
        candidate={key:delta}
        proposed={**trial,'Tongue':(v,t,{**ds,**candidate})}
        hit=contacts_on_blade(proposed,[w],np.array(frame),moving(t,candidate),MARGIN_MM)
        if any(f.any() for f in hit.values()):continue
        ranked.append((*grade,delta,after))
    for _,area,delta,after in sorted(ranked,key=lambda a:a[0])[:40]:
        for rise,delay in ((0.,0.),(.04,.075),(.08,.15),(.11,.24)):
            proposal={key:delta}
            if rise:proposal[arc]=delta*[0.,rise,-delay]
            if guard.accepts(proposal):
                return changes,proposal,dict(**outcome,mode='inferred blade',visibleMm2=area,
                    addedToothCutMm2=0.,after=after,maxTravelMm=float(np.linalg.norm(delta,axis=1).max()))
