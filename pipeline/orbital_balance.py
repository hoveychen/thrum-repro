"""Balance the front eyelid arc, medial return and temporal profile together.

Use the final, post-expression eye loops. The lining should turn under
the globe quickly at the nasal end. At the opposite end the visible globe
must agree with both registered cameras. Retain the fully closed pose.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import unit,ramp
from orbital import visible
from orbital_profile import exposure,sweep
from character_fit import value


def nasal(v,rings,radius):
    """Roll the margin into the measured clearance before the lash roots."""
    p=v[rings]
    boundary=p[0]
    distance=np.linalg.norm(boundary,axis=1)
    available=distance-radius-.35-1.25*ramp(.842,1.,boundary[:,2]/distance)
    mask=ramp(-3.8,-9.6,boundary[:,0])
    shift=gaussian_filter1d(np.clip(available*.68,0.,1.02)*mask,.8,mode='wrap')
    spread=ramp(6.35,0.,np.arange(len(rings)))
    axis=unit(unit(p)*[.34,.16,1.]+[0.,0.,.26])
    return -axis*shift[None,:,None]*spread[:,None,None]


def motion_samples(side):
    """Use the same per-pose lid release and squeeze as the shipped rig."""
    import json,subprocess
    from base import ROOT
    command="""import {studyPoses,studyFrame} from './web/poses.js'
    import {resolveMouth} from './web/performance.js'
    const side=process.argv[1]
    const controls=['eyeSquint','eyeWide','eyeLookOut','eyeLookIn','eyeLookUp','eyeLookDown','cheekSquint']
    const poses=[...Object.values(studyPoses),...controls.map(k=>({[k+side]:1}))]
    const key='eyeBlink'+side
    const samples=poses.flatMap(w=>[0,.42,.77].map(b=>resolveMouth({...w,[key]:b})))
    // The strongest compression can precede the held pose. Include the
    // opening portion of a wink and the final quarter of each cheek lift.
    for(const k of ['full','laugh','stretch','surprise','anger','gentle','compress']){
      for(const b of [.065,.13,.25])samples.push(resolveMouth({...studyPoses[k],[key]:b}))
      for(const t of [.4,.64,.78,.87,.94,.98])samples.push(resolveMouth(studyFrame(k,t)))
    }
    console.log(JSON.stringify(samples))"""
    return json.loads(subprocess.check_output(
        ['node','--input-type=module','-e',command,side],cwd=ROOT))


def safe_limit(samples,faces,delta,offset=None):
    """Guard the swept surface against a fold on its own inner lining."""
    import bpy
    from mathutils.bvhtree import BVHTree
    polygons=faces.tolist()
    def clear(points):
        b=BVHTree.FromPolygons(points.tolist(),polygons,all_triangles=True)
        return not any(i<j and set(polygons[i]).isdisjoint(polygons[j]) for i,j in b.overlap(b))
    limit=1.
    for p,remaining,_ in samples:
        test=p if offset is None else p+remaining*offset
        while limit>.14 and not clear(test+delta*(remaining*limit*1.14)):
            if not clear(test):break
            limit*=.82
    return limit if limit>.15 else 0.


def exposure_limit(fit,side,center,samples,faces,delta,offset,coarse,degree=48.):
    """Test the actual polar cap tessellations used by all three exports.

    A tangential move that clears the neutral eye can reveal a second
    sliver of sclera around the outer corner when the cornea rotates.
    Guard the independent temporal sweep without unwinding the medial fit.
    """
    import cv2
    from scipy.spatial.transform import Rotation
    from anatomy import eye_geometry
    from raster import raster
    sign=1 if side=='Left' else -1
    gaze=np.radians(value(fit,'eyes.focus',[0.,np.degrees(.016)]))
    caps=[]
    for level in range(3):
        g=next(e for e in eye_geometry(fit,{'EyeLeft':None,'EyeRight':None},level) if e.name=='Eye'+side)
        caps.append(((g.v-center)*100.,g.f))
    px=10.
    size=320
    view=Rotation.from_euler('y',-sign*degree,degrees=True).as_matrix()
    def project(p,f):
        xy=(p@view.T)*[px,-px,1.]+[size/2,size/2,0.]
        return raster(xy,f,size)[2]
    def satellites(cap,occ):
        stat=cv2.connectedComponentsWithStats((cap>occ).astype('B'))[2][1:,cv2.CC_STAT_AREA]
        return stat.sum()-stat.max(initial=0)
    limit=1.
    observed={}
    for p,remaining,w in samples:
        def get(k):return w.get(k+side,0.)
        if not any(get('eyeLook'+k) for k in ('Up','Down','Out','In')):continue
        yaw=gaze[0]+sign*((get('eyeLookOut')-get('eyeLookIn'))*.28-.022)
        pitch=gaze[1]+(get('eyeLookUp')-get('eyeLookDown'))*.21
        if (yaw,pitch) not in observed:
            rot=Rotation.from_euler('XYZ',[-pitch,yaw,0]).as_matrix()
            observed[yaw,pitch]=[project(g@rot.T,t) for g,t in caps]
        test=(p+remaining*offset)*[sign,1.,1.]
        direction=remaining*delta*[sign,1.,1.]
        for depth,skin in zip(observed[yaw,pitch],(faces,coarse,coarse)):
            while limit>.11 and satellites(depth,project(test+limit*direction,skin))>.16*px*px:
                if satellites(depth,project(test,skin))>.16*px*px:break
                limit*=.86
    return limit if limit>.12 else 0.


def pad(v,distance,extent):
    """Advance the visible cap by rolling the whole outer lid back.

    The thin inner lining and adjacent lash rail share a rigid translation
    near the canthus. Changing each ring's thickness separately can invert
    the surface at partial closure even if both endpoints remain clear.
    """
    x,y,z=v.T
    where=ramp(-6.,1.,x)*ramp(25.,15.,x)*ramp(-6.,3.,z)*ramp(14.8,5.2,abs(y))
    return distance*where[:,None]*np.c_[extent*ramp(3.2,7.8,x),np.zeros_like(x),-np.ones_like(x)]

def balance(fit,mesh,c,side,rings,sign,tri,depth):
    radius=next(r[0] for center,r,_ in fit.eyes if np.sign(center[0])==sign)*100.
    sc=np.array([100.*sign,100.,100.])
    v=(mesh.v-c)*sc
    # The frontal depth raster uses world x, unlike the mirrored local
    # coordinate used by sweep(). Keep those two conventions distinct.
    def frontal(pos):
        return visible(pos*[sign,1.,1.],tri,depth,sign)
    target=fit.eyeTraces['neutral',side][0]
    before=frontal(v)
    if before is None:return
    guide=value(fit,'eyes.profileOpening')
    area=exposure(v,tri,radius)
    desired=float(guide[int(sign>0)])*.82 if guide and guide[int(sign>0)] else area
    def discrepancy(a,b):
        err=np.abs(a-b)
        return np.array([err.mean(),err[:,:13].mean(),err[:,-13:].mean()])
    initial=discrepancy(before,target)
    delta=nasal(v,rings,radius)
    baseline=v.copy()
    # Do not let a better tear-line return spoil the frontal silhouette.
    for scale in (1.,.84,.68,.5,.28,0.):
        baseline[rings]=v[rings]+scale*delta
        a=frontal(baseline)
        if a is not None and np.max(discrepancy(a,target)-initial-[.033,.087,.017])<0:break
    ids,faces=np.unique(tri,return_inverse=True)
    faces=faces.reshape(-1,3)
    # On a curved lid the coarser triangle chord can sit inside the
    # final Catmull-Clark surface. Check both skin tessellations.
    from distance import topology,transition
    *_,refine,split=topology(mesh)
    keep,lower=transition(mesh.f,refine,split)
    local=np.full(len(mesh.v),-1)
    local[ids]=np.arange(len(ids))
    coarse=local[keep[lower]]
    coarse=coarse[(coarse>=0).all(1)]
    samples=[]
    for w in motion_samples(side):
        pose=v[ids]+sum(d[ids]*sc*w[k] for k,d in mesh.shapes.items() if w.get(k))
        samples.append((pose,1.-w.get('eyeBlink'+side,0.),w))
    scale*=safe_limit(samples,faces,(baseline-v)[ids])
    baseline[rings]=v[rings]+scale*delta
    best=baseline
    best_travel=0.
    cost=abs(desired-area)
    if desired>area+.65:
        axis=unit(baseline*[1.,0.,1.])
        for travel in (.28,.57,.87,1.15,1.36,1.56,1.78,1.96):
            diff=sweep(baseline,travel)-baseline
            for width in (.24,.54,1.):
                change=diff*[width,1.,1.]
                inward=-(change*axis).sum(1)
                excess=np.maximum(0.,inward-.38)
                trial=baseline+change+axis*excess[:,None]
                front=frontal(trial)
                if front is None:continue
                gap=discrepancy(front,target)-initial
                if np.any(gap>[.061,.105,.15]):continue
                after=exposure(trial,tri,radius)
                score=abs(desired-after)+12.*max(0.,gap[-1])+.19*travel
                if score<cost-.04:
                    best=trial
                    cost=score
                    best_travel=travel
    offset=(baseline-v)[ids]
    travel=(best-baseline)[ids]
    limit=safe_limit(samples,faces,travel,offset) if best_travel>0. else 0.
    if limit:limit*=safe_limit(samples,coarse,travel*limit,offset)
    guard=exposure_limit(fit,side,c,samples,faces,travel*limit,offset,coarse) if limit else 1.
    limit*=guard
    change=baseline-v+(best-baseline)*limit
    # A frontal fit can still conceal too much sclera in the two side
    # cameras. Spend the remaining tolerance on a coherent depth change.
    provisional=v+change
    start=exposure(provisional,tri,radius)
    seated=0.
    front=frontal(provisional)
    if desired-start>.68 and front is not None:
        prior_error=discrepancy(front,target)
        trials=[]
        for extent in (.42,.55,.28,.74,.91):
            for amount in (.32,.62,.94,1.18,1.36):
                shift=pad(provisional,amount,extent)
                p=provisional+shift
                front=frontal(p)
                if front is None:continue
                gap=discrepancy(front,target)-prior_error
                if np.any(gap>[.052,.065,.154]):continue
                visible_area=exposure(p,tri,radius)
                if visible_area<=start:continue
                score=abs(desired-visible_area)+6.*max(0.,gap[-1])+.18*amount
                if score<desired-start:
                    trials.append((score,amount,extent))
        trials.sort()
        best_score=desired-start
        attempts=set()
        for score,amount,extent in trials:
            if score>=best_score:break
            if extent in attempts:continue
            attempts.add(extent)
            extra=pad(provisional,amount,extent)
            candidate=extra[ids]
            base=(provisional-v)[ids]
            fraction=safe_limit(samples,faces,candidate,base)
            if fraction:fraction*=safe_limit(samples,coarse,candidate*fraction,base)
            if fraction:fraction*=exposure_limit(fit,side,c,samples,faces,candidate*fraction,base,coarse)
            if not fraction:continue
            p=provisional+extra*fraction
            front=frontal(p)
            if front is None:continue
            gap=discrepancy(front,target)-prior_error
            after=exposure(p,tri,radius)
            new_score=abs(desired-after)+6.*max(0.,gap[-1])+.18*amount*fraction
            if new_score<best_score and np.all(gap<=[.052,.065,.154]):
                change=p-v
                best_score=new_score
                seated=amount*fraction
    # Spend the measured clearance on the neutral rim only. At full
    # blink the existing shared contact line remains exactly unchanged.
    mesh.v+=change/sc
    mesh.shapes['eyeBlink'+side]-=change/sc
    return dict(frontMm=discrepancy(frontal(v+change),target).round(4).tolist(),
                beforeMm=initial.round(4).tolist(),targetAreaMm2=round(desired,3),
                beforeAreaMm2=area,finalAreaMm2=exposure(v+change,tri,radius),
                nasalMm=round(float(np.linalg.norm(delta,axis=2).max()*scale),3),
                seatedMm=round(seated,3),temporalMm=round(best_travel*limit,3),exposureScale=round(guard,3))
