"""Seat and shape the tongue in the moving lower dental arch.

The occlusal view constrains lateral reach, the profile constrains setback,
and the front camera measures the dorsal contour at each pose. A pose with
the tip obscured by enamel supplies a bound, not a landmark.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import ramp

def evidence(fit):
    from returns import get
    # In a profile crop the relative coordinate is independent of head
    # translation. Only trust a useful sample of both lower row and tongue.
    out=dict(setback=7.65,confidence=.22)
    scene=get(fit,'jaw','profile')
    if scene:
        seg,A,b,R,offset=scene
        measures=[]
        for code in (3,6):
            y,x=np.where(seg==code)
            if len(x)<230:continue
            u,v=(np.c_[x,y]@A+b).T
            measures.append(np.percentile(u,1.3))
        if len(measures)==2:
            dt=measures[1]-measures[0]
            if 1.<dt<15.:
                out.update(setback=float(.88*np.clip(dt,4.2,12.)+.12*7.65),confidence=.68)
    return out

def expand(fit,goal,section,along,region,span,arches,w):
    """Expand the mobile dorsal shoulders to the measured visible width.

    Project the real upper and lower teeth and gingiva from inside the
    mouth, once per pose. A tongue may widen between the molars as the
    jaw drops. Its ventral surface must stay inside the moving arch.
    """
    import cv2
    from raster import raster,sample
    from base import triangles
    extent=np.ptp(region[:,0])
    x,y,z=goal.T
    width=.5*np.clip(.7*extent+.3*span,23.,41.)
    extension=np.clip(width-np.percentile(abs(x[along<30]),98),.0,6.1)
    if extension<.02:return
    rise=ramp(.055,.54,section)
    edge=ramp(1.7,11.4,abs(x))
    roll=ramp(1.6,9.3,along)*ramp(41.,24.,along)
    pad=extension*edge*roll*(.31+.69*rise)
    # The visible profile includes an upper shoulder at either side of
    # the blade. Gently widen this area above the inner cusps, but keep
    # the underside tucked in when passing the mandibular premolars.
    rim=ramp(.22,.91,section)*ramp(5.,12.5,along)*ramp(34.,24.,along)
    pad+=edge*rim*np.clip(width-13.,.65,5.8)*.51
    # Roll the free lateral margin towards the nearer cheek teeth. Each
    # visible shoulder has a narrow upper turn, a full midsection and a
    # soft return to the underside. Avoid a straight-sided extruded blade.
    shoulder=ramp(5.,11.,along)*ramp(33.,22.,along)
    side=ramp(7.5,13.4,abs(x))*shoulder
    flank=np.exp(-((section-.585)/.213)**2)
    pad+=side*(flank*1.63-.93*ramp(.714,.97,section))
    pad=np.maximum(0,pad)
    y+=side*(.74*flank-.63*ramp(.77,.96,section))
    z+=side*(1.9*flank+.86*ramp(.51,.91,section))
    # From the median plane, the first wall in each direction is the
    # interior limit. Enlarge it by a soft allowance for interpolation
    # between poses and the finite thickness of the papillae.
    pixels=5
    def yz(v):
        return (v[:,[2,1]]+[74.,40.])*pixels
    for side in (-1,1):
        chosen=x*side>0.
        depths=[]
        for part in arches:
            p=100*(part.v-fit.dental_origin+sum(a*part.shapes[k] for k,a in w.items() if k in part.shapes))
            t=triangles(part.f) if part.f.shape[1]==4 else part.f
            tri=t[(side*p[t,0]).min(1)>.15]
            if not len(tri):continue
            u=np.c_[yz(p),-side*p[:,0]]
            depths.append(-raster(u,tri,400,310)[2])
        if not depths:continue
        wall=np.minimum.reduce(depths).clip(0,29)
        wall=cv2.erode(wall,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(31,35)))
        target=sample(wall,yz(goal)[chosen])-1.16+.86*rim[chosen]
        room=np.maximum(0,target-abs(x[chosen]))
        # Saturate smoothly at the arch to prevent a hard plane at contact.
        add=pad[chosen]
        x[chosen]+=side*room*np.tanh(add/np.maximum(room,.05))

def floor_clearance(fit,v,arches):
    """Set the folded tip behind the swept lower gingival return.

    The mandible slides back as it starts to drop. The thickest part of
    its hidden inner wall can pass through the resting blade before the
    visible, posed tongue has started to lift. Use the actual lower arch
    and its jaw motion to bound the unobserved seated position.
    """
    gum=next((a for a in arches if a.name=='Gingiva'),None)
    if gum is None:return
    q=(gum.v-fit.dental_origin)*100.
    moving=np.linalg.norm(gum.shapes['jawOpen'],axis=1)>1.e-6
    x,y,z=v.T
    central=moving&(abs(q[:,0])<10.)&(q[:,1]<0.)
    if not central.any():return
    lower=np.percentile(y[z>z.max()-7.],4.)
    rear=[]
    for a in np.linspace(0.,.26,9):
        wall=q+100.*a*(gum.shapes['jawOpen']+4.*(1-a)*gum.shapes.get('__jawArc',0.))
        band=central&(wall[:,1]>=lower-1.6)
        if band.any():rear.append(wall[band,2].min())
    if not rear:return
    # Move a section of the anterior tongue as one, with a slow fade
    # towards the immobile root. The subsequent open-jaw solve still
    # uses the measured setback from the photographed incisor.
    shift=np.clip(z.max()-min(rear)+.64,0.,6.)
    z-=shift*ramp(28.,5.,z.max()-z)*ramp(18.,8.,abs(x))


def lateral_pad(goal,along,region,home):
    """Round the free margin through the vertical span of a visible blade.

    The deep tongue root can occupy the same image pixels as the visible
    blade. Estimate the envelope from the capture, then move only the
    shallow lateral bands. Keep pressure off the underside. The continuous
    motion solve will release these contacts against the measured teeth.
    """
    x,y,z=goal.T
    X,H,L=region.T
    central=abs(X)<6.
    if central.sum()<3:return
    top=np.quantile(H,.78)-home
    bottom=np.median(L[central])-home
    span=top-bottom
    width=np.ptp(X)*.5
    if not (10.<width<23. and 4.<span<24.):return
    f=(top-y)/span
    forward=ramp(2.6,7.36,along)*ramp(23.5,13.7,along)
    side=ramp(.45,.794,abs(x)/width)*forward
    flank=np.clip((f-.39)/.5,-1.23,1.3)
    target=width*(1.124-.191*flank**2-.022*ramp(.28,.03,f))
    change=np.clip(target-abs(x),-1.6,4.95)
    x+=np.sign(x)*side*change*ramp(1.075,.64,f)
    # Tilt the upper edge up behind the maxilla while the lateral roll
    # sits forward beside the premolar. No rigid movement at the tip.
    y+=ramp(.43,.066,f)*side*.66
    z+=side*(2.87*np.exp(-((f-.56)/.29)**2)-1.21*ramp(.29,.06,f))


def round_blade(goal,faces,along,region,origin,measured):
    """Match the visible shoulder roll on the posed tongue, in local mm.

    Estimate the current depth slope over the same visible rows as the
    photographs. Integrate the symmetric residual from the centre out, with
    a smooth limit near the outer wall. Preserve the position of the tip,
    the seated underside and the throat. No camera data is needed at runtime.
    """
    from base import triangles
    from raster import raster
    curve=np.asarray(measured)
    if curve.shape!=(9,2) or not np.isfinite(curve).all() or faces is None:return
    frac,desired=curve.T
    if np.any(np.diff(frac)<=0):return
    f=triangles(faces)
    X,Y,Z=region.T
    width=.5*np.ptp(X)
    if not 10.<width<24. or not np.all(np.diff(X)>0):return
    # Compare in the central camera. A missing limb of the silhouette
    # supplies no gradient. Never sample through the outline of the tongue.
    rate=7.
    p=goal*[rate,-rate,1]+[196.,126.,0.]
    hit,_,depth=raster(p,f,392,364)
    iy,ix=np.where((hit[:,2:]>=0)&(hit[:,:-2]>=0)&(hit[:,1:-1]>=0))
    ix+=1
    x=(ix+.5-196.)/rate
    y=(126.-iy-.5)/rate
    tx=x+origin[0]
    high,low=np.interp(tx,X,Y)-origin[1],np.interp(tx,X,Z)-origin[1]
    use=(tx>=min(X))&(tx<=max(X))&(high-low>1.8)
    use&=(y>low+.16*(high-low))&(y<high-.19*(high-low))
    slope=np.sign(x)*.5*rate*(depth[iy,ix-1]-depth[iy,ix+1])
    radial=abs(x)/width
    knots=[]
    for r in frac:
        keep=use&(abs(radial-r)<.068)&(abs(slope)<3.15)
        if min(np.sum(keep&(x>0)),np.sum(keep&(x<0)))<12:continue
        slope0=.5*sum(np.median(slope[keep&(x*side>0)]) for side in (-1,1))
        knots.append([r,slope0])
    if len(knots)<6:return
    coord,prior=np.array(knots).T
    # Integrate the weighted normal residual. Removing the mean on the
    # central portion keeps the fitted forward reach largely unchanged.
    residual=desired-np.interp(frac,coord,prior)
    grad=gaussian_filter1d(np.clip(residual,-1.4,1.4),.66)
    u=np.r_[0.,frac,.95,1.05]
    grad=np.r_[0.,grad,.42*grad[-1],0.]
    dz=np.r_[0.,np.cumsum(-.5*width*(grad[1:]+grad[:-1])*np.diff(u))]
    dz-=np.mean(dz[1:6])
    delta=4.2*np.tanh(dz/4.2)
    shift=np.interp(abs(goal[:,0])/width,u,delta)
    # Bring the new profile to rest smoothly on both sides of the arch.
    cover=ramp(.12,6.,along)*ramp(40.,22.,along)
    goal[:,2]+=.94*cover*shift


def reach(fit,v,delta,arches=None,faces=None):
    from character_fit import value
    from articulation import pose_weights
    from dentition import jaw_samples,jaw_delta
    control=pose_weights()
    samples=jaw_samples(fit)
    anchor=np.array(fit.identity['incisorOrigin'])
    recess=value(fit,'tongue.setback') or evidence(fit)['setback']
    home=(fit.dental_origin[1]-fit.eye_y)*100
    roll_target=value(fit,'tongue.crossSection',[])
    width,height=value(fit,'tongue.visibleEnvelope',[32.,10.])
    x,y,z=v.T
    along=z.max()-z
    fore=ramp(31.,8.,along)
    side=ramp(6.5,17.,abs(x))
    measured={}
    for key,item in fit.studies.items():
        w=control[key]
        m=item['mouth']
        channel='__'+key
        if w.get(channel,0.)<.85:continue
        origin=v+100*sum(amt*delta[j] for j,amt in w.items() if j in delta)
        region=np.array(m.get('regions',{}).get('tongue',[]))
        q=samples.get(channel,(0.,w.get('jawOpen',0.)))[1]
        if q<.19 or m['aperture']<8.5 or len(region)<4 or m.get('tongueFraction',0)<.064:
            measured[channel]=origin
            continue
        tip=anchor+jaw_delta(fit,anchor,q)
        show=ramp(.12,.29,q)
        # Match the leading contour against the lower incisor in the SAME
        # camera. Keep the pointed tip behind the unseen lingual surface.
        target=tip[2]-recess
        reach=np.clip(target-origin[:,2].max(),0.,13.4)
        goal=origin.copy()
        goal[:,2]+=reach*fore*(1.-.33*side)
        goal[:,0]*=1.+(.05+.031*ramp(0,11,along))*ramp(22,9.,along)
        # Fit the dorsal roll along the centre line from the visible rim
        # back towards the root. Carry thickness under the unseen blade.
        grid=np.arange(0.,38.,1.)
        levels=[]
        for a in grid:
            near=abs(along-a)<2.06
            if near.sum()>2:levels.append([a,*np.percentile(y[near],[4,98])])
        if len(levels)<7:continue
        line,low,high=np.array(levels).T
        a,b=[np.interp(along,line,gaussian_filter1d(s,1.38)) for s in (low,high)]
        section=np.clip((y-a)/np.maximum(2.5,b-a),0,1.04)
        crest=np.quantile(region[:,1],.615)-home
        # The underside remains seated on the moving floor of the mouth.
        # Sliding an entire cross section up to the dorsal observation
        # would expose a hollow opening underneath the blade in profile.
        depth=goal[:,2].max()-goal[:,2]
        travel=np.clip((depth+.66)/(14.5+.11*recess),0.,1.)
        edge=tip[1]-1.84
        top=edge+(crest-edge-.96)*np.sin(.5*np.pi*travel)**1.17
        tip_round=ramp(5.,.0,depth)
        floor=tip[1]-4.85+.023*depth+.68*tip_round
        roll=np.exp(-((abs(x)-7.7)/5.7)**2)*.56
        groove=.73*np.exp(-((x+.38*np.sin(z*.25))/2.21)**2)
        top+=roll-.88*groove*ramp(.69,7.,depth)
        # The upper row masks part of the rear surface. Treat these
        # observations as a lower bound, then lift the visible shoulders
        # of the tongue to the fitted upper contour. Taper at the tip.
        profile=gaussian_filter1d(region[:,1],1.47)
        observed=np.interp(goal[:,0],region[:,0],profile)-home
        height_error=np.clip(observed-crest,-1.47,1.39)
        shoulder=ramp(5.,13.4,depth)*ramp(34.,24.,depth)
        top+=shoulder*(1.71+height_error*.688)
        top-=ramp(8.7,14.4,abs(x))*ramp(.82,1.,section)*.55
        # Preserve a shallow median sulcus without amplifying the groove
        # already present in the dorsal surface of the template.
        center=np.exp(-((x+.24*np.sin(z*.25))/3.03)**2)*ramp(1.7,7.,depth)
        section=section+(1-section)*center*ramp(.33,.79,section)*.68
        surface=floor+(top-floor)*(.35*section+.65*ramp(-.17,.92,section))
        goal[:,1]+=(surface-goal[:,1])*ramp(32.,18.,along)
        # Fill the lateral edge gently without moving the base through
        # the gingival sulcus or the inner points of the lower molars.
        goal[:,0]*=1.+(-.173+.302*ramp(.08,.72,section))*ramp(27.,10.,along)
        goal[:,2]-=4.2*ramp(.83,.03,section)*ramp(20.,5.,along)
        if arches:
            expand(fit,goal,section,along,region,width,arches,w)
        lateral_pad(goal,along,region,home)
        round_blade(goal,faces,along,region,[fit.dental_origin[0]*100,home],roll_target)
        measured[channel]=origin+show*(goal-origin)
    # Share the jaw-study motion with the isolated jaw axis. Counteract it
    # in the consonants and smile shapes, preserving their own observations.
    if '__jaw' in measured:
        w=control['jaw']
        p=v+100*sum(amt*delta[j] for j,amt in w.items() if j in delta)
        delta['jawOpen']+=(measured['__jaw']-p)*.0094
    for channel,goal in measured.items():
        w=control[channel[2:]]
        p=v+100*sum(amt*delta[j] for j,amt in w.items() if j in delta)
        diff=(goal-p)*(.01/w[channel])
        if abs(diff).max()>1.e-7:delta[channel]=delta.get(channel,0.)+diff


def seat(fit,v,faces,delta,arches):
    """Project lateral tongue contacts back through the active blend shapes.

    The inner wall moves with the mandible, while the maxilla stays fixed.
    End points alone do not guarantee clearance half way into a laugh. Test
    blends from a smile and open jaw with the unsmoothed control surface so
    the LOD0 limit surface and its lower levels keep the same motion.
    """
    import bpy
    from mathutils.bvhtree import BVHTree
    from base import ROOT,triangles
    from conform import neighbor
    import subprocess,json
    request="""import {studyPoses as p,studyFrame,resolvePoses,mixPose} from './web/poses.js'
      const rows=[]
      for(const [a,b] of [[p.full,p.laugh],[p.full,p.A],[p.full,p.stretch],
        ...Object.values(p).filter(v=>v.jawOpen>.08).map(v=>[{},v]),
        [p.closedSmile,p.jaw],[p.laugh,p.jaw],[p.jaw,p.A],[p.jaw,p.O],[p.gentle,p.laugh]]){
        if(!a||!b)continue
        for(let i=0;i<=16;i++)rows.push(resolvePoses(mixPose(a,b,i/16)))
      }
      // Resolve the moving performance too. The shape correctives can reach
      // their maximum between keys, particularly at the back of the tongue.
      for(const [key,pose] of Object.entries(p)){
        if(!(pose.jawOpen>.06))continue
        for(let i=1;i<48;i++)rows.push(resolvePoses(studyFrame(key,i/48)))
      }
      // A user dragging just the jaw control also applies the hinge arc.
      // Keep the uncorrected interpolation below for standard morph players.
      for(let i=1;i<80;i++)rows.push(resolvePoses({jawOpen:i/80}))
      console.log(JSON.stringify(rows))"""
    frames=json.loads(subprocess.check_output(['node','--input-type=module','-e',request],cwd=ROOT))
    frames.extend([dict(jawOpen=i/12) for i in range(13)])
    def tree(p,t):
        return BVHTree.FromPolygons(p.tolist(),t.tolist(),all_triangles=True)
    jaw=arches[0]
    rest=(jaw.v-fit.dental_origin)*100
    t=triangles(jaw.f) if jaw.f.shape[1]==4 else jaw.f
    support=t[(np.min(abs(rest[t,0]),axis=1)>6)&(rest[t,2].min(1)<-11)]
    if not len(support):return
    lower=np.linalg.norm(jaw.shapes['jawOpen'][support[:,0]],axis=1)>1.e-6
    tri=triangles(faces)
    W=neighbor(len(v),faces)
    def pose(p,m,w):
        return p+sum(m[k]*(100*a) for k,a in w.items() if k in m and a)
    cache=[]
    for w in frames:
        teeth=pose(rest,jaw.shapes,w)
        cache.append((w,tree(teeth,support)))
    direction=np.sign(v[:,0])
    for step in range(9):
        retreat={}
        for w,arch in cache:
            p=pose(v,delta,w)
            pairs=tree(p,tri).overlap(arch)
            if not pairs:continue
            u,b=np.asarray(pairs).T
            keys=[k for k in w if k.startswith('__') and k[2:] in fit.studies and w[k]>.2 and k in delta]
            if not keys and w.get('jawOpen',0)>.19:keys=['jawOpen']
            if not keys:continue
            k=max(keys,key=w.get)
            guards=retreat.setdefault(k,np.zeros((len(v),2)))
            for floor in range(2):
                use=tri[u[lower[b]==floor]].ravel()
                guards[use,floor]=np.maximum(guards[use,floor],.47/max(.28,w[k]))
        if not retreat:break
        for k,r in retreat.items():
            for _ in range(4):r=np.maximum(r,.79*(W@r))
            delta[k][:,0]-=.0092*direction*np.max(r,axis=1)
            delta[k][:,1]+=.0027*(r[:,1]-r[:,0])


def oral_sweeps():
    """Resolve the same nonlinear correctives used by the viewer.

    The lip can uncover the last premolar half way into an expression,
    especially on the reduced mesh. Check transitions as well as keys.
    """
    import json,subprocess
    from base import ROOT
    request="""import {studyPoses as p,resolvePoses,mixPose} from './web/poses.js'
      const rows={}
      for (const [k,start] of [['A',p.full],['laugh',p.full],['stretch',p.full],['jaw',{}]]){
        rows[k]=Array.from({length:15},(_,j)=>resolvePoses(mixPose(start,p[k],.37+.042*j)))
      }
      console.log(JSON.stringify(rows))"""
    return json.loads(subprocess.check_output(['node','--input-type=module','-e',request],cwd=ROOT))


def preserve_enamel(fit,tongue,skin,arches,lod):
    """Keep the projected rear dentition clear of a widened lateral roll.

    The wall test in expand protects depth at each local section. A camera
    can still see the anterior roll in front of a more distant molar. Solve
    for the smallest smooth reduction in breadth on the actual LOD, without
    moving the tip, jaw, rest mesh or midline. No change on clear poses.
    """
    from base import triangles
    from raster import raster
    from articulation import pose_weights
    from compact_fit import tongue_targets
    studies=tongue_targets(fit).studies
    teeth=next(t for t in arches if t.name=='Teeth')
    def pose(part,w):
        return (part.v-fit.dental_origin+sum(w[k]*v for k,v in part.shapes.items() if k in w))*100.
    facets={id(part):triangles(part.f) for part in (skin,teeth,tongue)}
    def screen(part,p):
        v=p*[6.,-6.,1.]+[231.,134.,0.]
        return raster(v,facets[id(part)],462,408)[2]
    changes={}
    sweep=oral_sweeps()
    def required(channel,w,direction):
        activation=w.get(channel,0.)
        if activation<.31:return 0.
        front=screen(skin,pose(skin,w))
        arch=screen(teeth,pose(teeth,w))
        exposed=(arch>front)&(arch>-48.)
        if not exposed.any():return 0.
        p=pose(tongue,w)
        def occlusion(dx):
            trial=p.copy()
            trial[:,0]-=dx*direction*activation
            return np.count_nonzero((screen(tongue,trial)>arch-.10)&exposed)
        if not occlusion(0.):return 0.
        # Sample first so a harmless change in the pixel phase cannot
        # make the search jump to the opposite end of the range.
        upper=next((x for x in np.arange(.5,5.51,.5) if not occlusion(x)),None)
        if upper is None:return 0.
        lower=upper-.5
        for _ in range(4):
            mid=.5*(lower+upper)
            if occlusion(mid):lower=mid
            else:upper=mid
        return upper+.22
    # A raw jawOpen control has no study corrective. Screen its own arc
    # and remove the resulting change at the fitted study keys so their
    # blade traces stay calibrated. A mixed control then gets the residual
    # narrowing in proportion to the uncorrected part of its jaw rotation.
    bank=pose_weights()
    def lateral(p):
        return np.sign(p[:,0])*ramp(4.5,15.,abs(p[:,0]))*ramp(-56.,-37.,p[:,2])
    side=lateral(pose(tongue,{'jawOpen':1.}))
    opening=[dict(jawOpen=t,__jawArc=4.*t*(1.-t)) for t in np.arange(8,26)/25.]
    free=max(required('jawOpen',w,side) for w in opening)
    if free:
        dx=.01*free*side
        tongue.shapes['jawOpen'][:,0]-=dx
        for key,w in bank.items():
            channel='__'+key
            if channel in tongue.shapes and w.get(channel,0.)>.72:
                tongue.shapes[channel][:,0]+=dx*w.get('jawOpen',0.)/w[channel]
        changes['jawOpen']=round(float(free),3)
    for key,w in bank.items():
        channel='__'+key
        if w.get(channel,0.)<.72 or channel not in tongue.shapes:continue
        m=studies.get(key,{}).get('mouth',{})
        if m.get('tongueFraction',0.)<.064:continue
        side=lateral(pose(tongue,w))
        amount=max(required(channel,frame,side) for frame in [w,*sweep.get(key,[])])
        if not amount:continue
        tongue.shapes[channel][:,0]-=.01*amount*side
        changes[key]=round(float(amount),3)
    if changes:print(fit.d.name,'tongue lateral clearance (mm)',lod,changes,flush=True)


def excursion(fit,tongue,skin,arches,lod):
    """Fit the protrusion path to the free gap above the moving lower lip.

    The capture constrains the tongue at rest and during speech, but a full
    tongue-out gesture has no reference. Search for the smallest adjustment
    to blade elevation that clears both lip surfaces and both rows of teeth.
    Preserve the preparation pose and the entire posterior attachment.
    """
    import json
    from base import triangles
    from tongue_path import trajectory,sweep
    frames,steps,_=trajectory(37)
    anchor=fit.dental_origin
    def local(mesh):
        p=(mesh.v-anchor)*100.
        q=triangles(mesh.f)
        if mesh is skin:
            q=q[(abs(p[q].mean(1)-[0.,-8.,-10.])<[42.,42.,34.]).all(1)]
        ids,sub=np.unique(q,return_inverse=True)
        s={k:a[ids]*100. for k,a in mesh.shapes.items() if any(w.get(k) for w in frames)}
        pose=np.array([p[ids]+sum(a*w[k] for k,a in s.items() if w.get(k)) for w in frames])
        return (pose,sub.reshape(-1,3))
    parts=[local(x) for x in (tongue,skin,*arches)]
    test=sweep(parts,steps,margin=2.5)
    blade=ramp(-58.,-31.,(tongue.v[:,2]-anchor[2])*100.)
    ids=np.unique(tongue.f)
    # The driver leaves the prepared tongue alone up to the lift knot.
    shifts=np.array([w.get('tongueOut',0)-.36*w.get('__tongueLift',0) for w in frames])
    basis=shifts[:,None]*blade[ids]
    def contacts(mm):
        return int(test(basis*mm).sum())
    initial=contacts(0.)
    best=(initial,0.)
    if initial:
        for i in range(1,16):
            for mm in [i*.16,-i*.16]:
                count=contacts(mm)
                if count<best[0]:best=(count,mm)
                if not count:break
            if not best[0]:break
        change=blade*best[1]*.01
        tongue.shapes['tongueOut'][:,1]+=change
        tongue.shapes['__tongueLift'][:,1]-=.36*change
    (fit.cache/f'tongue-path-{lod}.json').write_text(json.dumps(dict(
        samples=len(frames),intervals=len(steps),contactsBefore=initial,contactsAfter=best[0],tipLiftMm=best[1]),indent=2))

