"""Fit the folded inner cheek at an open oral commissure.

Positions for the solve are in local model mm. The skin, the shared
boundary, the dental arches and the tongue are read-only constraints.
"""
from itertools import product
import numpy as np
from base import triangles,ramp
from scipy.ndimage import gaussian_filter1d
from raster import raster
from lining_clearance import Clearance,active_paths,channels
from lining_refinement import coefficients,recover,steer
import smile_lining

# Cut across both diagonals, not only the longitudinal edges. The idle
# surface and every unmodified expression remain on the input triangles.
FRACTIONS=np.array([.105,.215,.34,.48])
FINAL_PASSES=('join','cusp','margin')


def loop(mesh):
    """Locate the original vertices and edge points in the reduced interior."""
    from conform import islands
    from lip_rings import BOOTH
    f,ft,tag=islands()
    ids=np.unique(f[tag==1])
    links=np.stack([mesh.f,np.roll(mesh.f,-1,1)],-1).reshape(-1,2)
    pairs,count=np.unique(np.sort(links,axis=1),axis=0,return_counts=True)
    near={}
    for i,j in pairs[count==1]:
        near.setdefault(i,set()).add(j)
        near.setdefault(j,set()).add(i)
    for band in BOOTH:
        knots=np.searchsorted(ids,band[0])
        arc=np.empty(2*len(knots)-1,int)
        arc[::2]=knots
        for j,(a,b) in enumerate(zip(knots,knots[1:])):
            mid,=near[a]&near[b]
            arc[2*j+1]=mid
        yield arc


def bands(f,indices,n):
    """Split each crossed triangle into parallel strips, preserving winding."""
    endpoints=[]
    output=[]
    mapping={}
    def path(a,b,from_border):
        key=(a,b) if from_border else (b,a)
        if key not in mapping:
            start=n+len(endpoints)*len(FRACTIONS)
            endpoints.append(key)
            mapping[key]=list(range(start,start+len(FRACTIONS)))
        return [a]+(mapping[key] if from_border else mapping[key][::-1])+[b]
    for tri,on in zip(f,indices):
        if on.all() or not on.any():
            output.append(tri)
            continue
        lead,=np.nonzero(on==(on.sum()==1))[0]
        a,b,c=np.roll(tri,-lead)
        ab=path(a,b,on[lead])
        ac=path(a,c,on[lead])
        output.append([a,ab[1],ac[1]])
        for i in range(1,len(ab)-1):
            output.extend(([ab[i],ab[i+1],ac[i+1]],[ab[i],ac[i+1],ac[i]]))
    return np.array(output),np.array(endpoints)


def extend(data,edges):
    a,b=edges.T
    new=data[a,None]+FRACTIONS[None,:,None]*(data[b,None]-data[a,None])
    return np.vstack([data,new.reshape(-1,data.shape[-1])])


def refine(mesh):
    """An exact subdivision of the triangles on the first strip of mucosa."""
    from dataclasses import replace
    curves=list(loop(mesh))
    mark=np.isin(mesh.f,curves)
    faces,edges=bands(mesh.f,mark,len(mesh.v))
    tex,uv=bands(mesh.ft,mark,len(mesh.uv))
    result=replace(mesh,f=faces,v=extend(mesh.v,edges),ft=tex,uv=extend(mesh.uv,uv),
                   w=extend(mesh.w,edges),colors=extend(mesh.colors,edges),
                   shapes={k:extend(d,edges) for k,d in mesh.shapes.items()})
    rails=[]
    for sign,arc in zip((-1,1),curves):
        # The second row is a half step behind the seal. Interpolate
        # along each diagonal as well, so short edges don't turn back.
        column=np.full(len(mesh.v),-1)
        column[arc]=np.arange(len(arc))
        chosen=np.flatnonzero(np.isin(edges[:,0],arc[11:37]))
        start=column[edges[chosen,0]]
        last=[column[edges[edges[:,1]==p,0]] for p in edges[chosen,1]]
        end=np.array([np.mean(row[row>=0]) for row in last])
        u=start[:,None]+(end-start)[:,None]*FRACTIONS
        nodes=len(mesh.v)+chosen[:,None]*len(FRACTIONS)+np.arange(len(FRACTIONS))
        rails.append((sign,arc,nodes[:,:-1],u[:,:-1]))
    return result,rails


def opening(skin):
    return (~skin)&np.maximum.accumulate(skin,0)&np.maximum.accumulate(skin[::-1],0)[::-1]


def camera(poses,center,side,profile,rate=6):
    """Project the near lip separately, then depth-test the complete mouth."""
    x0,y0,width,height=(23,19,32,38) if profile else (27,19,38,44)
    def depth(p,t):
        x,y,z=(p-center).T
        coords=np.c_[-z,-y,side*x] if profile else np.c_[side*x,-y,z]
        q=(coords+[x0,y0,0.])*[rate,rate,1.]
        z=raster(q,t,width*rate,height*rate)[2]
        # A hole on this side can be hidden behind the opposite teeth
        # or cheek. Give the fit credit only for the near half in profile.
        if profile:z[z+side*center[0]<0.]=-1.e8
        return z
    fields={}
    for name,(p,t) in poses.items():
        # Restrict only the image plane. A rear wall beyond the chart
        # must still back the aperture, especially in the front view.
        local=(abs(p-center)<([np.inf,40.,43.] if profile else [38.,40.,np.inf])).all(1)
        t=t[local[t].any(1)]
        if not len(t):return
        fields[name]=depth(p,t)
        if profile and name=='Face':
            near=t[(side*p[t,0]>0).any(1)]
            if not len(near):return
            lip=opening(depth(p,near)>-9999.)
    front=np.maximum.reduce(list(fields.values()))
    if not profile:lip=front>fields['Face']
    rows=np.flatnonzero(lip.any(1))
    if len(rows)<rate:return
    end=lip.shape[1]-1-lip[rows,::-1].argmax(1)
    sign=-1. if profile else 1.
    arc=np.c_[y0-rows/rate,sign*(end/rate-x0)][::-1]
    return depth,arc,front,fields,lip


def crosses_skin(skin,placed,rate,center):
    """A fold can roll around the lip without intersecting its triangles.

    Reject patches that would draw over the visible skin. The independent
    occlusion test projects the exported geometry at a different resolution.
    """
    import cv2
    radius=max(1,int(round(.18*rate)))
    mask=(placed>skin+.02)&(skin+center[2]>-46.)
    return bool(mask.any() and cv2.erode(mask.astype('B'),np.ones((2*radius+1,)*2,'B')).any())


def observations(poses,center,side,width,rate=10):
    """Prefer a continuous crescent in profile with little frontal occlusion."""
    lateral=camera(poses,center,side,True,rate)
    frontal=camera(poses,center,side,False,rate)
    if not lateral or not frontal:return
    cast,arc,front,_,gap=lateral
    head,outline,seen,parts,_=frontal
    empty=gap&(front<-9999.)
    end=gap.shape[1]-1-gap[:,::-1].argmax(1)
    end[~gap.any(1)]=-1
    tip=np.flatnonzero(end>=end.max()-.2*rate)
    y=(np.arange(len(gap))-np.median(tip))/rate
    x=(end[:,None]-np.arange(gap.shape[1]))/rate
    # Compare against a band following the actual projected lip. A single
    # rectangle at the turn can fill the centre but leave a triangular
    # notch at its junction with the lower lip.
    reach=width*ramp(13.,6.,y)
    weight=(.35+ramp(width,0.,x))*empty*ramp(.6,-.6,x-reach[:,None])
    weight*=np.exp(-.5*((y[:,None]-.7)/5.5)**2)
    if weight.sum()<rate**2:return
    weight/=weight.sum()
    cost=(seen>-9999.)*((seen==parts['Teeth'])*.008+(seen==parts['Tongue'])*.024)/rate**2
    def score(p,t,curvature=False,closure=False,inspect=False):
        filled=cast(p,t)>-9999.
        facial=head(p,t)
        if crosses_skin(parts['Face'],facial,rate,center):
            return True if inspect else -100.
        loss=cost[facial>seen+.08].sum()
        # A strip turning back on itself in projection leaves a hard
        # horizontal edge against the sky even when it touches no teeth.
        visible=empty&~filled
        sky=gap.shape[1]-1-visible[:,::-1].argmax(1)
        ok=visible.any(1)&(abs(y)<8.)
        steps=abs(np.diff(sky))[ok[1:]&ok[:-1]]/rate
        abrupt=np.maximum(steps-1.1,0.).sum()
        # Hidden seam at the upper and lower teeth, with a round,
        # continuous central concavity in the visible background.
        distance=(end.max()-sky)/rate
        target=width+.054*(y+.65)**2
        ok=visible.any(1)&(y>-5.25)&(y<7.75)
        off=np.mean(abs(distance[ok]-target[ok]).clip(0,6)) if ok.any() else 0.
        below=visible.any(1)&(y>0)&(y<11.5)
        retreat=np.max(np.maximum.accumulate(distance[below])-distance[below],initial=0.)
        above=visible.any(1)&(y<0)&(y>-6.)
        distance_up=distance[above][::-1]
        top=np.max(np.maximum.accumulate(distance_up)-distance_up,initial=0.)
        value=float(weight[filled].sum()-loss-.03*abrupt-.016*off-.106*retreat-.108*top)
        if closure:
            # The central width alone can miss a notch at the lower lip.
            breach=visible&(x+(end.max()-end[:,None])/rate<2.86)
            reach=np.min(distance[visible.any(1)],initial=width)
            if inspect:return bool(breach.any() or retreat>.55)
            value-=.45*breach.sum()/rate**2+.32*max(0.,3.45-reach)+.57*max(0.,retreat-.24)
        if not curvature:return value
        # The profile alone can reward an unnaturally straight wall.
        # Fit the curvature relative to the centre, independently of width.
        take=visible.any(1)
        mid=take&(abs(y)<1.2)
        here=take&(y>-.55)&(y<4.2)
        center_width=np.median(distance[mid]) if mid.any() else 0
        if here.sum()>2.*rate and center_width<2.6:return -10.
        error=0.
        for lo,hi in [(-3.9,-2.),(2.,3.7),(3.8,5.2)]:
            subset=take&(y>=lo)&(y<hi)
            if subset.sum()<.6*rate:continue
            trend=np.median(distance[subset]-center_width-.046*(y[subset]+.55)**2)
            error+=abs(trend)
        return value-.125*error
    return arc,outline,score


def shape(v,center,rail,arc,outline,reach,slope,upper,lower,curve,blend):
    """A rounded wall between the shared lip boundary and fixed inner row.

    Follow the true front and side apertures, relaxing the projection where
    it runs out of clearance. The intermediate target bends toward the
    oral cavity before advancing. The wet lip and its shared seal never move.
    """
    side,band,nodes,where=rail
    sign=np.array([side,1.,1.])
    u=(v[band]-center)*sign
    idx=np.arange(len(u))
    y=u[:,1]
    target=y-upper*ramp(-.65,3.,y)+lower*ramp(23.,30.,idx)*ramp(33.,30.,idx)
    turn=np.min(arc[:,1])
    y0=np.mean(arc[arc[:,1]<turn+.2,0])
    setback=turn+.060*np.maximum(target-y0-.65,0.)**2+curve*np.minimum(target-y0+.2,0.)**2
    z=setback+reach+.45*(1.-blend)
    dz=gaussian_filter1d(np.clip(z,u[:,2],u[:,2]+reach+8.),1.,mode='nearest')-u[:,2]
    dy=target-y
    dx=(slope+.06*ramp(28,34,idx))*dz+.15
    wt=ramp(13.,18.,idx)*ramp(34.,31.,idx)
    wall=np.zeros_like(v[nodes])
    swing=np.zeros_like(wall)
    for i,(r,bias,bend) in enumerate(((.39,0.,.58),(1.,.26,2.1),(.42,.56,1.09))):
        a=.39*dx+(.115+.145*(1.-blend))*dz*max(r-.39,0.)
        points=u+np.c_[-a,dy*r,dz*r]
        yy=points[:,1]
        limit=np.interp(yy,outline[:,0],outline[:,1])-1.28
        points[:,0]+=np.maximum(0.,limit-points[:,0])*ramp(-.85,-5.7,yy)*blend-bias
        near=where[:,i]
        pt=np.stack([np.interp(near,idx,s) for s in (points-(1.-blend)*u).T],axis=-1)
        wall[:,i]=np.interp(near,idx,wt)[:,None]*((center-v[nodes[:,i]])*blend+pt*sign)
        swing[:,i,0]=-side*np.interp(near,idx,wt*np.clip(dz/11.,.1,1.))*bend
    return wall,swing


def exclusion(where,conflict):
    """Keep earlier contacts fixed with a gradual falloff on either side."""
    if not conflict.any():return np.ones_like(where)
    dist=np.min(abs(where[...,None]-where[conflict]),axis=-1)
    return ramp(0.,1.96,dist)


def relax(freedom,where,conflict):
    """Reduce both end knots of each unsafe diagonal together."""
    at=where[conflict]
    span=np.unique(np.r_[np.floor(at),np.ceil(at)].astype(int))
    freedom[span]*=.46
    freedom[freedom<.12]=0.
    freedom[:]=np.minimum(freedom,.36+np.minimum(np.r_[1.,freedom[:-1]],np.r_[freedom[1:],1.]))
    return np.interp(where,np.arange(len(freedom)),freedom)


def options(v,center,rail,study,reach,guard,peak,locked,bound,smile,*,steep=False):
    """Fit the end pose cheaply, then rank only collision-free candidates."""
    arc,outline,score=study
    _,_,nodes,where=rail
    final=guard.peak(peak)
    def hits(test,offset):
        moving=test.test(offset)&~locked
        return np.isin(nodes,test.vertices(moving)) if moving.any() else None
    local=v.copy()
    delta=np.zeros_like(v)
    trials=[]
    if smile:
        choices=smile_lining.options(reach)
        place=smile_lining.shape
    elif steep:
        # A shallow fold can clip the inner lip before it clears the
        # molar. Turn farther inward and vary the reach independently.
        choices=product((reach*.78,reach*.58,reach*.97),(.74,.88,1.02),(-1.55,-.48,.78,2.4),
                        (-4.3,-1.7,.0,2.),(.0,),(1.,.67,.0))
        place=shape
    else:
        choices=product((reach,reach*.81),(.45,.65),(-1.22,-.32,.85),(-5.4,-3.15,-1.,1.4),(0.,-.038),(1.,.5,0.))
        place=shape
    for settings in choices:
        wall,swing=place(v,center,rail,arc,outline,*settings)
        limit=bound.copy()
        freedom=np.ones(len(rail[1]))
        for attempt in range(10 if smile else 6):
            delta[nodes]=wall*limit[...,None]
            fail=hits(final,delta)
            if fail is None:
                local[nodes]=v[nodes]+delta[nodes]
                grade=score(local,guard.faces)
                grade-=.016*attempt+.001*np.mean(np.sum(delta[nodes]**2,axis=-1))
                grade-=.052*(1.-settings[-1])
                if grade>(-.6 if smile else -.2):trials.append((grade,delta[nodes],swing*limit[...,None]))
                break
            if not fail.any():break
            limit=bound*relax(freedom,where,fail)
    if not trials and not smile and not steep:
        return options(v,center,rail,study,reach,guard,peak,locked,bound,smile,steep=True)
    return sorted(trials,key=lambda t:-t[0])


def pair_fit(guard,frames,choices,nodes,locked,keys):
    """Choose the best compatible pair across all single and mixed segments.

    A failed interval involving only one channel can reject that channel
    across every pairing. Keep the failed intervals for cheap early tests,
    but always check every interval before accepting a pair.
    """
    weight=coefficients(frames,keys)
    # Classify intervals by active weights at *both* ends. Mixed
    # intervals must never benefit from an isolated-channel pass.
    blend=weight[guard.links][:,:,[0,2]].max(1)>0
    category=blend[:,0]+2*blend[:,1]
    memory={1:[],2:[],3:[]}
    invalid={1:set(),2:set()}
    passed={1:set(),2:set()}
    def sample(index):
        # Only two frames are needed to retest a failed interval.
        ends=guard.links[index]
        layer=guard.interval(*ends)
        return layer,weight[ends],[layer.witness(nodes,locked)]
    def conflicts(layer,coeff,bundle):
        move=np.zeros_like(layer.base)
        move[:,nodes]=(coeff@bundle.reshape(4,-1)).reshape((len(coeff),)+bundle.shape[1:])
        return layer.test(move)&~locked
    def repeat(layer,coeff,probes,bundle):
        # A failed triangle pair can reject a trial. A pass here never
        # substitutes for checking all the segments and all the surfaces.
        motion=coeff@bundle.reshape(4,-1)
        if any(test(motion) for test in probes if test is not None):return True
        if not conflicts(layer,coeff,bundle).any():return False
        probes.insert(0,layer.witness(nodes,locked))
        del probes[5:]
        return True
    scores=np.array([a[0] for a in choices[0]])[:,None]+np.array([a[0] for a in choices[1]])
    count=0
    # Bound the search on difficult cases. Exhaustion keeps the last
    # tested shape or the unchanged mouth. Review also measures the
    # resulting support, even when the solve produces no displacement.
    for rank,ind in enumerate(np.argsort(-scores.ravel(),kind='stable')):
        pair=np.unravel_index(ind,scores.shape)
        (_,a,b),(_,c,d)=[trials[i] for trials,i in zip(choices,pair)]
        # Vary the arc of either channel independently if the first
        # joint arc runs into a lateral incisor or the tongue.
        rings=(1.,.55,1.52)
        for u,v in [(r,r) for r in rings]+[(r,q) for r in rings for q in rings if r!=q]:
            trial={1:(pair[0],u),2:(pair[1],v)}
            if any(trial[k] in invalid[k] for k in trial):continue
            bundle=np.stack((a,u*b,c,v*d))
            def failed(k):
                if k!=3 and trial[k] in passed[k]:return False
                for j,exam in enumerate(memory[k]):
                    if repeat(*exam,bundle):
                        if j:memory[k].insert(0,memory[k].pop(j))
                        return True
                return False
            for k in (1,2,3):
                if failed(k):
                    if k!=3:invalid[k].add(trial[k])
                    break
            else:
                flags=conflicts(guard,weight,bundle)
                if not flags.any():return bundle
                count+=1
                for k in (1,2,3):
                    severity=flags.sum(1)*(category==k)
                    if severity.max():
                        memory[k].insert(0,sample(severity.argmax()))
                        if k!=3:invalid[k].add(trial[k])
                    elif k!=3:passed[k].add(trial[k])
                if count>18:return
        if rank>=3000:return


def adjust(base,rail,study,guard,locked,peak,seed,phase,center,smile):
    """Refine the projected outline, preserving the choice of a safe no-op.

    Move vertices relative to the actual posed rim. At each step the old
    solution stays eligible. No newly found shape goes straight to export.
    """
    side,_,nodes,_=rail
    arc,_,score=study
    turn=arc[:,1].min()
    y0=np.mean(arc[arc[:,1]<turn+.2,0])
    known,angle=seed
    check=guard.peak(peak)
    trial=base.copy()
    shift=np.zeros_like(base)
    trial[nodes]=base[nodes]+known
    finish=phase in FINAL_PASSES
    if finish and not score(trial,guard.faces,closure=True,inspect=True):
        return [(0.,known,angle)]
    def quality():
        refine=phase not in ('seat','edge','blend') if smile else phase=='roll'
        return score(trial,guard.faces,curvature=refine,closure=finish)
    initial=quality()
    proposals=[(initial,known,angle)]
    _,y,z=(trial[nodes]-center).transpose(2,0,1)
    down=y0-y
    front=z-turn

    def offsets():
        if smile and phase!='blend':
            yield from smile_lining.offsets(phase,base,rail,center,known,down,front,y0)
            return
        reach=ramp(-1.,3.8,front)
        # Extend only the crest where it returns into the lower lip.
        # Locate that point from the fitted fold on this side.
        if phase=='join':
            u=rail[3]
            low=np.max(u[(front>.99)&(u<33.)&(np.linalg.norm(known,axis=2)>.12)],initial=26.)
            choices=product((-.92,-.4,.08,.56,1.12),(.54,1.06,1.7),(1.,2.,3.12,4.41),
                            (-.24,.0,.32,.88,1.32),(-.31,.0,.48,1.))
            for offset,span,drop,tilt,advance in choices:
                band=np.exp(-.5*((u-low-offset)/span)**2)*[.0,1.,.0]
                dy=drop*band
                dz=advance*band*np.clip(.7+.7*(2.9-front),.42,5.9)
                dx=-side*tilt*(.68*dy+.32*dz)
                yield known+np.stack((dx,-dy,dz),axis=2),.001*drop
            return
        if phase=='blend':
            # The shallow web can still end in a vertical step above
            # the last visible lower tooth. Relax the taper locally,
            # and never recruit any vertex pinned by an earlier contact.
            active=np.linalg.norm(known,axis=2)>.12
            reach=ramp(1.05,3.,front)*active
            begin=ramp(.1,3.8,down)
            gate=reach*begin
            for drop,slant,bow,amount in product((-.48,0.,.5,1.15,2.1),(-.15,.22,.52),(-1.35,-.73,.26,.65),(.6,1.)):
                dy=drop*gate
                dx=dy*side*slant
                dz=gate*ramp(9.,6.,down)*bow*amount
                if bow<0:dz-=.19*reach*(1.-begin)
                yield known+np.stack((-dx,-dy,dz),axis=2),.003*abs(drop)+.013*abs(bow)
            return
        if phase=='roll':
            # Curve around the turn. Limit forward expansion under the
            # maxilla. The apex can recede before either lip advances.
            active=np.linalg.norm(known,axis=2)>.1
            for trim,slant,bow,limit in product((1.55,1.05,.5,0.),(.08,.38,-.16),(.055,.032,.078),(0.,.75)):
                dz=(np.minimum(2.5,bow*(down+.52)**2)-trim)*reach
                dz=np.minimum(dz,limit)
                delta=np.stack((-side*slant*dz,np.zeros_like(dz),dz),axis=2)
                yield known+active[...,None]*delta,.005*trim
            return
        if phase=='lower':
            # Bring the cheek down toward the returning lip along the
            # arch. Extend only the part already visible in profile.
            gate=reach*ramp(-.55,4.,down)
            settings=product((1.25,2.7,4.35,6.1,8.2),(.18,.48,.83,-.12),(.0,.24,.46),(.0,.85))
        else:
            # Close off a remaining notch at the lower end of that arc
            # without shifting the upper corner or clipping the tongue.
            gate=ramp(.95,4.,front)*ramp(1.5,5.25,down)
            settings=product((.6,1.35,2.25,3.8,5.4),(.18,.48,.73,-.08),(-.43,-.14,.0,.22),(0.,))
        gate*=np.linalg.norm(known,axis=2)>.12
        for drop,slant,bow,trim in settings:
            dy=drop*gate
            dx=dy*side*slant
            if phase=='lower':
                dz=gate*np.maximum(down+drop-2.,0.)*bow-trim*reach*(1.-ramp(-.55,4.,down))
            else:
                dz=gate*np.maximum(down+drop-3.,0.)*bow
            yield known+np.stack((-dx,-dy,dz),axis=2),.001*drop

    pinned=np.isin(nodes,np.unique(guard.faces[locked]))
    for move,penalty in offsets():
        # A depth trim can extend past the row being lowered. The
        # collision query skips pre-existing contacts, so impose the pin
        # on every proposal before both collision and profile scoring.
        if np.any(move[pinned]):
            move=move.copy()
            move[pinned]=0.
        shift[nodes]=move
        if (check.test(shift)&~locked).any():continue
        trial[nodes]=base[nodes]+move
        grade=quality()-penalty
        if grade>initial+.006:proposals.append((grade,move,angle))
    return sorted(proposals,key=lambda x:-x[0])


def solve(meshes,rails,pivots,width,steps=53,smile=False):
    """Solve both sides independently using the same two public motions."""
    keys=('laugh','stretch') if smile else ('jaw','hinge')
    phases=smile_lining.STEPS if smile else ('lower','roll','tip','blend','join')
    controls=[k for key in keys for k in channels(key)]
    frames,links,_=active_paths(keys,steps)
    changes={}
    # One profile provides the visible width. Allow for registration
    # error and a partially occluded last tooth behind that measurement.
    target=np.clip(.76*width,4.7,6.2)
    endpoints=[]
    for key in keys:
        wall=channels(key)[0]
        peak=next(i for i,w in enumerate(frames) if w.get(wall,0.)>.99999)
        w=frames[peak]
        poses={name:(p+sum(d[k]*a for k,a in w.items() if k in d),t)
               for name,(p,t,d) in meshes.items()}
        endpoints.append((peak,poses,pivots(w)))
    for j,rail in enumerate(rails):
        side,_,nodes,where=rail
        # The original lining can touch the rear molars. Pin *all* the
        # vertices of such triangles. Keep extra room during fitting
        # for the nonlinear control path between adjacent samples.
        guard=Clearance(meshes,frames,links,nodes,margin=.014)
        locked=guard.test().any(0)
        fixed=np.isin(nodes,np.unique(guard.faces[locked]))
        bound=exclusion(where,fixed)
        if not bound.any():continue
        analysis=[]
        batches=[]
        for peak,poses,centers in endpoints:
            center=centers[j]
            study=(smile_lining.observations(poses,center,side,target,camera) if smile
                   else observations(poses,center,side,target))
            if study is None:break
            v=poses['Mouth'][0]
            alternatives=options(v,center,rail,study,target,guard,peak,locked,bound,smile)
            if not alternatives:break
            batches.append(alternatives)
            analysis.append((peak,center,study))
        answer=None
        if len(batches)==len(keys):
            answer=pair_fit(guard,frames,batches,nodes,locked,keys)
            if answer is None:answer=recover(guard,frames,batches,rail,locked,keys)
        for phase in (phases if answer is not None else ()):
            proposals=[]
            for i,(peak,center,study) in enumerate(analysis):
                seed=answer[2*i:2*i+2]
                proposals.append(adjust(guard.base[peak],rail,study,guard,locked,peak,seed,phase,center,smile))
            if all(len(row)==1 for row in proposals):continue
            if phase in FINAL_PASSES:
                updated=steer(guard,frames,proposals,nodes,locked,keys,answer)
            else:
                updated=pair_fit(guard,frames,proposals,nodes,locked,keys)
            if updated is not None:answer=updated
        from lining_section import reseat
        answer=reseat(meshes,rail,guard,locked,bound,keys,frames,endpoints,answer,target)
        if answer is None:continue
        for key,d in zip(controls,answer):
            if np.any(d[fixed]):raise RuntimeError('Moved a pinned inner cheek triangle')
            changes.setdefault(key,np.zeros_like(guard.base[0]))[nodes]=d
    return changes


def solve_key(data,rails,p,delta,width):
    """Fingerprint every numeric input for a single build's most recent fit.

    Two distance levels can use the same head, teeth and mouth before
    the final reduction. Never assume that equivalence from an LOD number.
    """
    from hashlib import blake2b
    h=blake2b()
    def add(a):
        a=np.ascontiguousarray(a)
        h.update(repr((a.dtype.str,a.shape)).encode())
        h.update(a.data)
    def shapes(ds):
        h.update(repr(tuple(ds)).encode())
        for value in ds.values():add(value)
    add(width)
    add(p)
    shapes(delta)
    h.update(repr(tuple(data)).encode())
    for v,t,ds in data.values():
        add(v)
        add(t)
        shapes(ds)
    for rail in rails:
        for value in rail:add(value)
    return h.digest()


def fit_lining(fit,inner,skin,arches,tongue,reference):
    from corner_profile import lining_target
    from lip_seal import wet_margins
    width=lining_target(fit)
    if not width:return inner
    mouth,rails=refine(inner)
    parts=(skin,mouth,*arches,tongue)
    data={m.name:((m.v-fit.dental_origin)*100.,triangles(m.f),
                  {k:d*100. for k,d in m.shapes.items()}) for m in parts}
    # Take the viewer's actual shared knots, even on a reduced head
    # where the same vertices have different indices.
    knots=wet_margins()[0][[0,-1]]
    p=(reference.v[knots]-fit.dental_origin)*100.
    delta={k:d[knots]*100. for k,d in reference.shapes.items()}
    key=solve_key(data,rails,p,delta,width)
    if getattr(fit,'_inner_turn',None) and fit._inner_turn[0]==key:
        # Always emit new arrays. Downstream simplification and the
        # independent export checks still run for every detail level.
        _,changes,blade=fit._inner_turn
        print('  inner cheek',len(changes),'channels, same geometry and motion',flush=True)
        mouth.shapes.update({k:v*.01 for k,v in changes.items()})
        tongue.shapes.update({k:v*.01 for k,v in blade.items()})
        return mouth
    def pivots(w):
        return p+sum(a*delta[k] for k,a in w.items() if k in delta)
    changes=solve(data,rails,pivots,width)
    # Include the fitted hinge while checking transitions out of a smile.
    # Verify both directions again on the final exported rig.
    data['Mouth'][2].update(changes)
    changes.update(solve(data,rails,pivots,width,smile=True))
    # Speech can go from rest into an open vowel in a few frames. Solve
    # that path last so its hand-off to either wider motion is tested too.
    from lining_reserve import fit as fit_voice
    from lining_arc import fit as fit_arc,seat
    from lining_exchange import coordinate as spread
    import lining_approach
    from functools import partial
    approaches=[partial(lining_approach.fit,key=k) for k in lining_approach.STUDIES]
    for solve_stage in (fit_voice,spread,fit_arc,*approaches,seat):
        data['Mouth'][2].update(changes)
        changes.update(solve_stage(data,rails,pivots))
    from spread_vowel import coordinate
    data['Mouth'][2].update(changes)
    blade={}
    retuned=coordinate(data,rails,pivots,fit.studies.get('E'))
    if retuned is not None:
        fold,blade,report=retuned
        changes.update(fold)
        print('  speech backing',report,flush=True)
    from lining_visibility import fit as preserve_opening
    data['Mouth'][2].update(changes)
    data['Tongue'][2].update(blade)
    changes.update(preserve_opening(data,rails,pivots))
    print('  inner cheek',len(changes),'channels, profile width',round(width,3),'model mm',flush=True)
    if not changes:return inner
    fit._inner_turn=(key,changes,blade)
    tongue.shapes.update({k:v*.01 for k,v in blade.items()})
    mouth.shapes.update({k:v*.01 for k,v in changes.items()})
    return mouth
