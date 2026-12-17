"""Resolve intermediate contacts on both sides of the moving lip.

The clinical studies constrain a few poses. A blend between them can move
the return behind the canine, even with both endpoint contacts clear. Test
the swept skin and push small pressure corrections back to the shared cage.
The public controls and the number of morph targets stay the same.
"""
import numpy as np
from base import unit,ramp,triangles,catmull,subset
from conform import neighbor,islands

def roll_clearance(rest,move,faces,W):
    """Unfold a compressed vermilion locally, preserving the rest surface.

    The roll can be valid on the cage yet compress two adjacent rows of
    the subdivided lip into a fold. Diffuse the displacement, not the skin.
    Sweep the complete linear stroke after every change, including the
    intervals between samples. A clear stroke returns bit-for-bit unchanged.
    """
    from swept import contacts
    ids,rev=np.unique(faces,return_inverse=True)
    cells=rev.reshape(-1,3)
    phase=np.linspace(0.,1.,17)[:,None,None]
    segments=np.c_[np.arange(16),np.arange(1,17)]
    def test(d):
        return contacts(rest[ids]+phase*d[ids],cells,segments)
    hits=test(move)
    result=dict(before=int(hits.any(1).sum()),after=0,steps=0,maxMm=0.)
    if not hits.any():return move,result
    trial=move.copy()
    field=np.zeros(len(rest))
    for step in range(16):
        field[faces[hits.any(0)].ravel()]=1.
        for _ in range(3):field=np.maximum(field,.85*(W@field))
        blur=W@trial
        trial+=.5*field[:,None]*(blur-trial)
        hits=test(trial)
        if not hits.any():
            result.update(steps=step+1,maxMm=float(np.linalg.norm(trial-move,axis=1).max()))
            return trial,result
    # Never substitute a different, still-intersecting stroke. The exported
    # surface is checked again by the ordinary contact gates.
    result['after']=result['before']
    return move,result

def condition_rolls(fit,mesh):
    from articulation import pose_weights
    rest=(mesh.v-fit.dental_origin)*100.
    faces=triangles(mesh.f)
    region=(abs(rest[faces].mean(1)-[0.,-6.,-10.])<[40.,21.,30.]).all(1)
    W=neighbor(len(rest),mesh.f)
    report={}
    for key in ('mouthRollUpper','mouthRollLower'):
        if key not in mesh.shapes:continue
        move=mesh.shapes[key]*100.
        updated,report[key]=roll_clearance(rest,move,faces[region],W)
        if updated is move:continue
        change=.01*(updated-move)
        mesh.shapes[key]+=change
        # A registered gesture may include this control. Preserve the
        # composite endpoint using its own residual, measured or inferred.
        for k,w in pose_weights().items():
            private='__'+k
            if w.get(key) and private in mesh.shapes and w.get(private):
                mesh.shapes[private]-=change*(w[key]/w[private])
    return report

def frame_set():
    from fitdata import sweeps
    data=sweeps(25)
    bank={f'{key}.{i}':w for key,frames in data.items() if key not in ('blink','neutral')
          for i,w in enumerate(frames) if i}
    for control in ('jawLeft','jawRight','jawForward','jawOpen'):
        for i in range(1,13):
            t=i/12
            w={control:t}
            if control=='jawOpen':w['__jawArc']=4*t*(1.-t)
            bank[f'{control}.{i}']=w
    return bank

TRANSLATIONS=('jawLeft','jawRight','jawForward')


def translation_frames(steps=12):
    """Test excursions with the mouth already open or smiling."""
    from lining_clearance import paths
    return {f'{key}.{i}':w for key,seq in paths(steps).items()
            if key.split('.')[-1] in TRANSLATIONS
            for i,w in enumerate(seq) if i}


def drivers(w,morph,studies,translations=False):
    # A pure speech pose can clear the incisor while sliding the jaw in
    # that pose causes a collision. Keep the registered expression fixed.
    if translations:return [k for k in TRANSLATIONS if w.get(k) and k in morph]
    keys=[k for k in w if k in morph and k.startswith('__') and k[2:] in studies and w[k]>.28]
    if keys:return keys
    return [k for k in ('jawOpen',*TRANSLATIONS,'mouthSmileLeft','mouthSmileRight')
            if w.get(k,0)>.18 and k in morph]


def correct(fit,shapes,frames=None,*,translations=False):
    import bpy
    from mathutils.bvhtree import BVHTree
    from dentition import dentition
    f,ft,tag=islands()
    ids,_,q,_=subset(f,ft,tag==0)
    P,cells=catmull(len(ids),q)
    home=fit.dental_origin
    x,y,z=((fit.v[ids]-home)*100).T
    # Keep a generous band around the entire oral wall, including the
    # shared ring used by the inner mouth. Exclude ears, eye and neck.
    T=triangles(cells)
    support=(abs(x)<45)&(abs(y)<37)&(z>-43)
    active=(P@support.astype(float))>.5
    skin=T[np.all(active[T],1)]
    active,inv=np.unique(skin,return_inverse=True)
    skin=inv.reshape(-1,3)
    P=P[active]
    rest=P@((fit.v[ids]-home)*100)
    morph={k:P@(100*d[ids]) for k,d in shapes.items() if np.any(d[ids])}
    W=neighbor(len(ids),q)
    dental=dentition(fit,{'Head':None},None,0)
    row=[triangles(q.f) if q.f.shape[1]==4 else q.f for q in dental]
    arch=np.vstack([row[0],row[1]+len(dental[0].v)])
    base=np.vstack([(m.v-home)*100 for m in dental])
    move={k:np.vstack([m.shapes[k]*100 for m in dental]) for k in dental[0].shapes}
    target=frame_set() if frames is None else frames
    def tree(v,t):
        return BVHTree.FromPolygons(v.tolist(),t.tolist(),all_triangles=True)
    def pose(p,d,w):
        return p+sum(d[k]*n for k,n in w.items() if k in d and n)
    arch_cache={}
    def collisions(key,w):
        memo=tuple(sorted((k,round(v,5)) for k,v in w.items() if k in move and v))
        # BVHs are short-lived. Cache only the last few repeated jaw shapes.
        if memo not in arch_cache:
            if len(arch_cache)>=4:arch_cache.pop(next(iter(arch_cache)))
            arch_cache[memo]=tree(pose(base,move,w),arch)
        skin_now=pose(rest,morph,w)
        touch=tree(skin_now,skin).overlap(arch_cache[memo])
        if not touch:return
        face_ids=np.unique(skin[[i for i,j in touch]])
        return face_ids,skin_now[face_ids].mean(0)
    notes=[]
    for cycle in range(6):
        hits={}
        for key,w in target.items():
            found=collisions(key,w)
            if found:hits[key]=found
        if not hits:break
        notes.append(list(hits))
        # A nonnegative driver already active at contact is the most local
        # place for a small correction. The taper is the gesture's own
        # animation curve, so a held expression cannot jump from one frame.
        growth={}
        for key,(touched,center) in hits.items():
            w=target[key]
            keys=drivers(w,morph,fit.studies,translations)
            if not keys:continue
            k=max(keys,key=w.get)
            stencil=P[touched]
            local=np.asarray(stencil.max(0).toarray()).ravel()
            weight=ramp(.015,.178,local)
            amount=(.435 if cycle<3 else .324)/max(.26,w[k])
            growth[k]=np.maximum(growth.get(k,0.),weight*amount)
        # Diffuse on the material grid so adjacent strips remain ordered.
        direction=unit(np.c_[np.sign(x)*ramp(5.,29.,abs(x))*.82,np.zeros_like(x),np.ones_like(x)])
        for k,change in growth.items():
            for _ in range(8):change=np.maximum(change,.841*(W@change))
            change=direction*change[:,None]
            shapes[k][ids]+=.01*change
            morph[k]+=P@change
        target={key:target[key] for key in hits}
    if notes:print(fit.d.name,'oral pressure by iteration',list(map(len,notes)),flush=True)
    return notes


def limit_release(fit,shapes,collar):
    """Check that the smile's clearance stroke cannot roll one wet lip into the other.

    The clearance calculation is a one-sided contact bound against the
    canine surface. After smoothing, the inner lip edges need not have
    received the same advance. Build the actual sealed surface, then
    shorten only this transient stroke. Endpoints remain fixed.
    """
    import bpy
    from mathutils.bvhtree import BVHTree
    from types import SimpleNamespace
    from fitdata import sweeps
    from lip_seal import seal
    from commissure import anchor
    key='__lipClear'
    if key not in shapes or not np.any(shapes[key]):return {'scale':1.,'samples':0}
    f,ft,tag=islands()
    ids,_,q,_=subset(f,ft,tag==0)
    P,cells=catmull(len(ids),q)
    mesh=SimpleNamespace(v=P@fit.v[ids],f=cells,
                         shapes={k:P@v[ids] for k,v in shapes.items() if np.any(v[ids])})
    seal(mesh,ids,q,0)
    anchor(fit,mesh,ids,q,0)
    home=fit.dental_origin
    rest=(mesh.v-home)*100
    faces=triangles(cells)
    zone=(abs(rest[faces].mean(1)-[0.,-6.,-10.])<[40.,21.,30.]).all(1)
    use,idx=np.unique(faces[zone],return_inverse=True)
    t=idx.reshape(-1,3)
    skin=t.tolist()
    motion={k:100*d[use] for k,d in mesh.shapes.items()}
    release=motion.pop(key)
    weights=[w for w in sweeps(81)['gentle'] if w.get(key,0)>.004]
    states=[rest[use]+sum(motion[k]*a for k,a in w.items() if k in motion) for w in weights]
    dental=[None]*len(states)
    def overlaps(scale):
        collisions=0
        for n,(p,w) in enumerate(zip(states,weights)):
            v=p+scale*w[key]*release
            wall=BVHTree.FromPolygons(v.tolist(),skin,all_triangles=True)
            if any(a<b and not set(skin[a]).intersection(skin[b]) for a,b in wall.overlap(wall)):
                collisions+=1
                continue
            if dental[n] is None:
                dental[n]=[]
                for teeth,tris in zip(collar.teeth,collar.faces):
                    moved=teeth.v-home+sum(teeth.shapes[k]*a for k,a in w.items() if k in teeth.shapes)
                    dental[n].append(BVHTree.FromPolygons((100*moved).tolist(),tris.tolist(),all_triangles=True))
            if any(wall.overlap(arch) for arch in dental[n]):collisions+=1
        return collisions
    tests=[]
    for scale in (1.,.84,.68,.51,.32,.17,0.):
        hits=overlaps(scale)
        tests.append(dict(scale=scale,contacts=hits))
        if not hits:break
    best=min(tests,key=lambda x:x['contacts'])
    shapes[key]*=best['scale']
    return dict(**best,samples=len(weights),trials=tests)

