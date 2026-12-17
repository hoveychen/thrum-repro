"""Motion of the inner cheek across the lip, teeth and tongue.

Sweeps use the public control resolver. Isolate the moving strip so contact
deeper in the original throat cannot either pass or fail the new geometry.
Every triangle touched by a new delta must be clear over the tested path.
"""
from functools import lru_cache
import json
import subprocess

import numpy as np
from scipy.spatial import cKDTree

from base import ROOT
from lid_return import positions
from swept import contacts


@lru_cache(maxsize=6)
def paths(steps):
    """Independent paths in public-control space, including the free hinge."""
    query="""import {studyPoses,studyFrame,mixPose} from './web/poses.js'
    import {resolveMouth,frame,duration} from './web/performance.js'
    const count=Number(process.argv[1]),out={}
    const add=(name,f)=>out[name]=Array.from({length:count+1},(_,i)=>resolveMouth(f(i/count)))
    for(const k of ['jaw','A','surprise','laugh','stretch'])add(k,t=>studyFrame(k,t))
    add('hinge',t=>({jawOpen:t}))
    add('hinge.jaw',t=>mixPose({jawOpen:1},studyPoses.jaw,t))
    for(const k of ['tongueOut','jawLeft','jawRight','jawForward'])
      add('hinge.'+k,t=>({jawOpen:1,[k]:t}))
    for(const [a,b] of [['laugh','stretch'],['laugh','full'],['stretch','full'],
                         ['laugh','A'],['laugh','jaw'],['stretch','jaw'],['stretch','A'],
                         ['jaw','A'],['surprise','jaw'],['full','A']])
      add(a+'.'+b,t=>mixPose(studyPoses[a],studyPoses[b],t))
    for(const a of ['laugh','stretch']){
      for(const b of ['jawLeft','jawRight','jawForward','tongueOut'])
        add(a+'.'+b,t=>({...studyPoses[a],[b]:t}))
      for(const b of ['pucker','U'])add(a+'.'+b,t=>mixPose(studyPoses[a],studyPoses[b],t))
    }
    for (const k of ['O','U','E','F','parted'])add(k,t=>studyFrame(k,t))
    for (const a of ['A','surprise']) {
      for (const b of ['jawLeft','jawRight','jawForward','tongueOut'])
        add(a+'.'+b,t=>({...studyPoses[a],[b]:t}))
      for (const b of ['U','O','E','F','M','pucker'])add(a+'.'+b,t=>mixPose(studyPoses[a],studyPoses[b],t))
      add('hinge.'+a,t=>mixPose({jawOpen:1},studyPoses[a],t))
    }
    add('A.surprise',t=>mixPose(studyPoses.A,studyPoses.surprise,t))
    for(const k of ['jawLeft','jawRight','jawForward','tongueOut'])
      add('E.'+k,t=>({...studyPoses.E,[k]:t}))
    for(const k of Object.keys(studyPoses))if(!['A','surprise','E'].includes(k))
      add('E.'+k,t=>mixPose(studyPoses.E,studyPoses[k],t))
    add('hinge.E',t=>mixPose({jawOpen:1},studyPoses.E,t))
    // Both sampling rates ship in the glTFs. A line segment between two
    // baked weights can leave the curve of the live resolver.
    const active=w=>Object.keys(w).some(k=>(k.startsWith('__lining')||k.startsWith('__blade'))&&w[k]>0)
    for (const [k,d] of Object.entries(duration))for(const rate of [15,30]){
      const n=Math.round(rate*d)
      const row=Array.from({length:n+1},(_,i)=>frame(k,d*i/n,1,true).weights)
      if(row.some(active))out[k+'.'+rate]=row
    }
    console.log(JSON.stringify(out))"""
    return json.loads(subprocess.check_output(
        ['node','--input-type=module','-e',query,str(steps)],cwd=ROOT))


def channels(key):
    return '__lining_'+key,'__liningArc_'+key


CORRIDOR=('__buccal_gentle','__buccal_full')


def smile_paths(steps,extra=None):
    """Include every study transition and both versions of the baked clips."""
    from motion import control_paths,performances
    poses=control_paths(steps,smiles=True).copy()
    for expressive in (False,True):
        for rate in (15,30):
            for name,clip in performances(expressive,rate).items():
                poses[f'{name}.{rate}.{int(expressive)}']=clip['channels']
    if extra:poses.update(extra)
    return channel_paths(CORRIDOR,steps,poses)


def controls(key):
    """Include every secondary motion when checking exported vertices."""
    extra=('__liningEnd_A','__liningLead_A','__liningTurn_A','__liningEase_A') if key=='A' else ()
    return (*channels(key),*extra)


def intervals(frames,links,items):
    """Keep both ends of each selected interval without joining separate clips."""
    ids,remap=np.unique(links[items],return_inverse=True)
    return [frames[i] for i in ids],remap.reshape(-1,2)


def active_paths(keys,steps,extra=None):
    """Keep both ends of each active interval but never bridge clips."""
    tracked=[k for key in keys for k in controls(key)]
    return channel_paths(tracked,steps,extra)


def channel_paths(tracked,steps,extra=None):
    """Include entry and exit, whether the control is a pose or a fold."""
    names=[]
    frames=[]
    links=[]
    for name,row in (paths(steps)|dict(extra or {})).items():
        live=[any(w.get(k,0.)>0. for k in tracked) for w in row]
        last=None
        for j in range(len(row)-1):
            if not (live[j] or live[j+1]):continue
            if last!=j:frames.append(row[j])
            frames.append(row[j+1])
            links.append([len(frames)-2,len(frames)-1])
            names.append((name,j))
            last=j+1
    return frames,np.asarray(links,int).reshape(-1,2),names


class Clearance:
    """Reusable continuous collision queries over a moving patch in model mm.

    Inputs are welded positions, triangles and relative morphs. The lip
    boundary occurs in two materials. Join the common points only for this
    test so adjacent triangles meet without being reported as collisions.
    """
    def __init__(self,meshes,frames,links,support,margin=0.):
        self.margin=margin
        self.links=links
        p,t,ds=meshes['Mouth']
        strip=np.isin(t,support).any(1)
        self.faces=t[strip]
        self.active=np.unique(self.faces)
        self.base=positions(p,ds,frames)
        low=self.base[:,self.active].min((0,1))
        high=self.base[:,self.active].max((0,1))
        self.low=low-[12.,8.,3.]
        self.high=high+[12.,8.,20.]
        surfaces=[self.faces,t[~strip]]
        coords=[self.base]
        boundary=cKDTree(p)
        start=len(p)
        for name in ('Face','Teeth','Gingiva','Tongue'):
            v,q,shapes=meshes[name]
            moving=positions(v,shapes,frames)
            # Cull with swept bounds. A triangle can enter the strip
            # even if none of its vertices lie inside the box.
            keep=((moving.min(0)[q].min(1)<=self.high)&
                  (moving.max(0)[q].max(1)>=self.low)).all(1)
            ids,idx=np.unique(q[keep],return_inverse=True)
            index=start+np.arange(len(ids))
            if name=='Face':
                dist,other=boundary.query(v[ids])
                seam=dist<.00001
                index[seam]=other[seam]
            coords.append(moving[:,ids])
            surfaces.append(index[idx.reshape(-1,3)])
            start+=len(ids)
        self.tri=np.vstack(surfaces)
        self.points=np.concatenate(coords,axis=1)

    def witness(self,nodes,ignore):
        """Keep triangles in contact on a failed interval for fast rejection.

        Both triangles of a contact are flagged. Retest only those indices
        in the next candidate. A miss still needs the entire interval.
        """
        p,t=self.points,self.tri
        n=len(self.faces)
        hit=contacts(p,self.faces,self.links,margin=self.margin).any(0)
        fixed=np.zeros(len(t)-n,bool)
        if len(t)>n:
            flags=contacts(p,t,self.links,n,self.margin).any(0)
            hit|=flags[:n]
            fixed=flags[n:]
        if not (hit&~ignore).any():return None
        first=int(hit.sum())
        keep=~ignore[hit]
        subset=t[np.r_[hit,fixed]]
        indices,reverse=np.unique(subset,return_inverse=True)
        tri=reverse.reshape(-1,3)
        reference=p[:,indices].copy()
        where=np.full(p.shape[1],-1)
        where[nodes]=np.arange(nodes.size).reshape(nodes.shape)
        columns=where[indices]
        edit=np.flatnonzero(columns>=0)
        reference[:,edit]=self.base[:,indices[edit]]
        def probe(move):
            sample=reference.copy()
            sample[:,edit]+=move.reshape(len(p),-1,3)[:,columns[edit]]
            if first>1 and contacts(sample,tri[:first],self.links,margin=self.margin)[:,keep].any():return True
            return len(tri)>first and contacts(sample,tri,self.links,first,self.margin)[:,:first][:,keep].any()
        return probe

    def test(self,delta=None,segments=None):
        """Return one flag per interval and triangle in the selected strip."""
        track=self.links if segments is None else segments
        q=self.points[:,:self.base.shape[1]]
        if delta is None:
            q[:]=self.base
        else:
            q[:]=self.base+delta
            active=q[:,self.active]
            if (active<self.low).any() or (active>self.high).any():
                raise ValueError('Cheek displacement exceeded collision envelope')
        n=len(self.faces)
        internal=contacts(q,self.faces,track,margin=self.margin)
        if len(self.tri)==n:return internal
        return internal|contacts(self.points,self.tri,track,n,self.margin)[:,:n]

    def vertices(self,flags):
        return np.unique(self.faces[flags.any(0)])

    def interval(self,index,stop=None):
        """A single interval or still frame for culling trial contours."""
        from copy import copy
        out=copy(self)
        take=[index] if stop is None else [index,stop]
        out.links=np.array([[0,len(take)-1]])
        out.base=self.base[take]
        out.points=self.points[take]
        return out

    def peak(self,index):
        return self.interval(index)


def welded(mesh):
    """Rejoin texture splits. Reject non-identical motion on a duplicate."""
    points,t,shapes=mesh
    p,idx,back=np.unique(points,axis=0,return_index=True,return_inverse=True)
    back=back.ravel()
    result={k:d[idx] for k,d in shapes.items()}
    for k,d in result.items():
        if not np.array_equal(d[back],shapes[k]):
            raise ValueError('Unwelded inner cheek motion in '+k)
    return p,back[t],result
