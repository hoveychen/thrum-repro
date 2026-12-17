"""Check the tongue blade against the moving oral cavity during speech.

Only triangles touched by the new lingual motion are eligible. The tongue
root and floor can already meet at rest. Freeze their entire contact patch
over the active paths before trying a new movement of the tip.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from base import ramp
from lid_return import positions
from lining_clearance import channel_paths,intervals
from swept import contacts


CHANNELS=('__blade_E','__bladeArc_E')
MARGIN_MM=.02


def moving(t,shapes):
    delta=[shapes[k] for k in CHANNELS if k in shapes]
    if not delta:return np.zeros(len(t),bool)
    moved=np.logical_or.reduce([np.any(d!=0.,axis=1) for d in delta])
    return moved[t].any(1)


def contacts_on_blade(meshes,frames,links,mask,margin=0.):
    """Cull against swept bounds, including the complete proposed arc."""
    v,t,shapes=meshes['Tongue']
    blade=positions(v,shapes,frames)
    surface=t[mask]
    if not len(surface):return {}
    reach=blade[:,np.unique(surface)]
    lo=reach.min((0,1))-margin-.01
    hi=reach.max((0,1))+margin+.01
    found={'self':contacts(blade,t,links)[:,mask]}
    for name in ('Face','Gingiva','Teeth','Mouth'):
        p,tri,morph=meshes[name]
        other=positions(p,morph,frames)
        keep=((other.min(0)[tri].min(1)<=hi)&(other.max(0)[tri].max(1)>=lo)).all(1)
        if not keep.any():continue
        ids,cells=np.unique(tri[keep],return_inverse=True)
        points=np.concatenate([blade,other[:,ids]],axis=1)
        faces=np.vstack([surface,len(v)+cells.reshape(-1,3)])
        hits=contacts(points,faces,links,split=len(surface),margin=margin)
        found[name]=hits[:,:len(surface)]
    return found


def freedom(v,t,locked):
    """Taper along the mesh. Opposing sides of a rolled blade can be close."""
    if not np.any(locked):return np.ones(len(v))
    edges=np.stack((t,np.roll(t,-1,1)),axis=2).reshape(-1,2)
    a,b=np.unique(np.sort(edges,axis=1),axis=0).T
    lengths=np.linalg.norm(v[a]-v[b],axis=1)
    g=coo_matrix((lengths,(a,b)),shape=(len(v),len(v))).tocsr()
    dist=dijkstra(g,directed=False,indices=np.unique(t[locked]),min_only=True)
    # Spread the change over about one local tongue thickness.
    return ramp(0.,8.,dist)


def batches(frames,links,ids):
    for i in range(0,len(ids),128):
        items=ids[i:i+128]
        yield items,*intervals(frames,links,items)


class Passage:
    def __init__(self,meshes,steps):
        self.meshes=meshes
        self.frames,self.links,_=channel_paths(CHANNELS,steps)
        w=np.array([p.get(CHANNELS[0],0.) for p in self.frames])
        jump=np.ptp(w[self.links],axis=1)
        self.fast=np.flatnonzero(jump>.3)
        self.all=np.arange(len(self.links))
        self.witness=[]

    def available(self,v):
        _,t,_=self.meshes['Tongue']
        all_faces=np.ones(len(t),bool)
        locked=np.zeros(len(t),bool)
        for _,frames,links in batches(self.frames,self.links,self.all):
            flags=contacts_on_blade(self.meshes,frames,links,all_faces,MARGIN_MM)
            for values in flags.values():locked|=values.any(0)
        return freedom(v,t,locked)

    def accepts(self,proposal):
        """A previous collision is a cheap rejection, never an acceptance."""
        v,t,d=self.meshes['Tongue']
        trial={**self.meshes,'Tongue':(v,t,{**d,**proposal})}
        mask=moving(t,proposal)
        priority=np.union1d(self.fast,np.asarray(self.witness,dtype=int))
        for group in (priority,np.setdiff1d(self.all,priority)):
            for idx,frames,links in batches(self.frames,self.links,group):
                hits=contacts_on_blade(trial,frames,links,mask,MARGIN_MM)
                for values in hits.values():
                    if values.any():
                        self.witness.append(idx[values.any(1).argmax()])
                        del self.witness[:-16]
                        return False
        return True
