"""Locate both ears in the final fitted Thrum head and measure surface distances in mm."""
import json, struct
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from base import T, obj, subset, catmull
from conform import EAR_ROOT, EAR_RIM, EAR_BACK, EAR_EDGE, mirror, islands
from pinna_material import INTERIOR


def attribute(path,mesh,key,n):
    with path.open('rb') as f:
        size=struct.unpack_from('<I',f.read(20),12)[0]
        doc=json.loads(f.read(size))
        part=next(m for m in doc['meshes'] if m['name']==mesh)['primitives'][0]
        acc=doc['accessors'][part['attributes'][key]]
        view=doc['bufferViews'][acc['bufferView']]
        if acc['type']!='VEC'+str(n) or acc['componentType']!=5126 or view.get('byteStride',n*4)!=n*4:
            raise ValueError('Unexpected GLB attribute layout for '+key)
        f.seek(28+size+view.get('byteOffset',0)+acc.get('byteOffset',0))
        return np.frombuffer(f.read(acc['count']*4*n),'<f4').reshape(-1,n)


@lru_cache(maxsize=2)
def markers(detailed):
    # Reconstruct the correspondence from anatomy.head_mesh through UV splits,
    # fast subdivision and GLB vertex order. Extra mouth vertices follow it.
    f,ft,tag=islands()
    ids,j,q,t=subset(f,ft,tag==0)
    x,y=obj(T/'base.obj')[1][j].T
    uv=np.c_[.5+.484*np.arcsinh((y-.48317)*10)/np.arcsinh(3.36),
             .5+.48*np.arcsinh((x-.84)*5.5)/np.arcsinh(1.11)]
    ear=np.unique(np.r_[EAR_ROOT,EAR_BACK,EAR_RIM,EAR_EDGE,INTERIOR])
    seeds=np.isin(ids,np.r_[ear,mirror()[ear]]).astype(float)
    if detailed:
        s,q=catmull(len(ids),q)
        u,t=catmull(len(uv),t,False)
        seeds=s@seeds
        uv=u@uv
    pairs=np.unique(np.c_[q.ravel(),t.ravel()],axis=0)
    return uv[pairs[:,1]],seeds[pairs[:,0]]


def distances(v,tri,seeds):
    # Weld the UV seam for the walk. Euclidean distances across the folds
    # would conflate the helix, the scalp behind it and the temple.
    pts,index=np.unique(np.round(v,4),axis=0,return_inverse=True)
    index=index.ravel()
    f=index[tri]
    edges=np.stack((f.ravel(),np.roll(f,1,1).ravel()),1)
    i,j=np.unique(np.sort(edges,axis=1),axis=0).T
    lengths=np.linalg.norm(pts[i]-pts[j],axis=1)
    graph=csr_matrix((lengths,(i,j)),shape=(len(pts),len(pts)))
    dist=dijkstra(graph,directed=False,indices=np.unique(index[seeds]),min_only=True)
    return np.minimum(dist[index],150.)


class Ears:
    def __init__(self,path,v,tri,*,texcoords=None):
        # A material bake can supply the split UVs in glTF coordinates
        # before the file has been written. Verify the same correspondence.
        uv=attribute(path,'Face','TEXCOORD_0',2) if texcoords is None else texcoords
        key=markers(True) if len(v)>=len(markers(True)[0]) else markers(False)
        expected,score=key
        if len(uv)!=len(v) or len(uv)<len(expected) or not np.allclose(uv[:len(expected)],expected,atol=1.e-6,rtol=0.):
            raise ValueError('Face topology changed. Check the HM08 ear correspondence before grooming.')
        seeds=np.zeros(len(v),bool)
        seeds[:len(score)]=score>.38
        self.distance=distances(v,tri,seeds)
        self.pinna=(self.distance[tri].min(1)==0)
        self.bounds=np.array([[p.min(0),p.max(0)] for side in (-1,1)
                              for p in (v[seeds & (side*v[:,0]>0)],)])
        # Independent left and right ear stations in eye-relative coordinates.
        self.top=self.bounds[:,1,1]
        self.front=self.bounds[:,1,2]
        self.back=self.bounds[:,0,2]
        self.radius=np.abs(self.bounds[:,:,0]).max(1)
        if np.any((self.radius<38)|(self.radius>135)|(self.front-self.back<15)):
            raise ValueError('Implausible fitted ear measurements')

    def at(self,x):
        side=(np.asarray(x)>0).astype(int)
        return self.front[side],self.back[side],self.top[side],self.radius[side]

    def distance_at(self,tri,index,weights):
        return (self.distance[tri[index]]*weights).sum(-1)
