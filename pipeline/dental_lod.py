"""Remove redundant triangles on the two rigid dental arches.

Contract to an existing endpoint. Its UVs, shading attributes and jaw
deltas remain exact. Crown separation by the fitted proximal planes is
preserved because no vertex can leave its original convex hull.
"""
from dataclasses import replace
import numpy as np
from base import triangles,unit,normals


def simplify(v,faces,attributes,limit):
    """Stable batched plane-error contraction on a set of manifold shells."""
    q=triangles(faces)
    if len(q)<=limit:return q
    a,b,c=v[q].transpose(1,0,2)
    n=unit(np.cross(b-a,c-a))
    planes=np.c_[n,-(n*a).sum(1)]
    metrics=planes[:,:,None]*planes[:,None,:]
    cost=np.zeros((len(v),4,4))
    for ids in q.T:np.add.at(cost,ids,metrics)
    shade=normals(v,q)
    p=np.c_[v,np.ones(len(v))]
    # Adjacent vertex neighbourhoods never contract in the same pass.
    for _ in range(40):
        budget=(len(q)-limit)//2
        if budget<=0:break
        edges=np.stack((q.ravel(),np.roll(q,-1,1).ravel()),1)
        edges,counts=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)
        border=np.zeros(len(v),bool)
        border[edges[counts!=2]]=True
        x,y=edges[counts==2].T
        src,dst=np.r_[x,y],np.r_[y,x]
        take=~border[src]
        src,dst=src[take],dst[take]
        # Bound local stretch on the broad gingival return. Favour the
        # low-contrast rear of a tooth over an equally flat front patch.
        distance=((v[src]-v[dst])**2).sum(1)
        error=np.einsum('ij,ijk,ik->i',p[dst],cost[src],p[dst]).clip(0)
        bend=((shade[src]-shade[dst])**2).sum(1)
        pigment=((attributes[src]-attributes[dst])**2).sum(1)
        anterior=np.clip((22.-np.abs(v[src,0]))/11.,0.,1.)
        front=np.clip((shade[src,2]+.16)*1.6,0.,1.)
        score=(error+.003*distance+.036*bend+.008*pigment)*(.42+attributes[src,:3].mean(1))
        score*=1.+anterior*(1.+3.*front)
        order=np.argsort(np.round(score,10),kind='stable')
        # Re-evaluate the inexpensive edges before allowing a sharp,
        # isolated fold to compete against them in this same pass.
        order=order[:max(32,len(order)//6)]
        touch=[set() for _ in v]
        for j,(a,b,c) in enumerate(q):
            touch[a].add(j);touch[b].add(j);touch[c].add(j)
        around=[set() for _ in v]
        for a,b in edges:around[a].add(b);around[b].add(a)
        masked=np.zeros(len(v),bool)
        remap=np.arange(len(v))
        a,b,c=v[q].transpose(1,0,2)
        original=np.cross(b-a,c-a)
        count=0
        for ix in order:
            i,j=src[ix],dst[ix]
            if masked[i] or masked[j] or distance[ix]>16.:continue
            if len(around[i]&around[j])!=2:continue
            adj=list(touch[i]-touch[j])
            if not adj:continue
            patch=q[adj]
            a,b,c=v[np.where(patch==i,j,patch)].transpose(1,0,2)
            updated=np.cross(b-a,c-a)
            old=original[adj]
            # Reject flips, pinched triangles and changes of local sheet.
            prod=(old*updated).sum(1)
            if np.any(prod<.16*(old*old).sum(1)):continue
            if np.any(prod*prod<.48*(old*old).sum(1)*(updated*updated).sum(1)):continue
            remap[i]=j
            masked[i]=masked[j]=True
            masked[list(around[i]|around[j])]=True
            cost[j]+=cost[i]
            count+=1
            if count>=budget:break
        if not count:break
        q=remap[q]
        q=q[(q!=np.roll(q,-1,axis=1)).all(1)]
    return q


def compact(mesh):
    if not np.array_equal(mesh.ft,mesh.f):
        raise ValueError('Dental reduction requires a single attribute chart per tooth')
    # Preserve the dense surface for all normal deltas, including jaw arc
    # correctives. Mesh.split drops all unused vertices during GLB export.
    limit={'Teeth':5040,'Gingiva':2220}[mesh.name]
    attrib=np.c_[mesh.colors,mesh.uv]
    q=simplify((mesh.v-mesh.v.mean(0))*100.,mesh.f,attrib,limit)
    return replace(mesh,f=q,ft=q,custom_n=normals(mesh.v,mesh.f),normal_faces=mesh.f)

