"""Adaptive subdivision of the exposed cranial vault and pinna on the hero mesh.

Split each selected geometric edge once, on both of its incident faces.
Paired UV edges get separate texture midpoints. Insert new vertices after
the master indices so anatomical sites keep their original correspondence.
"""
from dataclasses import replace
import numpy as np
from base import triangles,unit,normals


def selection(v,tri,eye_y,limit=3776,fit=None,roll=False):
    """Use the neutral cage, before post-subdivision contact corrections."""
    h=(v[:,1]-eye_y)*100.
    q=tri
    r=np.roll(q,-1,1)
    length=np.linalg.norm(v[q]-v[r],axis=-1)*100.
    valid=(np.minimum(h[q],h[r])>8.)&(length>5.33)
    if fit is not None:
        # Keep the outline rounded through the helix and the lower lobe.
        # The geodesic mask excludes adjacent scalp and jaw vertices.
        from pinna_material import distance
        from base import catmull
        _,patch,left=distance(fit,1)
        _,_,right=distance(fit,-1)
        S,_=catmull(len(left),patch)
        ear=S@np.minimum(left,right)
        valid|=(np.maximum(ear[q],ear[r])<5.6)&(length>2.65)
    if roll:
        from narrow_vowel import lip_edges
        extra=lip_edges(tri)
        if limit is None or limit>=extra.sum():valid|=extra
        else:extra=np.zeros_like(valid)
    if limit is None or valid.sum()<=limit:return valid
    # Rank undirected edges by estimated midpoint error in millimetres.
    # Split *every* incident face or none, including at a UV seam.
    candidates=np.sort(np.c_[q[valid],r[valid]],axis=1)
    edges,inverse,uses=np.unique(candidates,axis=0,return_inverse=True,return_counts=True)
    i,j=edges.T
    normal=normals(v,tri)
    chord=(v[j]-v[i])*100.
    bend=(chord*(normal[j]-normal[i])).sum(1)
    score=np.abs(bend)*.125+.003*np.linalg.norm(chord,axis=1)
    if roll:
        # Keep the lateral subdivisions together, including each incident face.
        score[inverse.ravel()[extra[valid]]]+=1.e3
    order=np.argsort(-np.round(score,7),kind='stable')
    rank=np.zeros(len(edges),bool)
    rank[order]=np.cumsum(uses[order])<=limit
    valid[valid]=rank[inverse.ravel()]
    return valid


def split(tri,n,keep):
    """Conforming refinement for zero, one, two or three bisected edges."""
    edge=np.stack((tri,np.roll(tri,-1,1)),axis=2)
    unique,inverse=np.unique(np.sort(edge[keep],axis=1),axis=0,return_inverse=True)
    mid=np.full_like(tri,-1)
    mid[keep]=n+inverse.ravel()
    count=keep.sum(1)
    result=[tri[count==0]]
    for size in (1,2,3):
        which=count==size
        # Rotate until the bisected edge or edge pair starts at vertex 0.
        start=np.argmax(keep[which]&~np.roll(keep[which],1,1),axis=1)
        ix=(np.arange(3)+start[:,None])%3
        a,b,c=np.take_along_axis(tri[which],ix,axis=1).T
        u,w,t=np.take_along_axis(mid[which],ix,axis=1).T
        if size==1:result.extend((np.c_[a,u,c],np.c_[u,b,c]))
        if size==2:result.extend((np.c_[a,u,c],np.c_[u,b,w],np.c_[u,w,c]))
        if size==3:result.extend((np.c_[a,u,t],np.c_[u,b,w],np.c_[w,c,t],np.c_[t,u,w]))
    return np.vstack(result),unique


def midpoint(values,edges):
    i,j=edges.T
    return np.concatenate([values,.5*(values[i]+values[j])])


# Freeze the sampling used to acquire the original four-view scalp plates.
# The render mesh can redistribute triangles to moving anatomy.
SCALP_BUDGET=3882


def refine(fit,head,limit=3776,*,neutral=False):
    from multifit import Surface
    seed=Surface(fit)
    tri=triangles(head.f)
    if not np.array_equal(tri,seed.tri):raise ValueError('Expected the canonical head')
    keep=selection(seed.v,tri,fit.eye_y,limit,fit,roll=True)
    faces,edges=split(tri,len(head.v),keep)
    texture,charts=split(triangles(head.ft),len(head.uv),keep)
    # Evaluate a cubic Hermite edge at t = 1/2. Tangents are the
    # projected chord on each end's tangent plane. Limit excursions on
    # unusually sharp crests, without moving any original silhouette point.
    normal=head.custom_n if head.custom_n is not None else normals(head.v,head.f)
    a,b=edges.T
    chord=head.v[b]-head.v[a]
    project=lambda n:(chord*n).sum(1,keepdims=True)*n
    raised=(project(normal[b])-project(normal[a]))*.125
    offset=unit(raised)*np.minimum(.0045,np.linalg.norm(raised,axis=1,keepdims=True))
    from narrow_vowel import bend,lower_strip
    lip=np.isin(edges,lower_strip()).all(axis=1)
    offset[lip]=0
    v=midpoint(head.v,edges)
    v[len(head.v):]+=offset
    if neutral:
        # Same UV splits and vertex order as Mesh.split on export. No need
        # to subdivide expression deltas or recalculate the lip correctives.
        pairs,ix=np.unique(np.stack((faces.ravel(),texture.ravel()),axis=1),
                           axis=0,return_inverse=True)
        return v[pairs[:,0]],ix.reshape(faces.shape)
    result=replace(head,v=v,uv=midpoint(head.uv,charts),f=faces,ft=texture,
            w=midpoint(head.w,edges),custom_n=unit(midpoint(normal,edges)),
            shapes={k:midpoint(q,edges) for k,q in head.shapes.items()},
            colors=midpoint(head.colors,edges) if head.colors is not None else None)
    bend(fit,result,edges,lip)
    return result

