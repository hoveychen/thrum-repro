"""Adaptive facial LODs from the post-fit hero surface.

Decimating through a sealed lip or the corner of the eye reopens it. Retain
the vertices needed for contact, placing the transition in the larger quads
of the cheek and brow. Geometry and texture coordinates have different
indices, but must make exactly the same choices about diagonals.
"""
import numpy as np
from base import triangles,catmull,subset
from mesh import Mesh
from conform import islands
from lip_rings import BOOTH
from nasal import RIM,pair


def transition(children,refine,split):
    block=children.reshape(-1,4,4)
    q=block[:,:,0]
    coarse=triangles(q[~split.any(axis=1)])
    fine=triangles(block[refine].reshape(-1,4))
    bridge=[]
    for index in np.flatnonzero(~refine&split.any(axis=1)):
        edge=block[index,:,1]
        cut=np.flatnonzero(split[index])
        if len(cut)==1:
            # One split edge. Avoid placing the diagonal across its
            # midpoint, or adding a redundant centre vertex.
            i=cut[0]
            a,b,c,d=np.roll(q[index],-i)
            e=edge[i]
            bridge.extend([[a,e,d],[e,b,c],[e,c,d]])
        else:
            centre=block[index,0,2]
            for i,(a,b) in enumerate(zip(q[index],np.roll(q[index],-1))):
                if split[index,i]:bridge.extend([[a,edge[i],centre],[edge[i],b,centre]])
                else:bridge.append([a,b,centre])
    flat=np.vstack((coarse,fine,np.asarray(bridge,dtype=int).reshape(-1,3)))
    keep,indices=np.unique(flat,return_inverse=True)
    return keep,indices.reshape(-1,3)


def cheek_clearance(side):
    # Coarse chords span the convex buccal side of the lower premolars.
    # Allow soft tissue to slide with the mandible on the working side.
    falloff=np.outer([1.,.89,.5,.18],[.15,.62,1.,1.,1.,.62,.15])
    direction=np.array([2.*side-1.,0.,1.])/np.sqrt(2.)
    return BOOTH[side][:4,12:19],(.45/100.)*falloff[:,:,None]*direction


def lining(ids,shapes):
    """Match the two material borders in both lateral jaw controls."""
    for side,key in enumerate(('jawRight','jawLeft')):
        ring,extra=cheek_clearance(side)
        shapes[key][np.searchsorted(ids,ring[0])]+=extra[0]


def topology(hero):
    """Identify both sides of each coarse chord before moving the vertices."""
    source,uv,tag=islands()
    ids,_,cage,_=subset(source,uv,tag==0)
    # The first corner of each Catmull-Clark child retains the original
    # index. Use this invariant to preserve the lash attachment points.
    block=hero.f.reshape(-1,4,4)
    q,edge=block[:,:,0],block[:,:,1]
    if not np.array_equal(q,cage):raise ValueError('Unexpected master subdivision order')
    oral=np.isin(ids,source[tag==1])
    neck=np.isin(ids,source[tag==2])
    boundary=oral|neck
    socket=(np.bincount(q.ravel(),minlength=len(ids))>0)&~boundary
    links=np.sort(np.stack((q,np.roll(q,-1,axis=1)),axis=2),axis=2)
    _,inv,uses=np.unique(links.reshape(-1,2),axis=0,return_inverse=True,return_counts=True)
    rim=(uses[inv.reshape(q.shape)]==1)&socket[q]&socket[np.roll(q,-1,axis=1)]
    refine=np.isin(ids[q],np.r_[pair(RIM,-1),pair(RIM,1)]).any(1)
    # Preserve the return inside the nostril too. The near lip of this
    # fold can pass through a coarse chord when the nose moves in pucker.
    refine|=np.isin(edge,edge[refine]).any(axis=1)
    # A lip rolls backwards around a curved dental arch. The coarse
    # chord through the last strip can cross the opposing lip halfway
    # into a smile. Retain the same shared samples as the oral lining.
    refine|=np.isin(ids[q],np.asarray(BOOTH)[:,:4]).all(1)
    refine|=oral[q].any(axis=1)
    # Preserve the three bands from the contact seam to the lash roots
    # and the two immediately beyond it. The upper lid doubles back over
    # the rim here. A coarse chord or a transition diagonal on this bend
    # can cross the inner wall as the eye widens or cheek lifts. Follow
    # edge adjacency to avoid flooding across the medial canthus.
    wall=rim.any(axis=1)
    for _ in range(4):
        wall|=np.isin(edge,edge[wall]).any(axis=1)
    refine|=wall
    split=np.isin(edge,edge[refine])|rim
    return ids,cage,neck,refine,split


def reduce(fit,hero,shapes):
    ids,cage,neck,refine,split=topology(hero)
    keep,tri=transition(hero.f,refine,split)
    tex,ft=transition(hero.ft,refine,split)
    if not np.array_equal(keep[:len(ids)],np.arange(len(ids))):
        raise ValueError('Lost a joint or lash anchor')
    face=Mesh('Face',hero.v[keep],tri,hero.uv[tex],ft,'Skin',hero.w[keep],
              {k:a[keep] for k,a in hero.shapes.items()})
    seam=np.flatnonzero(neck)
    face.v[seam]=fit.v[ids[seam]]
    for key,delta in face.shapes.items():
        delta[seam]=shapes[key][ids[seam]] if key in shapes else 0.
    weights=catmull(len(ids),cage)[0][keep]
    for side,key in enumerate(('jawRight','jawLeft')):
        ring,extra=cheek_clearance(side)
        field=np.zeros((len(ids),3))
        field[np.searchsorted(ids,ring)]=extra
        move=weights@field
        move[seam]=field[seam]
        face.shapes[key]+=move
    return face



def oral_wall(cage,shared):
    """Use dense quads at the skin seam and taper into the throat.

    Take the actual subdivided positions, contact deltas and edge points.
    An independent decimation here would pull the two materials apart.
    """
    wall=cage.subd()
    ring=wall.f.reshape(-1,4,4)
    refine=np.any(shared[cage.f],axis=1)
    edges=ring[:,:,1]
    split=np.isin(edges,edges[refine])
    keep,faces=transition(wall.f,refine,split)
    tex,ft=transition(wall.ft,refine,split)
    return Mesh(wall.name,wall.v[keep],faces,wall.uv[tex],ft,wall.material,
                wall.w[keep],{key:v[keep] for key,v in wall.shapes.items()},
                colors=wall.colors[keep])

