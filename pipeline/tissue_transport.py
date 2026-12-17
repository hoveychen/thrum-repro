"""Estimate thin-skin transmission, mean curvature and blocked sky on an exported head.

All distances in this module are model millimetres. Cast into a closed
surface using a small cone, reject grazing self-hits and exits immediately
occluded by another sheet. The result is a diffusion proxy, not a medical
measurement. Two wider outward ray tests estimate occlusion of diffuse fill.
The material evaluates the coefficients with the moving normal.
"""
import numpy as np
from scipy import sparse
from base import unit,ramp


def smooth(vertices,triangles):
    n=len(vertices)
    a=triangles.ravel()
    b=np.roll(triangles,-1,1).ravel()
    dist=np.linalg.norm(vertices[a]-vertices[b],axis=1)
    w=1./np.maximum(.68,dist)
    M=sparse.csr_matrix((w,(a,b)),shape=(n,n))
    M=M+M.T
    return sparse.diags(1/np.maximum(np.asarray(M.sum(1)).reshape(-1),1.e-6))@M


def curvature(v,n,t):
    # For a sphere dn=dp/r. Edge weighting and neck seam taper keep
    # tessellation and boundary normal overrides out of the result.
    a=t.ravel()
    b=np.roll(t,-1,1).ravel()
    dx,dn=v[a]-v[b],n[a]-n[b]
    x=np.sum(dx*dn,axis=1)
    y=np.sum(dx*dx,axis=1)
    total=lambda z:np.bincount(a,z,minlength=len(v))+np.bincount(b,z,minlength=len(v))
    return np.clip(total(x)/np.maximum(.2,total(y)),-.5,.5)


def transmission(v,n,t):
    import bpy
    from mathutils.bvhtree import BVHTree
    tree=BVHTree.FromPolygons(v.tolist(),t.tolist(),all_triangles=True)
    basis=unit(np.cross(n,np.where(abs(n[:,1:2])>.8,[1.,0.,0.],[0.,1.,0.])))
    cross=np.cross(basis,n)
    pts=v-.08*n
    values=[]
    for a,b in [(0.,0.),(.34,.0),(-.34,.0),(.0,.34),(.0,-.34)]:
        rays=unit(-n+a*basis+b*cross)
        samples=np.zeros(len(v))
        for i,(p,d) in enumerate(zip(pts.tolist(),rays.tolist())):
            loc,normal,idx,distance=tree.ray_cast(p,d,16.)
            if idx is None or distance<.17 or normal.dot(d)<.12:continue
            # A second surface on the exit side blocks the backlight.
            start=loc+normal*.09
            hit=tree.ray_cast(start,d,12.)[2]
            if hit is None:samples[i]=distance+.08
        optical=np.where(samples>0,np.exp2(-samples*.435),0.)
        values.append(optical)
    return np.median(values,axis=0)


def obscurance(v,n,t,steps=49):
    """Cosine-weighted fraction of near and broad fill blocked by the face."""
    import bpy
    from mathutils.bvhtree import BVHTree
    tree=BVHTree.FromPolygons(v.tolist(),t.tolist(),all_triangles=True)
    u=unit(np.cross(n,np.where(abs(n[:,1:2])>.8,[1.,0.,0.],[0.,1.,0.])))
    w=np.cross(u,n)
    # A fixed low-discrepancy pattern avoids a random result on every export.
    origin=(v+.19*n).tolist()
    samples=np.full((steps,len(v)),45.,'f')
    for j in range(steps):
        r=np.sqrt((j+.5)/steps)
        phi=np.pi*(3.-np.sqrt(5.))*j
        d=np.sqrt(1.-r*r)*n+r*(u*np.cos(phi)+w*np.sin(phi))
        for i,(p,ray) in enumerate(zip(origin,d.tolist())):
            dist=tree.ray_cast(p,ray,36.)[3]
            if dist is not None:samples[j,i]=dist
    soft=np.mean(ramp(35.,7.,samples),axis=0)
    tight=np.mean(ramp(10.,1.4,samples),axis=0)
    return np.c_[soft,tight]


def orbit_clearance(v,eyes):
    # The skin-only BVH does not include the two globes. A thin eyelid
    # can see the empty orbit, which should never act like a light source.
    width=np.linalg.norm(eyes[1]-eyes[0])
    near=np.min(np.linalg.norm(v[:,None,:]-eyes[None,:,:],axis=-1),axis=1)
    return ramp(.255,.39,near/max(1.,width))


def coefficients(pos,normals,faces,eyes):
    v,rows,inv=np.unique(np.asarray(pos,dtype='f'),axis=0,return_index=True,return_inverse=True)
    v=v.astype(float)*1000.
    n=unit(np.asarray(normals,dtype='f')[rows].astype(float))
    t=inv.reshape(-1)[faces]
    W=smooth(v,t)
    c=curvature(v,n,t)
    trans=transmission(v,n,t)
    field=np.c_[trans,c,obscurance(v,n,t)]
    for _ in range(3):field=.53*field+.47*(W@field)
    # Pin boundaries. The two neck islands share the same default shader.
    edges=np.sort(np.stack((t,np.roll(t,1,1)),axis=2).reshape(-1,2),axis=1)
    ids,count=np.unique(edges,axis=0,return_counts=True)
    gate=np.ones(len(v))
    gate[ids[count==1]]=0.
    for _ in range(2):gate=np.minimum(gate,W@gate)
    # Anchor the lining of each orbit even where the sheet is very thin.
    field*=gate[:,None]
    field*=orbit_clearance(v,1000.*np.asarray(eyes))[:,None]
    return field[inv].astype('f')

