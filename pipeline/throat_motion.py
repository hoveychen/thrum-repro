"""Couple the submental region and the upper neck without collapsing the seam."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import solve
from base import ramp


def attachment(points,seam):
    """Continue the seam displacement into muscle over a physical distance.

    Points are in model mm. A screened radial basis prevents the stiffness
    changing when the number of edges between jaw and collar changes.
    The boundary is always exact. The interior fit suppresses seam noise.
    """
    loop=points[seam]
    width=np.ptp(loop[:,0])
    radius=np.clip(width*.174,13.4,22.)
    kernel=np.exp(cdist(points,loop,'sqeuclidean')*(-.5/radius**2))
    basis=solve(kernel[seam]+np.eye(len(seam))*.003,kernel.T,assume_a='pos').T
    basis[seam]=np.eye(len(seam))
    return basis


def temper(fit,shapes):
    """Use the side study to constrain how far the throat follows the jaw.

    The mouth and anterior chin are free. Blend over the actual distance
    along the underside measured from the join, rather than a fixed ring.
    """
    from conform import islands,neighbor
    from scipy.sparse.csgraph import dijkstra
    from scipy import sparse
    from base import subset
    from lip_rings import BOOTH
    f,ft,tag=islands()
    ids,_,q,_=subset(f,ft,tag==0)
    seam=np.flatnonzero(np.isin(ids,f[tag==2]))
    v=(fit.v[ids]-fit.v[474])*100.
    x,y,z=v.T
    i,j=np.unique(np.sort(np.stack([q.ravel(),np.roll(q,1,1).ravel()],axis=1),axis=1),axis=0).T
    graph=sparse.csr_matrix((np.linalg.norm(v[i]-v[j],axis=1),(i,j)),shape=(len(v),len(v)))
    d=dijkstra(graph,directed=False,indices=seam,min_only=True)
    mid=seam[(abs(x[seam])<12.)&(z[seam]>z[seam].max()-18.)]
    if not len(mid):return {}
    span=np.clip(-np.median(z[mid])*.69,27.,41.)
    alpha=ramp(span,0.,d)*ramp(-6.,-24.,y)*ramp(-105.,-73.,z)
    W=neighbor(len(ids),q)
    for _ in range(3):alpha=.54*alpha+.46*(W@alpha)
    alpha[np.isin(ids,np.asarray(BOOTH)[:,:9])]=0.
    alpha[seam]=ramp(-6.,-24.,y[seam])*ramp(-105.,-73.,z[seam])
    prior=.31
    data=fit.identity or {}
    profiles=data.get('profiles',{})
    def rear(k):
        ref=profiles.get(k,{}).get('chin',{}).get('underside')
        return (ref or {}).get('wallMm',{})
    a,b=rear('neutral'),rear('jaw')
    stroke=data.get('jawSamples',{}).get('jaw',{}).get('control',0.)
    seam_motion=np.median(shapes['jawOpen'][ids[mid],2])*100.
    common=sorted(set(a)&set(b))
    if len(common)>1 and stroke>.38 and seam_motion<-3.:
        movement=profiles['jaw']['projectionDeltaMm'][2]
        travel=movement-np.median([b[k]-a[k] for k in common])
        ratio=.72*np.clip(travel/(seam_motion*stroke),.12,.53)+.28*prior
    else:ratio=prior
    for key in ('jawOpen','__jawArc','jawLeft','jawRight','jawForward'):
        if key not in shapes:continue
        axis=np.array([.56,.04,1.-ratio]) if key in ('jawOpen','__jawArc') else [.58,.56,.58]
        shapes[key][ids]*=1.-alpha[:,None]*axis
    return dict(seamTravelMm=seam_motion,attachment=ratio,spanMm=span)
