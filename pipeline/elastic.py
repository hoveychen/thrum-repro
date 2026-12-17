"""Local shape-preserving fairing with soft anatomical handles."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

def relax(p,quad,goal,weight,rings=6,steps=12):
    a=quad.ravel();b=np.roll(quad,-1,1).ravel()
    graph=sparse.csr_matrix((np.ones(len(a)),(a,b)),shape=(len(p),len(p)))
    graph=graph+graph.T
    mask=weight>0
    for _ in range(rings):mask|=(graph@mask)>0
    sel=np.where(mask)[0]
    graph=graph[mask][:,mask]
    boundary=4.-np.asarray(graph.astype(bool).sum(1)).reshape(-1)
    A,B=graph.nonzero()
    rest=p[sel];handle=goal[sel]-rest
    diff=rest[A]-rest[B]
    w=1./np.maximum(1.0,np.linalg.norm(diff,axis=1))**.81
    matrix=sparse.csr_matrix((w,(A,B)),shape=graph.shape)
    k=weight[sel]*3.1+.024+.64*(boundary>0)*(weight[sel]==0)
    diag=np.asarray(matrix.sum(1)).ravel()+k
    lu=splu((sparse.diags(diag)-matrix).tocsc())
    accumulate=sparse.csr_matrix((w,(A,np.arange(len(A)))),shape=(len(sel),len(A)))
    u=handle*k[:,None]
    x=rest+lu.solve(u)
    for _ in range(steps):
        basis=(x[A]-x[B])[:,:,None]*diff[:,None,:]
        s=(accumulate@basis.reshape(-1,9)).reshape(-1,3,3)
        left,sigma,right=np.linalg.svd(s)
        sign=np.linalg.det(left@right)
        left[:,:,2]*=sign[:,None]
        R=left@right
        R=(R[A]+R[B])*.5
        delta=np.einsum('ijk,ik->ij',R,diff)-diff
        x=rest+lu.solve(u+accumulate@delta)
    out=p.copy()
    out[sel]=x
    return out
