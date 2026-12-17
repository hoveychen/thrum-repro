"""Fit a displaced ear as one connected patch before tracing the fine rim.

A front silhouette can line up with the cheek below an ear, even though
the lobe ends too high. Match homologous heights *between* the two
observed endpoints. Estimate the missing inclination from both frontal
silhouettes. Keep skin folds by carrying the concha with the free edge.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from base import triangles,catmull,ramp
from conform import neighbor,EAR_ROOT,mirror
from deformation_quality import relax
from auricle import stable


def tilt(edge):
    """Robust affine correction to the pinna width in its own frame.

    Avoid the two ends where adjacent contours switch from ear to skull.
    The two cameras must agree on the sign of a tilt. A constant width
    change alone belongs to the later contour fit.
    """
    top,bottom=edge['extent']
    if bottom<=top:return
    t=np.linspace(.15,.85,29)
    old=np.interp(top+(bottom-top)*t,edge['grid'],edge['old'])
    local=(t-.5)*(bottom-top)
    fits=[]
    for field,key in zip(edge['widths'],('guide','photo')):
        a,b=edge[key]
        if b<=a:return
        target=np.interp(a+(b-a)*t,edge['grid'],field)
        delta=target-old
        i,j=np.triu_indices(len(t),1)
        slope=np.median((delta[j]-delta[i])/(local[j]-local[i]))
        bias=np.median(delta-slope*local)
        error=np.median(abs(delta-bias-slope*local))
        if abs(slope)*np.ptp(local)<=2.*error:return
        fits.append([slope,bias])
    if fits[0][0]*fits[1][0]<=0.:return
    slope,bias=np.mean(fits,axis=0)
    # Reject implausible shears and disagreements larger than the
    # actual change. The full span and two side views are checked again.
    if abs(slope)>1. or abs(fits[0][0]-fits[1][0])>abs(slope):return
    return slope,bias


def field(p,q,seat,free):
    """Minimum variation across adjacent edges in model millimetres."""
    i,j=np.unique(np.sort(np.c_[q.ravel(),np.roll(q,-1,1).ravel()],axis=1),axis=0).T
    edges=sparse.csr_matrix((np.tile([1.,-1.],len(i)),np.c_[i,j].ravel(),np.arange(len(i)+1)*2),
                            shape=(len(i),len(p)))
    length=np.linalg.norm(p[i]-p[j],axis=1)
    edges=edges.multiply((1./np.maximum(1.,length))[:,None])
    laplacian=edges.T@edges
    # A thin transition at the lobe would crush the first neck faces.
    # Penalize both edge strain and abrupt changes of the field.
    Q=laplacian+12.*(laplacian@laplacian)+.00005*sparse.eye(len(p))
    w=seat.astype(float)
    cols=np.flatnonzero(free&~seat)
    if len(cols):w[cols]=spsolve(Q[cols][:,cols].tocsc(),-(Q@w)[cols])
    return np.clip(w,0.,1.)


def displacement(side,dx,dy,w,d,width):
    """The ear tilts against the skull. The skull must not tilt with it.

    Spread vertical strain into the adjacent skin, but fade the change
    in ear flare over one measured projection from the root to the rim.
    """
    return np.c_[side*dx*ramp(width,0.,d),-dy,np.zeros_like(dx)]*w[:,None]


def transport(fit,side,edge,move,ids,q,d):
    """Return a stable candidate or leave the original profile solve intact."""
    slope=tilt(edge)
    if slope is None:return
    height=np.ptp(edge['extent'])
    if height<=0:return
    v=fit.v
    p=(v[ids]-[0.,fit.eye_y,fit.eye_z])*100.
    x,h,z=(p*[side,-1.,1.]).T
    root=EAR_ROOT if side>0 else mirror()[EAR_ROOT]
    center=(v[root].mean(0)-[0.,fit.eye_y,fit.eye_z])*[100.*side,-100.,100.]
    seat=d<3.
    if not seat.any():return
    width=np.median(x[seat])-center[0]
    if width<=0.:return
    # Pin the face, cranial midline, vault and lower neck. The free skin
    # behind and below the auricle distributes a *vertical* discrepancy.
    free=(x>center[0]/3.)&(abs(h-center[1])<2.*height)&(abs(z-center[2])<1.38*height)
    if (seat&~free).any():return
    w=field(p,q,seat,free)
    dx=slope[0]*(h-np.mean(edge['extent']))+slope[1]
    dx=np.clip(dx,-width,width)
    dy=np.interp(h,edge['extent'],move)
    goal=displacement(side,dx,dy,w,d,width)
    S,children=catmull(len(ids),q)
    coarse,fine=triangles(q),triangles(children)
    F=sparse.vstack([sparse.eye(len(p)),S],format='csr')
    faces=np.vstack([coarse,fine+len(p)])
    W=neighbor(len(p),q)
    # The detailed contour fit can finish an imperfect match. Leave room
    # for it on the already stretched attachment, at both resolutions.
    for factor in (1.,.94,.88,.82,.76):
        raw=goal*factor
        correction=np.zeros_like(raw)
        for _ in range(4):
            change,_=relax(p,raw+correction,free,W,F,faces,strict=True)
            correction+=change
            target=p+raw+correction
            if stable(p,target,coarse) and stable(S@p,S@target,fine):break
        if not (stable(p,target,coarse) and stable(S@p,S@target,fine)):continue
        proposed=v.copy()
        proposed[ids]+=(raw+correction)*.01
        return proposed,dict(inclination=slope[0],offsetMm=slope[1],
                             fraction=factor,verticalMm=factor*move)
