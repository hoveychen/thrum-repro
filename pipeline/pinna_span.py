"""An ear's visible height when the profile has normals but no depth.

A lateral normal roll can corroborate an endpoint independently of two
frontal silhouettes. It does not supply depth. Leave the sagittal position,
width and the relief to their respective solvers.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import ramp,triangles,catmull
from cameras import project
from raster import read,sample
from auricle import cage,warp,envelope,stable

# The silhouette derivative in auricle.envelope has sigma 5.1 samples
# on the quarter-millimetre grid. Don't chase changes inside its bandwidth.
SIGMA=5.1*.25


def rolls(normal,centre,px,sign,expected):
    """Locate a coherent upward/downward rim, terminating in flatter skin."""
    y=np.arange(-32.,82.,.25)
    x=np.arange(-32.,23.,.25)
    u,h=np.meshgrid(x,y)
    uv=centre+np.stack([u*sign,h],-1)*px
    n=sample(normal,uv)
    valid=np.all((uv>2.)&(uv<np.array(normal.shape[1::-1])-3.),axis=2)
    result=[]
    strength=[]
    for direction,target in zip((-1,1),expected):
        a=np.maximum(0.,-direction*n[:,:,1])*(1.-n[:,:,2])*valid
        # A long sloping wall is not an ending. Require the signal to
        # fall away over the next 2 mm on the outside of the rim.
        outside=np.arange(len(y))+direction*8
        rows=(outside>=0)&(outside<len(y))
        b=np.zeros_like(a)
        j=outside[rows]
        b[rows]=a[rows]*np.maximum(0.,a[rows]-a[j])*valid[j]
        signal=gaussian_filter1d(b.sum(1)*.25,SIGMA/.25)
        window=abs(y-target)<5.*SIGMA
        if not window.any():
            result.append(target)
            strength.append(0.)
            continue
        j=np.argmax(np.where(window,signal,-1.))
        # Demand a prominent maximum relative to the surrounding field.
        base=np.median(signal[abs(y-target)<10.*SIGMA])
        score=ramp(.06,.3,signal[j]-base)*ramp(1.3,2.1,signal[j]/max(.01,base))
        result.append(y[j])
        strength.append(float(score))
    return np.array(result),np.array(strength)


def span_change(edge,ends,support):
    measured=np.stack((edge['guide'],edge['photo'],ends))
    spread=np.ptp(measured,axis=0)
    goal=np.median(measured,axis=0)
    trust=edge['both']*support*ramp(5.*SIGMA,2.*SIGMA,spread)
    change=goal-edge['extent']
    # Uncertainty must also cover disagreement among views. A missed rim
    # or a single long shadow cannot warrant stretching the lobe.
    shift=np.sign(change)*np.maximum(0.,abs(change)-np.maximum(SIGMA,spread))
    return trust*shift,trust


def fit_span(fit,sites,tri,key,frame):
    from pinna_material import distance
    cam,centre,_,px=frame
    sign=1 if key=='west' else -1
    skip=dict(accepted=False,method='frontal extents and profile roll')
    path=fit.d/'scan'/(key+'-normal.png')
    if not path.is_file() or not (fit.d/'scan/face.png').is_file():
        return dict(**skip,reason='No corresponding profile normal or second frontal view')
    try:
        edge=envelope(fit,sites,tri,sign,extended=True)
    except ValueError as exc:
        if 'No reliable subject silhouette' not in str(exc):raise
        return dict(**skip,reason='No reliable frontal silhouette')
    pole=project(np.array([[0.,fit.eye_y,fit.eye_z]]),cam)[0,1]
    normal=read(path).astype('f')/127.5-1.
    ends,power=rolls(normal,np.array([centre[0],pole]),px,sign,
                      .5*(edge['photo']+edge['guide']))
    move,support=span_change(edge,ends,power)
    skip.update(priorMm=edge['extent'],guideMm=edge['guide'],frontMm=edge['photo'],
                profileRollMm=ends,support=support)
    if np.max(abs(move))<.25:
        return dict(**skip,reason='No resolved change across cameras')
    row=dict(sign=sign,center=centre,y=edge['extent'],move=move,
             ys=edge['extent'],dx=[0.,0.],dz=[0.,0.,0.])
    ids,faces,d=distance(fit,sign)
    coarse=triangles(faces)
    S,quads=catmull(len(ids),faces)
    fine=triangles(quads)
    base=fit.v.copy()
    delta=warp(fit,base,key,row)-base
    def changed(t,d):
        return t[(abs(d[t]).max(axis=(1,2))>1.e-10)]
    coarse=changed(coarse,delta[ids])
    fine=changed(fine,S@delta[ids])
    alpha=1.
    while alpha>.1:
        trial=base+delta*alpha
        if (stable(base[ids],trial[ids],coarse) and
                stable(S@base[ids],S@trial[ids],fine)):break
        alpha*=.75
    def observe(v):
        fit.v[:]=v
        try:return envelope(fit,*cage(fit),sign,extended=True)
        finally:fit.v[:]=base
    after=observe(trial) if alpha>.1 else edge
    target=np.stack([edge['photo'],edge['guide'],ends])
    def error(q):
        return np.average(abs(q['extent']-target),axis=1,weights=support)
    before,final=error(edge),error(after)
    # A large offset can compress the first row behind the lobe before
    # the whole ear reaches its measured height. Require both endpoints
    # and improvement over the limited local solve before widening support.
    if alpha<1. and (support>0.).all() and (move[0]*move[1]>0.):
        from pinna_frame import transport
        proposal=transport(fit,sign,edge,move,ids,faces,d)
        if proposal is not None:
            candidate,report=proposal
            observed=observe(candidate)
            score=error(observed)
            if (np.all(observed['both']>0.) and np.all(score<final) and
                    np.all(abs(observed['extent']-np.median(target,axis=0))<=
                           abs(after['extent']-np.median(target,axis=0))+SIGMA)):
                fit.v[:]=candidate
                skip.update(accepted=True,beforeMm=float(before.mean()),afterMm=float(score.mean()),
                            fittedMm=observed['extent'],transport=report)
                return skip
    if alpha<=.1:return dict(**skip,reason='Insufficient local stretch margin')
    if (before-final).min()<=.08 or np.any((support>0)&(after['both']<=0.)):
        return dict(**skip,reason='No simultaneous improvement in all three views')
    fit.v[:]=trial
    skip.update(accepted=True,beforeMm=float(before.mean()),afterMm=float(final.mean()),
                verticalMm=alpha*move,amount=alpha,fittedMm=after['extent'])
    return skip
