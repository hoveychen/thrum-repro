"""Prevent the chin from pulling away from the lower arch in deep openings.

The posed skin and the arch are estimated from different observations. When
they disagree, test a family of smoother attachments to the rigid jaw. A
2-D translation accounts for compression of the pad. Retain the original
if no safer fit is supported. Work in registered millimetres on the cage.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from base import ramp
from mandible import AXIS,condyle_motion


def attachment(model):
    """Distance from the seam controls the falloff, even on a short neck."""
    rest=model.rest
    i,j=np.unique(np.sort(np.stack([model.Q.ravel(),np.roll(model.Q,1,1).ravel()],1),axis=1),axis=0).T
    length=np.linalg.norm(rest[i]-rest[j],axis=1)
    graph=csr_matrix((length,(i,j)),shape=(len(rest),len(rest)))
    seam=model.neck[model.seam]
    dist=dijkstra(graph,directed=False,indices=seam,min_only=True)
    x,y,z=rest.T
    width=model.width
    pad=(abs(x)<.46*width)&(z>-34.)&(y<-12.)&model.face
    h=-y[pad].min()
    gate=ramp(.36,.72,-y/h)*ramp(1.05,.43,abs(x)/width)
    gate*=ramp(0.,.54*width,dist)*ramp(-1.45*width,-.65*width,z)
    fixed=model.oral|~model.face
    fixed[seam]=True
    gate[fixed]=0.
    gate=.68*gate+.32*(model.adjacency@gate)
    gate[fixed]=0.
    affected=(gate[i]>0.)|(gate[j]>0.)
    return gate[:,None],h,i[affected],j[affected]


def correct(model,shapes):
    """Fit pose targets in the original basis before changing jawOpen."""
    from articulation import pose_weights,sample_mesh
    from chin_pad import sagittal
    fit=model.fit
    gate,h,i,j=attachment(model)
    base=model.rest
    controls=condyle_motion(fit,base)
    s=model.S
    ref=s@base
    x,y,z=ref.T
    support=(abs(x)<.46*model.width)&(z>-34.)&(y<-12.)
    pad=(abs(x)<.30*model.width)&(z>-.55*model.width)&(y<-.63*h)
    if pad.sum()<10 or not len(i):return {}
    def trace(v):return (v[support,1:]@AXIS.T).max(0)
    def trial(key,w):
        data=model.profiles.get(key,{}).get('chin',{})
        solo=key=='jawOpen'
        if not solo and 'supportDeltaMm' not in data:return None,{}
        rigid=base+sum((controls[k]*u for k,u in w.items() if k in controls),np.zeros_like(base))
        current=(sample_mesh(fit,w,shapes)[model.ids]-fit.v[474])*100.
        current=base+model.follow(current-base)
        skin=s@current
        drift=np.linalg.norm(np.median((skin-s@rigid)[pad],axis=0))
        note=dict(driftMm=drift,accepted=False)
        # Allow soft tissue to move independently by a few millimetres.
        # Only strong disagreements warrant replacing a measured shape.
        free=.087*h
        if not np.isfinite(drift) or drift<free:return None,note
        target=trace(ref)+np.asarray(data.get('supportDeltaMm',0.))
        if not solo and (target.shape!=AXIS.shape[:1] or not np.isfinite(target).all()):return None,note
        shift=gate*(rigid-current)
        step=s@shift
        mask=s@gate
        a,b=current[i]-current[j],base[i]-base[j]
        size=np.maximum(.0001,(a*a).sum(1))
        rest=np.maximum(.0001,(b*b).sum(1))
        under=data.get('underside')
        def floor(v):
            if not under:return 0.
            low=v[support,1].min()
            height=data['padHeightMm']
            front=np.quantile(sagittal(v,model.edges,low+height*np.linspace(.24,.70,15))[0],.9)
            dist=np.arange(under['originMm']+4.,under['bendMm']-1.,1.)
            if len(dist)<6:return 0.
            curve=np.asarray(under['heightsMm'])
            goal=np.interp(dist,.5*np.arange(len(curve)),curve)
            level=sagittal(v[:,[0,2,1]]*[1.,1.,-1.],model.edges,front-dist)[0]
            return np.mean(np.minimum(abs(level+goal+low),7.))
        def evaluate(v,delta):
            if solo:
                value=np.linalg.norm(np.median((v-s@rigid)[pad],axis=0))
                return max(0.,value-.65*free)+.06*delta
            return np.mean(abs(trace(v)-target))+.65*floor(v)+.012*delta
        loss=best=evaluate(skin,0.)
        choice=None
        for strength in (.25,.44,.60,.74,.85,.94,1.):
            def residual(off):
                v=skin+strength*(step+mask*[0.,*off])
                return np.r_[trace(v)-target,.25*strength*off]
            off=np.zeros(2) if solo else least_squares(residual,[0.,0.],bounds=(-.17*h,.17*h)).x
            change=strength*(shift+gate*[0.,*off])
            peak=np.linalg.norm(change,axis=1).max()
            if peak>.39*h:continue
            edge=a+change[i]-change[j]
            if ((edge*a).sum(1)/size).min()<.38 or ((edge*edge).sum(1)/size).max()>2.2**2:continue
            if ((edge*b).sum(1)/rest).min()<.23:continue
            v=skin+s@change
            score=evaluate(v,peak)
            if score<best:
                best=score
                choice=change
                note.update(strength=strength,offsetMm=off,peakMm=peak,
                            finalDriftMm=np.linalg.norm(np.median((v-s@rigid)[pad],axis=0)))
        note.update(before=loss,after=best)
        if choice is None or best+.14>=loss:return None,note
        note['accepted']=True
        return choice*.01,note
    solo,report=trial('jawOpen',{'jawOpen':1.})
    stats={'jawOpen':report}
    targets={}
    for key,w in pose_weights().items():
        driver='__'+key
        if driver not in shapes or w.get(driver,0.)<.98:continue
        move,record=trial(key,w)
        if record:stats[key]=record
        if move is None and solo is None:continue
        if move is None:move=np.zeros_like(base)
        # The isolated action changes every pose. Preserve the observed
        # targets exactly by back-substituting its new displacement.
        if solo is not None:move=move-w.get('jawOpen',0.)*solo
        targets[driver]=w,move
    if solo is not None:shapes['jawOpen'][model.ids]+=solo
    if targets:
        C=np.array([[w.get(j,0.) for j in targets] for w,_ in targets.values()])
        D=np.array([move for w,move in targets.values()])
        delta=np.linalg.lstsq(C,D.reshape(len(C),-1),rcond=1e-6)[0].reshape(D.shape)
        for k,r in zip(targets,delta):shapes[k][model.ids]+=r
    return stats
