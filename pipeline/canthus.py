"""Track the visible corneal opening separately from the outer lash line.

The contrast between conjunctiva and wet rim changes across the pupil. The
neutral semantic mask constrains the curve. Subsequent poses use their own
image gradients, with a robust landmark prior in registered millimetres.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from raster import read,sample
from base import ramp

def path(score,t):
    # Dynamic programming along an unwrapped eyelid. Penalise deviations in
    # slope rather than absolute slope, which can be steep near the canthi.
    J=score[0].copy()
    cost=3.1*(t[None,:]-t[:,None])**2
    parents=[]
    for row in score[1:]:
        E=J[:,None]-cost
        parents.append(E.argmax(0))
        J=row+E.max(0)
    indices=[int(J.argmax())]
    for link in parents[::-1]:indices.append(link[indices[-1]])
    return np.array(indices[::-1])

def contours(fit,key,sign,prior,X):
    study=fit.studies[key]
    M=np.array(study['matrix'])
    photo=read(fit.d/study['source']).astype('f')
    mask=None
    if key=='neutral' and (fit.d/'mask.png').is_file():
        r,g,b=read(fit.d/'mask.png').astype('f').transpose(2,0,1)
        if r.shape==photo.shape[:2]:mask=ramp(60.,184.,b-np.maximum(r,g))
    # Work in the absolute corneal plane. Separate centre positions are
    # estimated once and rounded here only for the exported report.
    eye=fit.cfg.get('pupilSpanMm',62.5)*.5
    def pixels(y):
        x=np.broadcast_to((X+eye)[:,None]*sign,y.shape)
        return (np.stack((x,y),axis=-1)-M[2])@np.linalg.inv(M[:2])
    t=np.linspace(-2.25,2.25,61)
    q=np.arange(len(X))
    traces=[]
    metrics=[]
    for j,d in enumerate((1,-1)):
        mid=prior[j,:,None]+t
        inside=pixels(mid-d*.33)
        outside=pixels(mid+d*.33)
        a,b=[sample(photo,p.reshape(-1,2)).reshape(*mid.shape,3) for p in (inside,outside)]
        # Scleral white to the side, darker iris towards the centre.
        delta=a-b
        light=delta@np.array([.213,.715,.072])
        red=delta[:,:,1]*.6+delta[:,:,2]*.4-delta[:,:,0]
        central=1.-ramp(3.9,6.65,abs(X))[:,None]
        if j==0:
            sense=light*(1.-1.48*central)
        else:
            sense=light*(.74-1.74*central)
        signal=.67*np.tanh(red/15.)+.55*np.tanh(sense/34.)
        if mask is not None:
            segment=[sample(mask,p.reshape(-1,2)).reshape(mid.shape) for p in (inside,outside)]
            signal+=1.17*(segment[0]-segment[1])
        signal=gaussian_filter1d(signal,1.34,axis=1)
        line=path(signal-.28*t*t,t)
        confidence=np.clip(signal[q,line],.03,1.)
        off=t[line]
        reach=ramp(.15,1.4,prior[0]-prior[1])
        amount=(.40+.60*confidence)*reach
        # Landmarks guide the corners, while the central curve follows the
        # edge even if the border of an iris passes through it during a laugh.
        move=gaussian_filter1d(np.clip(off,-1.62,1.62)*amount,1.39)
        traces.append(prior[j]+move)
        metrics.append(dict(meanCorrectionMm=round(float(np.mean(abs(move))),4),
                            support=round(float(confidence.mean()),3)))
    curve=np.array(traces)
    return curve,metrics

