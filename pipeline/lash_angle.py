"""Estimate the downward curl of the temporal fan over the sclera."""
import cv2,numpy as np
from base import ramp
from raster import read,sample
from virtual_camera import registration
from articulation import normalised

def observe(fit,c,camera,rate=14):
    mask=fit.d/'scan'/(camera+'-mask.png')
    if not mask.is_file():return
    source=registration(fit,'neutral',camera)
    if source is None:return
    file,R,M=source
    if not file.is_file() or not np.isfinite(M).all() or abs(np.linalg.det(M[:2]))<1e-10:return
    sign=np.sign(c[0])
    xy=(normalised(fit,np.asarray([c]))@R.T)[0,:2]
    side=abs(R[2,0])>.96
    y,x=np.mgrid[-9*rate:9*rate,-19*rate:9*rate]/float(rate)
    coords=(np.stack([sign*x,-y],-1)+xy-M[2])@np.linalg.inv(M[:2])
    image=sample(read(file),coords,cv2.INTER_CUBIC)
    m=sample(read(mask),coords)
    # Segmentation can classify some lashes as eye and others as skin.
    # Span the upper margin across narrow interruptions.
    blue=(m[:,:,2]>129)&(m[:,:,0]<110)
    raw=cv2.morphologyEx(blue.astype('B'),cv2.MORPH_CLOSE,np.ones((3,round(1.45*rate)),'B'))
    top=np.argmax(raw,axis=0)/rate-9.
    bottom=9.-(1+np.argmax(raw[::-1],axis=0))/rate
    lower=np.where(raw.any(0),bottom,-9.)
    upper=np.where(raw.any(0),top,9.)
    u=x[0]
    low,high=(-11.8,-4.2)if side else(-5.65,2.25)
    valid=(u>=low)&(u<=high)&(lower-upper>1.41)
    if valid.sum()<rate*2.7:return
    # Fit the margin robustly. Ignore the first rim of deep shadow.
    ys=upper.copy()
    for _ in range(3):
        model=np.polyfit(u[valid],upper[valid],1)
        ys=np.polyval(model,u)
        valid=valid&(abs(upper-ys)<1.25)
        if valid.sum()<rate*2.37:return
    down=y-ys
    zone=valid[None,:]&(down>.11)&(down<4.2)&(y<lower[None,:]-.35)
    if zone.sum()<rate*rate*1.7:return
    grey=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY).astype('f')
    soft=cv2.GaussianBlur(grey,(0,0),rate*.071)
    black=cv2.morphologyEx(soft,cv2.MORPH_CLOSE,np.ones((1,13),'B'))-soft
    gx,gy=(cv2.Sobel(soft,cv2.CV_32F,i,1-i,scale=.125*rate) for i in (1,0))
    xx,yy,xy=(cv2.GaussianBlur(t,(0,0),rate*.27)for t in (gx*gx,gy*gy,gx*gy))
    strength=xx/(xx+yy+400.)
    evidence=zone*np.clip((black-3.)/24.,0.,1.4)*ramp(.20,.59,strength)
    if evidence.sum()<1.:return
    # Summaries in model units. Weight the lower part of the fan slightly
    # more to reject eyeliner along the crest.
    return dict(extent=round(float(np.sum(down*evidence)/evidence.sum()),4),
        amount=round(float(evidence.sum()/zone.sum()),4),
        lower=round(float(evidence[down>1.27].sum()/max(1,zone[down>1.27].sum())),4),
        support=round(float(zone.sum()/rate**2),3))
def fringe(fit,c):
    cams=('west','obliqueLeft')if c[0]>0 else ('east','obliqueRight')
    return {k:d for k in cams if (d:=observe(fit,c,k)) is not None}

def evidence(fit):
    if not hasattr(fit,'fanStudies'):
        import json
        fit.fanStudies={int(np.sign(c[0])):fringe(fit,c) for c,r,l in fit.eyes}
        (fit.cache/'lash-angle.json').write_text(json.dumps(fit.fanStudies,indent=2)+'\n')
    return fit.fanStudies

def drape(fit,sign,local,u,size):
    guide=evidence(fit)
    def score(data):
        if not data:return
        heights=np.array([v['extent']for v in data.values()])
        density=np.array([v['lower']for v in data.values()])
        return .54*ramp(.032,.119,density.mean())+.18*ramp(.83,1.22,heights.mean())+.28*ramp(.021,.123,density.max())
    observed=score(guide.get(int(sign)))
    if observed is None:return np.zeros(len(local))
    other=score(guide.get(int(-sign)))
    both=observed if other is None else .67*observed+.33*other
    # More than one set of roots shares the lash line. A slope estimated
    # on the bright sclera applies to the downward-facing rows only.
    j=np.arange(len(u))
    ratio=(j*.6180339887+.061*np.sin(u*166.))%1.
    curl=ramp(1.13,.14,ratio)
    fall=ramp(1.43,7.88,local)*ramp(15.7,11.34,local)
    amount=(.44+2.08*both)*(.157+1.045*curl)
    return np.minimum(.51,fall*amount/np.maximum(2.,100*size))

