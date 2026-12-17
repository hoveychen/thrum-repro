"""Track the return of a smile and any independently supported outer crease."""
import numpy as np
from scipy.ndimage import gaussian_filter,gaussian_filter1d
from base import ramp
from raster import read,sample
from commissure import solve

OUTLINE=[(127,234,93,132,58,172,136,150,149,176,148,152),
         (356,454,323,361,288,397,365,379,378,400,377,152)]


def contour(sign,landmarks,y):
    side=landmarks[list(OUTLINE[int(sign>0)])]
    order=np.argsort(side[:,1])
    return np.interp(y,side[order,1],sign*side[order,0])


def line_cost(image,xy,step,blur,bias=10.):
    # The log ratio between a center and its two flanks rejects a gradient
    # across the face. The step is in samples of the rectified strip.
    values=np.log(bias+sample(image,xy))
    p=gaussian_filter(values,blur)
    ln=.5*(p[:,2*step:]+p[:,:-2*step])-p[:,step:-step]
    return 1.-np.exp(-ln)


def lateral(primary,sign,outline,gray,pixels):
    h=np.linspace(-27.,29.,len(primary))
    cut=(h>-20)&(h<15)
    y=primary[cut,1]
    central=primary[cut,0]*sign
    h=h[cut]
    span=np.linspace(-3,24,136)
    x=central[:,None]+span
    xy=pixels(x*sign,np.broadcast_to(y[:,None],x.shape))
    cost=line_cost(gray,xy,9,(2.3,1.3))
    u=span[9:-9]
    x=x[:,9:-9]
    keep=(u[None,:]>4.55)&(u[None,:]<19.)&(x<outline(y)[:,None]-4.25)
    penalty=np.where(keep,0.,10.)+.001*(u-10.)**2-cost.clip(-.20,.50)
    # Penalize lateral motion across the image instead of forcing the line
    # to be a fixed offset from the nasolabial fold.
    best=penalty[0]
    history=[]
    for j in range(1,len(cost)):
        trial=best[:,None]+(x[j-1,:,None]-x[j,None,:])**2
        history.append(trial.argmin(0))
        best=penalty[j]+trial.min(0)
    ids=[best.argmin()]
    for path in history[::-1]:ids.append(path[ids[-1]])
    ids=np.array(ids[::-1])
    i=np.arange(len(cost))
    score=cost[i,ids]*keep[i,ids]
    return np.c_[x[i,ids]*sign,y,h,u[ids],score]


def measured(fit,key):
    if not hasattr(fit,'outerFolds'):fit.outerFolds={}
    if key in fit.outerFolds:return fit.outerFolds[key]
    study=fit.studies[key]
    src=read(fit.d/study['source']).astype('f')@np.float32([.299,.587,.114])
    m=np.asarray(study.get('mouthMatrix',study['matrix']))
    shift=study['mouth'].get('registrationY',0.)
    def project(x,y):return (np.stack([x,y],axis=-1)-m[2])@np.linalg.inv(m[:2])
    lines={}
    for sign,primary in solve(fit,key).items():
        outline=lambda y:contour(sign,study['landmarks'],y-shift)
        lines[sign]=lateral(primary,sign,outline,src,project)
    fit.outerFolds[key]=lines
    return lines


def relief(fit,key,points):
    """Only add a geometric depression when adjacent poses agree."""
    result=np.zeros_like(points)
    x,y,z=points.T
    observations=measured(fit,key)
    for sign,curve in observations.items():
        px,py,h,u,c=curve.T
        inner=(h>=-14.)&(h<10.)
        strength=np.median(c[inner])
        if strength<.075:continue
        support=[]
        for other in ('gentle','full','laugh','stretch'):
            if other==key or 'source' not in fit.studies.get(other,{}):continue
            axis=measured(fit,other)[sign]
            offset=np.median(np.abs(u[inner]-axis[inner,3]))
            support.append(ramp(.08,.205,np.median(axis[inner,4]))*ramp(5.5,1.8,offset))
        agreement=max([0.,*support])
        if agreement<.015:continue
        amplitude=agreement*ramp(.075,.27,strength)
        radius=gaussian_filter1d(c,5.75)
        mask=amplitude*ramp(.016,.235,radius)*ramp(-20.,-13.,h)*ramp(14.5,8.,h)
        dist=(x-np.interp(y,py,gaussian_filter1d(px,4.2)))*sign
        force=np.interp(y,py,mask,left=0,right=0)*ramp(-53.,-18.,z)
        valley=np.exp(-(dist/2.01)**2)
        shoulder=np.exp(-((dist-3.8)/3.3)**2)
        roll=force*(.28*shoulder-.79*valley)
        result+=np.c_[sign*.48*roll,.09*roll,roll]
    return result
