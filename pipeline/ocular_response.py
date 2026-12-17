"""Calibrate the tear-film source and visible sclera from a neutral plate.

These are a few coefficients, never an image of a reflection pasted onto a
moving globe. A missing second eye or weak evidence leaves a neutral prior.
"""
import numpy as np
import cv2
from raster import read,sample
from base import ramp

Y=np.float32([.2126,.7152,.0722])


def source(rgb,center,px,radius):
    """Dominant panel moments, rejecting sclera, fill, and weak glints."""
    X,Z=np.round(center).astype(int)
    window=int(px*5.4)
    h,w=rgb.shape[:2]
    if px<=1. or min(X,Z,w-X-1,h-Z-1)<window:return
    y,x=(np.mgrid[-window:window+1,-window:window+1])/px
    x+=(X-center[0])/px
    y+=(Z-center[1])/px
    luminance=rgb[Z-window:Z+window+1,X-window:X+window+1,:3]@Y
    valid=(np.hypot(x,y)<radius*.79)&(y<.34)
    flux=np.clip((luminance-98.)/49.,0.,1.)*valid
    dominant=1 if flux[x>0].sum()>flux[x<0].sum() else -1
    flux*=dominant*x>0.
    total=flux.sum()
    if not (.34*px**2<total<9.*px**2):return
    def avg(field):return (flux*field).sum()/total
    dx,dy=avg(x),avg(y)
    shape=[4*np.sqrt(avg((q-c)**2)) for q,c in ((x,dx),(y,dy))]
    return dict(area=round(float(total/px**2),3),
                center=np.round([dx,-dy],3).tolist(),extent=np.round(shape,3).tolist(),
                peak=round(float(np.quantile(luminance[flux>0],.95)),2))


def exposed(rgb,points,origin,px,side,radius):
    """Collect a small robust patch on either side of the visible iris."""
    from orbital import RINGS
    top,bottom,_=RINGS[int(side>0)]
    def lid(index,x):
        ax,ay=((points[index]-origin)/px).T
        order=np.argsort(ax)
        return np.interp(x,ax[order],ay[order])
    result=[]
    for direction in (-1,1):
        x=np.linspace(radius+.91,min(10.3,radius+4.25),23)*direction
        y=np.linspace(-2.,2.8,31)[:,None]
        valid=(y>lid(top,x)+.84)&(y<lid(bottom,x)-.59)
        if valid.sum()<58:continue
        pos=origin+np.stack(np.broadcast_arrays(x,y),2)[valid]*px
        color=sample(rgb,pos).astype(float)
        # Reject wet margins and small white glints before pooling.
        value=color@Y
        valid=(value>45.)&(value<227.)
        if valid.sum()<48:continue
        tone=np.median(color[valid],0)
        result.append((direction,float(tone@Y),float(tone[0]-tone[1])))
    return result


def tear_center(rgb,points,origin,side,px):
    """Locate a tear lake from small bright spots in the nasal wedge.

    A broad white region can be the sclera. Use only a compact cluster
    well inside the canthus. For an unlit eye, use the local lid height.
    """
    from orbital import RINGS
    top,bottom,_=RINGS[int(side>0)]
    lo=(points[bottom]-origin)*[side,-1.]/px
    j=np.argsort(lo[:,0])
    x0=np.clip(lo[0,0]+3.,-11.97,-10.65)
    y0=np.interp(x0,lo[j,0],lo[j,1])+.94
    prior=np.array([x0,y0])
    if not np.isfinite(prior).all():return [-11.,-2.44]
    y,x=np.mgrid[-5:2:.06,-14:-7:.06]
    lum=sample(rgb,origin+np.stack([side*x,-y],2)*px)@Y
    peaks=lum-cv2.GaussianBlur(lum,(0,0),5)
    valid=(peaks>47.)&(lum>157.)&(abs(x-x0)<1.9)&(abs(y-y0)<1.73)
    point=prior
    if 7<=valid.sum()<=246:
        xy=np.c_[x[valid],y[valid]]
        obs=np.median(xy,0)
        if np.max(np.median(abs(xy-obs),0))<.79:
            point+=ramp(7.,32.,valid.sum())*.93*(obs-point)
    return np.round(point,4).tolist()


def estimate(fit,radius):
    """Only calibrate a projection when both eyes support its direction."""
    rgb=read(fit.d/'front.png')
    px=fit.scale/100.
    marks=[]
    patches=[]
    tear=[]
    for i,side in ((468,-1),(473,1)):
        origin=fit.pts[i]
        tear+=tear_center(rgb,fit.pts,origin,side,px)
        mark=source(rgb,origin,px,radius)
        if mark:marks.append(mark)
        patches+=exposed(rgb,fit.pts,origin,px,side,radius)
    panel=np.array([0.,0.,1.,1.])
    if len(marks)==2:
        center=np.array([m['center'] for m in marks])
        diff=np.abs(center[0]-center[1])
        x,y=center.mean(0)
        dx,dy=np.mean([m['extent'] for m in marks],0)
        if center[:,0].prod()>0 and 1.<abs(x)<3.7 and .46<y<3.42:
            confidence=ramp(1.63,.37,diff)
            # Inverse of the projected cornea in the studio rig. Offsets
            # are model mm, relative to the aperture centre. The renderer
            # rotates the panel with the lighting, including a mirrored key.
            panel[:2]=np.clip([abs(x)-2.17,y-1.82],-.72,.72)*confidence
            panel[2:]=1.+np.clip([dx/2.63-1.,dy/1.94-1.],-.19,.28)*confidence
    white=np.array([1.,.5,.5])
    if len(patches)>=3:
        sign,brightness,red=np.array(patches).T
        median=np.median(brightness)
        sides=[np.mean(brightness[sign==d]) for d in (-1,1)]
        white=np.array([np.clip(median/119.,.84,1.22),float(ramp(6.,25.,np.median(red))),
                         float(ramp(6.,75.,abs(sides[1]-sides[0])))])
    return dict(tear=tear,panel=panel.round(4).tolist(),sclera=white.round(4).tolist(),
                marks=marks,patches=np.round(patches,2).tolist())
