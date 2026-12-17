"""Measure fine hair along the two sides of a registered light-background photo.

Work in the eye frame with a canonical 67 mm pupil span. Estimate local
contrast outside the dense mass, separately from alpha transmission within
it. This is a relative image statistic, not a physical fibre count.
"""
from pathlib import Path
import json

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d,gaussian_filter

from capture_set import digest


def transects(gray,eyes,side,mask=None,*,contour=False):
    """Sample horizontally outward along each row, allowing a cropped portrait."""
    if side not in (-1,1):raise ValueError('Expected an image side')
    eyes=np.asarray(eyes,float)
    if eyes.shape!=(2,2) or not np.isfinite(eyes).all():return
    direction=eyes[1]-eyes[0]
    span=np.linalg.norm(direction)
    if span<72. or direction[0]<.88*span:return
    x=np.arange(50.,159.,.21)
    y=np.arange(-65.,82.,.42)
    coords=np.stack(np.meshgrid(side*x,y),2)
    u,v=direction/67.
    xy=(coords@np.array([[u,v],[-v,u]])+eyes.mean(0)).astype('f')
    valid=((xy>=1)&(xy<np.array(gray.shape[::-1])-2)).all(2)
    signal=cv2.remap(gray,xy,None,cv2.INTER_LINEAR).astype('f')
    # Infer a background from the outer part of each row. Reject stripes
    # with a clipped start, insufficient contrast or a dark surround.
    tail=np.where(valid,np.arange(len(x))+1,0).max(1)
    idx=np.maximum(0,tail[:,None]+np.arange(-60,0))
    outer=np.take_along_axis(signal,idx,1)
    wall=gaussian_filter1d(np.quantile(outer,.86,axis=1),3.)
    contrast=wall-np.percentile(signal[:,:120],19.,axis=1)
    darkness=np.clip((wall[:,None]-signal)/np.maximum(62.,contrast[:,None]),0,1.3)*valid
    dense=gaussian_filter(darkness,(2.,5.))>.58
    far=(dense*np.arange(dense.shape[1])).max(1)
    trusted=(far>30)&(tail-far>55)&(contrast>57.)&(wall>120.)&valid[:,0]
    if mask is not None:
        hair=cv2.remap(mask.astype('B'),xy,None,cv2.INTER_NEAREST)>0
        # A detached object on a bookshelf can have strong contrast too.
        near=abs(np.arange(len(x))-far[:,None])<=48
        trusted&=(hair&near).sum(1)>16
    if trusted.sum()<42:return
    if contour:return y,x[far],trusted
    dist=x-x[far,None]
    use=trusted[:,None]&(dist>2.)&(dist<11.2)
    ink=np.maximum(darkness-.038,0)
    traces=(darkness>.08)&use
    ridges=np.sum(~traces[:,:-1]&traces[:,1:])
    shift=x[far]-gaussian_filter1d(x[far],26.)
    far_band=use&(dist>=7.)
    return dict(rows=int(trusted.sum()),contrast=round(float(ink[use].mean()),5),
                reach=round(float(ink[far_band].mean()),5),
                coverage=round(float(traces[use].mean()),5),
                runs=round(float(ridges/trusted.sum()),3),
                contourMm=round(float(np.std(shift[trusted])),3))


def measure(image,eye_image=None,mask=None,*,contour=False):
    """Use the bare render as the landmark carrier when comparing to a groom."""
    eye_image=Path(eye_image or image)
    data=json.loads(eye_image.with_suffix('.points.json').read_text())
    if data['sha256']!=digest(eye_image):raise ValueError('Changed portrait '+eye_image.name)
    eyes=np.asarray(data['points'],float)[[468,473],:2]
    gray=cv2.imread(str(image),cv2.IMREAD_GRAYSCALE)
    if gray is None:raise ValueError('Missing image '+str(image))
    if Path(image)!=eye_image:
        carrier=cv2.imread(str(eye_image),cv2.IMREAD_GRAYSCALE)
        if carrier is None or carrier.shape!=gray.shape:raise ValueError('Misregistered bare view')
    if mask is not None and mask.shape!=gray.shape:raise ValueError('Misregistered hair mask')
    return {name:transects(gray,eyes,side,mask,contour=contour) for name,side in (('left',-1),('right',1))}


def source(d,*,contour=False):
    if not all((d/k).is_file() for k in ('hairmask.png','concept.png','concept.points.json')):return {}
    mask=cv2.imread(str(d/'hairmask.png'))
    if mask is None:raise ValueError('Unreadable hair mask')
    b,g,r=cv2.split(mask)
    return measure(d/'concept.png',mask=(r>155)&(b>155)&(g<105),contour=contour)


def residual(observation,*renders):
    """Compare radial distance only at rows trusted by every picture."""
    for row in (observation,*renders):
        if row is None:return
        if not np.array_equal(row[0],observation[0]):
            raise ValueError('Different hair height grids')
    keep=np.logical_and.reduce([row[2] for row in (observation,*renders)])
    if keep.sum()<42:return
    result=[]
    for _,width,_ in renders:
        delta=width[keep]-observation[1][keep]
        result.append(dict(biasMm=round(float(np.mean(delta)),4),
                           maeMm=round(float(np.mean(abs(delta))),4),
                           p90Mm=round(float(np.percentile(abs(delta),90)),4)))
    return dict(rows=int(keep.sum()),errors=result)


def compare(photo,image,bare):
    """Report separate measurements of mass and flyaways at the front."""
    ref=source(photo)
    if not ref or not any(ref.values()):return
    raw=source(photo,contour=True)
    test=measure(image,bare)
    shape=measure(image,bare,contour=True)
    return {k:dict(photo=ref[k],render=test[k],outline=residual(raw[k],shape[k]))
            for k in ('left','right') if ref[k] and test[k]} or None
