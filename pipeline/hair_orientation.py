"""Image gradients to unoriented fibre directions in 2D and 3D."""
import cv2
import numpy as np
from base import unit,ramp
from raster import sample


def blur(a,sigma):
    return cv2.GaussianBlur(a,(0,0),sigma)


def gradients(channel,mask,scales=(.72,1.9),noise=1.6):
    """Double the angles so that a stroke and its reverse cast identical votes."""
    image=channel.astype('f')
    total=np.zeros((*mask.shape,2),'f')
    norm=0.
    for i,scale in enumerate(scales):
        smooth=blur(image,scale)
        gx=cv2.Scharr(smooth,cv2.CV_32F,1,0,scale=scale/32)
        gy=cv2.Scharr(smooth,cv2.CV_32F,0,1,scale=scale/32)
        if gx.ndim==2:
            gx=gx[...,None]
            gy=gy[...,None]
        # Robust structure tensor. A silhouette against white should not
        # overwhelm all of the texture inside a clump.
        xx,xy,yy=[np.sum(a*b,axis=2) for a,b in ((gx,gx),(gx,gy),(gy,gy))]
        weight=mask/(xx+yy+noise**2)
        dx=blur(weight*(yy-xx),3.7*scale)
        dy=blur(weight*(-2*xy),3.7*scale)
        power=blur(weight*(xx+yy),3.7*scale)
        k=.63**i
        total+=np.stack((dx,dy),axis=2)*(k/(power+.044))[...,None]
        norm+=k
    return (total/norm).astype('f')


def image_field(im,mask):
    return gradients(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),mask,noise=.96)


def maps_field(rgb,mask,normal=None,depth=None):
    photo=image_field(rgb,mask)
    if normal is None or depth is None:return photo
    valid=mask&(normal.max(-1)>105)&(depth.min(-1)<210)
    relief=gradients(normal,valid,noise=2.3)
    layers=gradients(depth,valid,noise=1.4)
    # A generated discontinuity can be shifted by several pixels. Treat
    # two agreeing derivatives as a weak vote inside a poorly textured
    # patch. Never replace a confident photographic direction with one.
    weight=ramp(.57,.14,np.linalg.norm(photo,axis=-1))
    weight*=ramp(.028,.21,np.sum(relief*layers,axis=-1))
    weight*=ramp(.67,.99,blur(valid.astype('f'),3.6))
    hint=.73*relief+.27*layers
    weight*=ramp(-.13,.0,np.sum(photo*hint,axis=-1))
    return (photo+.57*weight[...,None]*hint).astype('f')


def line(field):
    a=.5*np.arctan2(field[...,1],field[...,0])
    return np.stack((np.cos(a),np.sin(a)),axis=-1)


def stroke_map(rgb,field,mask,stride=19):
    """Visualize local direction and confidence. Strokes have no root sign yet."""
    im=(rgb.astype('f')*.77+np.where(mask,14.,33.)[...,None]).clip(0,255).astype('uint8')
    y,x=np.mgrid[stride//2:rgb.shape[0]:stride,stride//2:rgb.shape[1]:stride]
    good=mask[y,x]& (np.linalg.norm(field[y,x],axis=-1)>.14)
    points=np.c_[x[good],y[good]]
    d=field[y[good],x[good]]
    c=np.linalg.norm(d,axis=1)
    t=line(d)*(.67*stride)*np.sqrt(c[:,None])
    for xy,r,v in zip(points,t,c):
        tint=(253,199,118) if v<.4 else (100,242,212)
        cv2.line(im,tuple((xy-r).astype(int)),tuple((xy+r).astype(int)),tint,2,cv2.LINE_AA)
    return im


def measure(path,key,size=1024,perception=True):
    """Evaluate the fitted maps at a shared working resolution without tone conversion."""
    def read(suffix):
        bgr=cv2.imread(str(path/(key+suffix+'.png')))
        if bgr is None:raise ValueError('Missing observation '+key+suffix)
        return cv2.resize(bgr,(size,size),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
    rgb=read('')
    mask=rgb.mean(-1)<194
    if not perception:return rgb,mask,maps_field(rgb,mask)
    normal=read('-normal')
    depth=read('-depth')
    return rgb,mask,maps_field(rgb,mask,normal,depth)
