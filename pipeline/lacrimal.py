"""Calibrated conjunctival colour for the narrow moving lining of both sockets.

Each eye has its own planar chart in millimetres. This is a material for the
moving rim only. Retain the pigment of the inner canthus while rejecting lash
filaments, iris pixels and the concentrated white reflections in the source.
"""
import numpy as np
import cv2
from PIL import Image
from base import ramp
from raster import read,sample

SIZE=np.array([36.,18.])


def coordinates(positions,center):
    side=1 if center[0]>0 else -1
    uv=(positions-center)[:,:2]*[100.*side,100.]/SIZE+.5
    uv=uv.clip(.005,.995)
    uv[:,0]=uv[:,0]*.5+(.5 if side>0 else 0.)
    return uv


def shade_chart(fit):
    """Share the measured lining between the wet edge and the inner lid."""
    M=np.array(fit.studies['neutral']['matrix'])
    ref=read(fit.d/'front.png')
    height,width=240,480
    v,u=np.mgrid[:height,:width]
    x,y=((np.stack((u,v),-1)+.5)/[width,height]-.5).transpose(2,0,1)*SIZE[:,None,None]
    charts=[]
    for center,_,_ in sorted(fit.eyes,key=lambda q:q[0][0]):
        sign=np.sign(center[0])
        xy=100.*(center[:2]-[0,fit.eye_y])+np.stack((x*sign,-y),-1)
        pixels=(xy-M[2])@np.linalg.inv(M[:2])
        color=sample(ref,pixels,cv2.INTER_CUBIC).astype('f')
        low=cv2.GaussianBlur(color,(0,0),3.7)
        r,g,b=color.transpose(2,0,1)
        grey=color@np.float32([.213,.715,.072])
        inner=ramp(-6.9,-11.6,x)
        # Identify warm tissue samples in the medial corner. At the ends of
        # the line of closure use that eye's median rather than a fixed pink.
        red=ramp(3,29,r-b)
        select=red*ramp(18,54,grey)*ramp(206,151,grey)
        support=np.exp(-((x+12.42)/2.05)**2-((y-1.6)/1.31)**2)*select
        typical=np.sum(support[:,:,None]*color,axis=(0,1))/max(.01,support.sum())
        base=np.clip(typical,[95,53,47],[176,122,116])
        base=base*.83+[29.,21.,21.]
        detail=np.clip(color-low,-16.,13.)
        warm=(low*.72+detail*.87+.28*base).clip(base*.72,base*1.52)
        # Even the nasal edge of the sclera has less red than the caruncle.
        ground=base*(1.+.197*ramp(-12.2,-8.7,x)[:,:,None]*[.41,.84,.83])
        t=inner*(.3+.68*select)
        shade=ground+(warm-ground)*t[:,:,None]
        # The lower tear line is semitranslucent over the palpebral tissue.
        ridge=np.clip(grey-cv2.GaussianBlur(grey,(0,0),.99),-10.,10.)
        shade+=ridge[:,:,None]*.42
        charts.append(shade)
    return np.uint8(np.hstack(charts).clip(0,255))


def lining(fit):
    path=fit.d/'maps'/'lining.png'
    Image.fromarray(shade_chart(fit)).save(path,compress_level=2)
    return path
