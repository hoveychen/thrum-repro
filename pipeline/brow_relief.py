"""Solve moving fold colour from the posed head, at capture time.

Compare two directional bands, in millimetres, on the same piece of skin.
Static melanin and low spatial frequencies stay in the neutral material.
Two coefficients suffice for a local change in the diffuse response, one
for attenuation and one for the red/green balance. Both are zero at rest.
"""
import cv2
import numpy as np
from base import unit,ramp,normals
from raster import read,raster,interp,sample
from light_response import illuminate,display,LUMA

PITCH=7.5
SCALE=2.18
OPPONENT=np.float32([.76,-.24,-.56])
WIDTH,HEIGHT=1080,480
ORIGIN=np.float32([WIDTH*.5,78.*PITCH])


def pixels(v):
    return v[:,:2]*np.float32([PITCH,-PITCH])+ORIGIN


def sensor(rgb):
    return np.stack((rgb@LUMA,rgb[...,0]-rgb[...,1]),axis=-1)


def solve(diffuse,specular,wanted):
    """Invert the local two-channel response of the neutral skin material.

    Including the reflected lobe matters. The same pigment change under
    a bright softbox is less visible than it is at the temple.
    """
    def response(shift):
        return sensor(display(diffuse*np.exp(shift*SCALE)+specular))
    eps=.022
    level=(response(eps)-response(-eps))/(2*eps)
    colour=(response(eps*OPPONENT)-response(-eps*OPPONENT))/(2*eps)
    a,c=level.T
    b,d=colour.T
    y,h=wanted.T
    det=np.maximum(980.,a*d-b*c)
    return np.column_stack(((y*d-b*h)/det,(a*h-c*y)/det))


def filter_band(measured):
    """Remove broad light falloff and suppress uncorrelated pore noise."""
    def soft(x,y):
        return cv2.GaussianBlur(measured,(0,0),PITCH*x,sigmaY=PITCH*y)
    # Horizontal furrows retain sharp vertical profiles. Isotropic high
    # pass would transfer small freckles from the generated expression.
    narrow=soft(.42,.14)
    medium=soft(.79,.88)
    wide=soft(1.47,2.52)
    feature=(narrow-medium)+.87*(medium-wide)
    dx,dy=(cv2.Sobel(feature[:,:,0],cv2.CV_32F,k,1-k,scale=PITCH*.125) for k in (1,0))
    xx,yy=[cv2.GaussianBlur(a*a,(0,0),1.25*PITCH) for a in (dx,dy)]
    return feature,ramp(.38,.77,yy/(xx+yy+1.5))


class Exposure:
    """A small orthographic rendering of the actual carried UV material."""
    def __init__(self,mesh,out):
        self.skin=read(out/'skin.jpg')
        self.rough=read(out/'orm.png')[:,:,1].copy()
        self.normal=read(out/'normal.jpg')
        _,uv,_,self.t,self.signs,self.tri,_=mesh.frame()
        self.coords=np.c_[uv[:,0],1.-uv[:,1]].astype('f')

    def measure(self,fit,key,shape,point):
        record=fit.studies[key]
        M=np.asarray(record['matrix']).T*np.float32([[PITCH],[-PITCH]])
        M[:,2]+=ORIGIN
        image=cv2.warpAffine(read(fit.d/record['source']),M,(WIDTH,HEIGHT),
                             flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
        q,b,z=raster(np.c_[pixels(shape),shape[:,2]],self.tri,WIDTH,HEIGHT)
        ok=q>=0
        prop=lambda v:interp(v.astype('f'),self.tri,q[ok],b[ok])
        coords=prop(self.coords)
        def tex(a):return sample(a,coords*len(a)-.5).astype('f')
        ns=unit(prop(normals(shape,self.tri)))
        t=prop(self.t)
        t=unit(t-ns*np.sum(ns*t,axis=1,keepdims=True))
        bit=-np.cross(ns,t)*prop(self.signs[:,None])
        d=tex(self.normal)/127.5-1.
        nd=unit(ns*d[:,2:]+.84*(t*d[:,:1]+bit*d[:,1:2]))
        from light_response import capture
        diffuse,spec=illuminate(ns,nd,tex(self.skin),tex(self.rough)/255.,side=capture(fit)['side'])
        predicted=np.zeros((*ok.shape,2),'f')
        predicted[ok]=sensor(display(diffuse+spec))
        have,a=filter_band(predicted)
        want,b=filter_band(sensor(image.astype('f')))
        energy=np.maximum(a,b)
        target=want*np.float32([1.13,1.02])-have
        # Both signed axes share the same support. In particular a warm
        # trough may need to disappear a few mm from the new cold shoulder.
        output=np.zeros_like(predicted)
        edge=cv2.distanceTransform(ok.astype('B'),cv2.DIST_L2,5)
        score=ramp(2.*PITCH,5.*PITCH,edge[ok])*ramp(.19,.62,ns[:,2])
        result=solve(diffuse,spec,target[ok])
        output[ok]=result*(score*energy[ok])[:,None]
        return sample(output,pixels(point),cv2.INTER_CUBIC)

