"""Measure how much of a crease the projected material already carries.

This pass runs in the registered expression camera, before lighting.
It does not need a renderer. Estimate the oriented change in *existing*
pigment that the moving chart would otherwise count a second time.
"""
import numpy as np
import cv2
from base import ramp
from raster import read,raster,interp,sample


def layers(log,pitch):
    """Sign-preserving band on coherent structures larger than individual pores."""
    def blur(a,s):return cv2.GaussianBlur(a,(0,0),s*pitch)
    narrow=blur(log,.27)
    wide=blur(log,1.51)
    value=narrow-.76*wide-.24*blur(log,3.04)
    dx,dy=(cv2.Sobel(value,cv2.CV_32F,k,1-k,scale=pitch*.125) for k in (1,0))
    xx,yy,xy=[blur(q,1.15) for q in (dx**2,dy**2,dx*dy)]
    coherence=np.hypot(xx-yy,2*xy)/(xx+yy+.00061)
    guard=ramp(.22,.80,coherence)*ramp(.00016,.0059,xx+yy)
    return value,guard


class Pigment:
    def __init__(self,src,uv,f):
        self.skin=cv2.cvtColor(read(src),cv2.COLOR_RGB2GRAY).astype('f')
        self.uv=np.c_[uv[:,0],1.-uv[:,1]]*self.skin.shape[::-1]-.5
        self.f=f

    def project(self,shape,p):
        # A local metric camera. Orthographic and centered on the mouth,
        # independent of the actual resolution of the reference plates.
        pitch=6.
        width,height=960,768
        pixels=lambda a:a[:,:2]*[pitch,-pitch]+[width*.5,64.]
        tri,b,z=raster(np.c_[pixels(shape),shape[:,2]],self.f,width,height)
        ok=tri>=0
        uv=interp(self.uv,self.f,tri[ok],b[ok])
        log=np.zeros_like(z)
        log[ok]=np.log(sample(self.skin,uv)+11.)
        # Discard the rim of a visible occluder. Normalized convolution
        # would still leak a nostril or cavity into the skin evidence.
        self.log=log
        edge=cv2.distanceTransform(ok.astype('B'),cv2.DIST_L2,5)
        signal,confidence=layers(log,pitch)
        gradient=np.hypot(*(cv2.Sobel(z,cv2.CV_32F,k,1-k,scale=pitch*.125) for k in (1,0)))
        confidence*=ramp(3.*pitch,7.*pitch,edge)*ramp(2.4,.84,gradient)
        xy=pixels(p)
        confidence=sample(confidence,xy)*ramp(1.37,.14,abs(p[:,2]-sample(z,xy)))
        return sample(signal,xy).clip(-.47,.38),confidence


def correct_profile(fit,key,field,skin,p,trace,confidence):
    """Fit the cross-section independently along both sides of the fold.

    The resting pigment may be one or two mm from the moving groove.
    Compare centred, directionally smoothed log intensities on both
    shoulders in the posed camera. Ignore absolute exposure and hue.
    """
    from scipy.ndimage import gaussian_filter,gaussian_filter1d
    pose=fit.studies[key]
    M=np.asarray(pose.get('mouthMatrix',pose['matrix']))
    image=cv2.cvtColor(read(fit.d/pose['source']),cv2.COLOR_RGB2GRAY).astype('f')
    inverse=np.linalg.inv(M[:2])
    x,y,z=p.T
    step=.1
    u=np.arange(-85,86)*step
    for side,arc in trace.items():
        xx,yy,valid,contrast,spread=arc.T
        s=gaussian_filter1d(np.gradient(xx*side,yy),2.3)
        scale=np.hypot(1.,s)
        t=u[None,:]/scale[:,None]
        # Orient the strip so that positive u always points outwards.
        X=xx[:,None]+side*t
        Y=yy[:,None]-s[:,None]*t
        xy=np.stack((X,Y),axis=2)
        source=sample(image,(xy-M[2])@inverse)
        uv=xy*[6.,-6.]+[480.,64.]
        pigment=sample(skin,uv)
        def band(a):
            detail=gaussian_filter(a,(3.2,1.73))
            return detail-gaussian_filter1d(detail,19.5,axis=1)
        target=band(np.log(source+10.))
        have=band(pigment)
        # More surface is hidden in a wide smile. Its measured valley
        # can be deeper than a gentle smile on the same pair of cheeks.
        gape=ramp(4.5,14.,pose['mouth']['aperture'])
        bite=ramp(2.4,.15,pose['mouth']['aperture'])
        shoulder=np.median(target[:,abs(u)<.61],axis=1)
        deep=ramp(-.26,-.64,shoulder)[:,None]
        # Fit only the extra local change. Avoid mixing a weak fold
        # twice with the softer contact already supplied by geometry.
        resting=np.quantile(abs(have[:,abs(u)<3.7]),.90,axis=1)
        carried=gaussian_filter1d(ramp(.048,.159,resting),6.2)[:,None]
        # If a registered trough already crosses the chart, separate its
        # centre from the newly exposed line. An unmarked cheek needs
        # less material contrast where the moving pad supplies the ridge.
        amount=.696+.165*deep+.28*bite+.185*gape
        amount+=carried*(.125+.27*gape+.09*bite)
        missing=target*amount-have*(1.17+.13*carried)
        # Interpolate this change back to the fixed material coordinates,
        # solving the closest point on the curved strip twice.
        h=np.clip(y,yy[0],yy[-1])
        q=side*x>0
        q&=abs(x-np.interp(h,yy,xx))<13.
        q&=(y>yy[0])&(y<yy[-1])&(z>-41.)
        if not q.any():continue
        h=h[q]
        for _ in range(3):
            slope=np.interp(h,yy,s)
            d=(x[q]-np.interp(h,yy,xx))*side
            h+=np.clip((d*slope+y[q]-h)/(1.+slope*slope),-3.1,3.1)
        cross=np.hypot(1.,slope)*d
        corrected=sample(missing,np.c_[(cross-u[0])/step,(h-yy[0])/(yy[1]-yy[0])])
        strength=np.interp(h,yy,valid*contrast)
        # Approaching the lower return, prevent any corner shadow from
        # being impressed a second time on the moving tissue.
        level=h-.5*(yy[0]+yy[-1]-2.)
        blend=ramp(.046,.27,strength)*ramp(6.6,2.,abs(cross))
        upper=ramp(-8.,3.,level)
        tail=ramp(-.74,-8.,level)*ramp(-26.,-19.,level)*np.interp(h,yy,carried[:,0])
        blend*=(upper+.78*tail)*ramp(24.,19.,level)
        blend*=ramp(14.,21.,abs(x[q]))*ramp(-30.,-17.,z[q])
        blend*=.93*ramp(.05,.73,confidence[q])
        field[q]+=blend*(np.clip(corrected,-.81,.32)-field[q])
    return field

