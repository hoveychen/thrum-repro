"""Reproject the normally hidden wet edge of the lower lip in the open pose."""
from raster import read,raster,interp,sample
from base import ramp,unit
from motion import performances
from scipy.ndimage import gaussian_filter1d
import numpy as np
import cv2

def capture(fit,mesh,n):
    if not (fit.d/'mouth-mask.png').exists():return None
    # The wet edge touches the bottom arch in the mouth study. The edge
    # is also visible at maximum smile in the performance. Unwrap these
    # two curved bands into an along/across coordinate system.
    study=read(fit.d/'mouth-study.png')
    r,g,b=read(fit.d/'mouth-mask.png').transpose(2,0,1)
    lo=(g>162)&(b>162)&(r<68)
    lo=cv2.morphologyEx(lo.astype('B'),cv2.MORPH_OPEN,np.ones((13,13),'B'))
    lo=cv2.morphologyEx(lo,cv2.MORPH_CLOSE,np.ones((5,11),'B'))
    cols=np.flatnonzero(lo.sum(0)>18)
    if len(cols)<100:return None
    yy=len(lo)-1-lo[::-1,cols].argmax(0)
    valid=yy>.48*len(lo)
    cols,yy=cols[valid],yy[valid]
    if len(cols)<100:return None
    mid=np.median(cols)
    span=.463*np.ptp(cols)
    curve=gaussian_filter1d(yy.astype(float),9)
    pos,uv,norm,t,hand,tri,vi=mesh.frame()
    track=performances(fit.cfg.get('performance','standard')!='quiet',30)['Stretch']
    w=track['channels'][round(len(track['times'])*.51)]
    opened=(pos-fit.v[474])*100
    opened+=sum(d[vi]*w[k]*100 for k,d in mesh.shapes.items() if k in w)
    # A depth test rejects back-facing skin, tongue and teeth. The head
    # does not contain any of the dental meshes.
    s=20
    h,b,depth=raster(opened*[s,-s,1]+[720,410,0],tri,1440,840)
    openmask=(depth<-32).astype('B')
    _,labels=cv2.connectedComponents(openmask)
    seed=labels[440,720]
    if not seed:return None
    cavity=labels==seed
    u=np.flatnonzero(cavity.sum(0)>3)
    if len(u)<100:return None
    bottom=len(cavity)-1-cavity[::-1,u].argmax(0)
    center=(u[0]+u[-1])*.5
    scale=np.ptp(u)*.5
    lower=gaussian_filter1d(bottom.astype(float),6.)
    # Work in the small sub-rectangle containing the mouth on the HM08
    # atlas. Interpolate the actual opened surface and compare in camera.
    x0,x1=round(.399*n),round(.601*n)
    y0,y1=round(.615*n),round(.768*n)
    hit,bar,_=raster(np.c_[uv*[n,-n]+[-.5-x0,n-.5-y0],np.ones(len(uv))],tri,x1-x0,y1-y0)
    ok=hit>=0
    p=interp(opened,tri,hit[ok],bar[ok])
    cam=p*[s,-s,1]+[720,410,0]
    t=(cam[:,0]-center)/scale
    d=(cam[:,1]-np.interp(cam[:,0],u,lower))/s
    dz=sample(depth,cam[:,:2])-p[:,2]
    # Collect a little colour beyond the visibility edge for the seam.
    visible=ramp(5.1,1.68,dz)*ramp(-30,-19,p[:,2])
    gate=visible*ramp(1.02,.739,abs(t))*ramp(-.87,.14,d)
    gate*=ramp(5.64,2.52,d)*(.82+.18*ramp(.04,.44,abs(t)))
    gate*=ramp(31,21,abs(p[:,0]))
    xx=mid+span*t
    line=np.interp(xx,cols,curve)
    yy=line+32.+np.clip(d,0,6.7)*(study.shape[1]/98.)
    tone=sample(study,np.c_[xx,yy]).astype('f')
    # Avoid accidental enamel and corner pixels. Limit the intensity of
    # the photographed specular peak, then restore the wet highlight in 3D.
    centre=(abs(t)<.66)&(d>1.3)&(d<3)&(gate>.45)
    if not centre.any():return None
    mean=np.median(tone[centre],0)
    pigment=np.clip(tone-mean,-42.,37.)*.643+mean*[.91,.924,.96]
    pigment*=1-(.113*ramp(.37,1,abs(t))+.135*ramp(1.68,-.58,d))[:,None]
    response=ramp(.12,.34,(tone[:,0]-tone[:,1])/np.maximum(tone[:,0],1))
    pigment+=(1.-response[:,None])*(mean*.9-pigment)*.8
    alpha=np.zeros(ok.shape,'f');alpha[ok]=gate.clip(0,1)
    alpha=cv2.GaussianBlur(alpha,(0,0),.81)*ok
    tone=np.zeros((*ok.shape,3),'f');tone[ok]=pigment
    lum=cv2.cvtColor(tone,cv2.COLOR_RGB2GRAY)
    fold=lum-cv2.GaussianBlur(lum,(0,0),1.82)
    slope=[np.clip(-cv2.Sobel(fold,cv2.CV_32F,k,1-k)*.00265,-.13,.13) for k in (1,0)]
    surface=unit(np.dstack([*slope,np.ones_like(lum)]))
    print(fit.d.name,'wet lip',int((alpha>.5).sum()),'texels',flush=True)
    return np.s_[y0:y1,x0:x1],alpha,tone,surface

def apply(layer,field,kind):
    if layer is None:return
    region,weight,colour,normal=layer
    if kind=='albedo':goal=colour
    if kind=='normal':goal=normal
    if kind=='orm':
        crop=field[region]
        crop[:,:,1]=crop[:,:,1]*(1-weight)+100*weight
        return
    field[region]+=weight[:,:,None]*(goal-field[region])
