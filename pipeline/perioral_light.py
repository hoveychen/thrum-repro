"""Estimate broad upper-lip colour from the most even registered views.

The frontal image preserves pores, small marks and the oriented follicles.
The multi-angle projection and retexture give independent estimates of
the broad shadow below the nose. Work on the skin side of the measured
vermilion and cavity boundaries, then carry the estimate through animation.
"""
import cv2,numpy as np
from base import ramp
from raster import read,raster,interp,sample
from articulation import normalised
from observations import SAMPLES


def smooth_colour(rgb,w,sigma):
    def blur(a):
        return cv2.GaussianBlur(a.astype('f'),(0,0),sigma)
    mass=blur(w)
    return blur(rgb*w[:,:,None])/np.maximum(.001,mass[:,:,None]),mass


def skin_support(fit,h,n):
    from base import catmull,subset
    from conform import islands
    from nasal import cavity
    v,uv,ns,_,_,tri,indices=h.frame()
    pos=normalised(fit,v)
    wet=normalised(fit,fit.v)[474]
    x,y,z=(pos-wet).T
    region=(np.abs(x)<53.)&(y>-.5)&(y<52.)&(z>-28.)
    if not np.any(region):return
    coords=uv*[1,-1]*n+[0,n]-.5
    i,j=np.int32(np.floor(coords[region].min(0)-15)).clip(0,n)
    r,b=np.int32(np.ceil(coords[region].max(0)+15)).clip(0,n)
    q,bar,_=raster(np.c_[coords-[i,j],np.ones(len(v))],tri,r-i,b-j)
    ok=q>=0
    f,ft,tag=islands()
    ids,_,quad,_=subset(f,ft,tag==0)
    d=catmull(len(ids),quad)[0]@cavity(len(fit.v))[ids]
    P=interp(np.c_[pos,ns,d[indices]],tri,q[ok],bar[ok])
    x,y,z,_,_,nz,depth=P.T
    mouth=fit.studies['neutral']['mouth']
    if not np.isfinite(mouth['width']) or mouth['width']<=0:return
    u=(x-.5*(mouth['left']+mouth['right']))/(.5*mouth['width'])
    height=np.interp(u,SAMPLES,mouth['lips'][0])
    rel=y-height
    above=y-normalised(fit,fit.v[7086])[1]
    near=ramp(-23.,-9.,z-wet[2])*ramp(-.15,.42,nz)*ramp(.25,.042,depth)
    near*=ramp(-.4,1.56,rel)*ramp(25.,10.,above)*ramp(51.,37.,abs(x))
    use=ramp(34.,16.,abs(x))*ramp(17.,4.,above)*ramp(.07,2.1,rel)
    ref=(abs(x)>17.)&(abs(x)<36.)&(rel>4.)&(above<6.)&(near>.86)
    weight=np.zeros_like(q,dtype='f')
    weight[ok]=near
    return np.s_[j:b,i:r],ok,weight,ref,use


def apply(fit,h,skin):
    src=fit.d/'scan'
    if not (src/'projection.jpg').is_file():return
    sample_area=skin_support(fit,h,len(skin))
    if sample_area is None:return
    box,ok,w,ref,amount=sample_area
    if ref.sum()<80:return
    def tile(f):
        image=read(src/f)
        if len(image)!=len(skin):image=cv2.resize(image,(len(skin),)*2,interpolation=cv2.INTER_LINEAR)
        return image[box].astype('f')
    base=skin[box]
    support=w*ramp(18.,65.,base[:,:,0])
    def low(rgb,weight):return smooth_colour(rgb,weight,len(skin)/3072.*13.2)
    current,mass=low(base,support)
    tone=np.percentile(current[ok][ref],60,axis=0)
    sums=np.zeros_like(current)
    total=np.zeros_like(w)
    for file,confidence,strength in [('projection.jpg','confidence.png',1.),('retexture.jpg','retexture-confidence.png',.64)]:
        if not (src/file).is_file() or not (src/confidence).is_file():continue
        camera=tile(file)
        trust=tile(confidence)[:,:,1]/255.
        weights=w*trust*ramp(37.,94.,camera[:,:,0])*ramp(2.,21.,camera[:,:,0]-camera[:,:,2])
        observed,size=low(camera,weights)
        mask=ref&(size[ok]>.38)
        if mask.sum()<80:continue
        shared=np.percentile(observed[ok][mask],60,axis=0)
        observed*=np.clip(tone/np.maximum(shared,24.),.68,1.36)
        gate=ramp(.09,.47,size)*strength
        sums+=observed*gate[:,:,None]
        total+=gate
    goal=sums/np.maximum(.001,total[:,:,None])
    delta=goal-current
    band=delta@np.float32([.299,.587,.114])
    dye=delta-band[:,:,None]
    shift=np.clip(band,-27.,29.)[:,:,None]+.75*np.clip(dye,-12.,12.)
    gain=amount*w[ok]*ramp(.16,.42,mass[ok])*ramp(.16,.84,total[ok])
    base[ok]+=(.94*gain[:,None])*shift[ok]


class NeutralBand:
    """Filter only a valid skin band outside the moving upper lip."""
    def __init__(self,path,uv):
        self.rgb=None
        if not path.is_file():return
        image=read(path).astype('f')
        self.rgb=sample(image,uv*image.shape[1::-1]-.5)

    def transfer(self,tone,ok,visible,distance,u,top):
        if self.rgb is None:return
        # The weights also exclude any oral texel rolling out of the lip
        # or carrying the opposing side of the mouth through the wet line.
        outside=ramp(-.17,-2.16,distance)*ramp(1.03,.68,abs(u))
        outside*=ramp(.06,.68,visible)*top
        gate=np.zeros(ok.shape,'f')
        gate[ok]=outside
        if gate.sum()<50:return
        delta=np.zeros((*ok.shape,3),'f')
        delta[ok]=self.rgb-tone
        smooth,valid=smooth_colour(delta,gate,18.)
        strength=.87*outside*ramp(.06,.65,valid[ok])
        tone+=strength[:,None]*np.clip(smooth[ok],-34.,34.)

