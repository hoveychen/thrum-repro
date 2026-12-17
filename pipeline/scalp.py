"""Filter stretched texture on the shaved vault.

The conditioning render can contain long parallel tracks at its pole.
Detect the parallel signal on a patch of the *bald* overhead study. Borrow
only the high band of a second UV study where that study has independent,
less directional detail. Preserve the observed colour and the normal map
outside the support of the same pixels.
"""
import cv2,numpy as np
from base import ramp
from bake import blur
from raster import read


def coherence(lum,scale):
    band=blur(lum,1.35*scale)-blur(lum,8.5*scale)
    gx,gy=(cv2.Sobel(band,-1,i,1-i,scale=.125) for i in [1,0])
    xx,yy,xy=[blur(k,23.*scale) for k in (gx*gx,gy*gy,gx*gy)]
    return (xx-yy)/(xx+yy+.11), (2.*xy)/(xx+yy+.11)


def directional(lum,scale):
    return np.hypot(*coherence(lum,scale))


def copied_strokes(guide,photo,px):
    """Where the textured guide and the new capture share parallel strokes.

    The doubled-angle dot product distinguishes lines with the same axis
    from crossing lines. A confidence neighbourhood covers guide drift
    and the gaps between strokes. Use only with a clean independent view.
    """
    def vector(f):
        image=cv2.cvtColor(f,cv2.COLOR_RGB2GRAY).astype('f')
        return coherence(image,px*.1)
    ux,uy=vector(guide)
    vx,vy=vector(photo)
    confidence=ramp(.073,.30,ux*vx+uy*vy)
    confidence*=ramp(.26,.65,np.hypot(ux,uy))
    radius=max(1,int(round(3.*px)))
    footprint=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
    return blur(cv2.dilate(confidence,footprint),1.32*px)


def restore(src,albedo,normal):
    vault=src/'vault.png'
    if not vault.is_file() or not (src/'directUV.png').is_file():return
    cover=cv2.imread(str(vault),cv2.IMREAD_GRAYSCALE).astype('f')/255.
    if not np.any(cover>.31):return
    n=len(albedo)
    scale=n/3072.
    stop=min(n,int(np.max(np.where(cover>.01)[0]))+round(84*scale))
    cap=albedo[:stop]
    luma=lambda rgb:cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('f')
    lum=luma(cap)
    previous=directional(lum,scale)
    if np.max(previous*cover[:stop])<.54:return
    diffuse=read(src/'directUV.png')
    if len(diffuse)!=n:
        diffuse=cv2.resize(diffuse,(n,n),interpolation=cv2.INTER_AREA)
    diffuse=diffuse[:stop]
    raw=luma(diffuse)
    other=directional(raw,scale)
    keep=ramp(.048,.36,previous-other)*ramp(41.,78.,blur(raw,18.*scale))
    keep*=ramp(.42,.93,cover[:stop])
    weight=keep*ramp(.45,.768,previous)
    weight=blur(cv2.dilate(weight,np.ones((13,13),'B')),9.*scale)
    weight*=ramp(.08,.38,cover[:stop])
    # Suppress the specific directional band. Resampling unchanged
    # diffuse colour across an island would create a new sagittal seam.
    high=lum-blur(lum,14.4*scale)
    independent=raw-blur(raw,7.*scale)
    offset=np.clip(independent,-10.,10.)*1.12-np.clip(high,-43.,43.)
    cap+=offset[:,:,None]*weight[:,:,None]
    normal[:stop,:,:2]*=1.-.77*weight[:,:,None]


def root_band(photo,mask,pitch):
    """High frequencies of a clean bald portrait, excluding the backdrop.

    Normalised filtering keeps a light background out of the samples
    even for a sparse patch at the boundary. Do not recover long lines.
    """
    lum=cv2.cvtColor(photo,cv2.COLOR_RGB2GRAY).astype('f')
    skin=mask.astype('f')
    def average(r):
        return blur(lum*skin,r*pitch)/np.maximum(.001,blur(skin,r*pitch))
    baseline=average(.266)
    broad=average(.74)
    raw=lum-baseline
    signal=np.clip(raw,-36.,25.)
    middle=np.clip(baseline-broad,-18.,17.)
    density=np.sqrt(np.maximum(0.,blur(signal*signal*skin,2.4*pitch)))
    return signal,middle,density


def roots(fit,mesh,skin):
    """Restore observed short stubble without stretching it across the pole.

    Match the measured vertical contour before transferring the small
    band. Weight by the local sampling angle and limit physical lengths
    in the destination so even a short line cannot stretch over the vault.
    """
    from scipy.ndimage import gaussian_filter1d
    from raster import raster,interp,sample
    from skincam import silhouette
    from base import unit
    src=read(fit.d/'front.png')
    subject=silhouette(src,read(fit.d/'mask.png'))
    scale=fit.scale*.01
    if scale<3.:return
    hi,mid,energy=root_band(src,subject,scale)
    # A lower source pitch loses more energy on the first bilinear
    # reduction. Limit compensation for low-resolution references.
    gain=np.clip(13.45/scale,1.56,2.32)
    pos,uv,norm,_,_,tri,_=mesh.frame()
    p=fit.pixels(pos)
    index,_,z=raster(np.c_[p,pos[:,2]],tri,src.shape[1],src.shape[0])
    def edge(binary):
        return gaussian_filter1d(np.argmax(binary,axis=0).astype('f'),.73*scale)
    boundary=edge(subject)
    initial=edge(index>=0)
    top=(fit.center[1]-initial[int(round(fit.center[0]))])/scale
    if top<54.:return
    shift=boundary-initial
    support=ramp(5.2,1.3,abs(shift)/scale)*ramp(1.5,4.,boundary)
    # The principal view may be very foreshortened. Rasterise occlusion
    # at its native pitch and use distance to the edge of *both* masks.
    distance=cv2.distanceTransform(subject,cv2.DIST_L2,5)/scale
    n=len(skin)
    geometry=tri[(pos[tri,1].max(1)-fit.eye_y)*100.>top*.45]
    if not len(geometry):return
    corners=uv*[n,-n]+[-.5,n-.5]
    x0,y0=np.maximum(0,np.floor(corners[geometry].min(axis=(0,1))).astype(int)-5)
    x1,y1=np.minimum(n,np.ceil(corners[geometry].max(axis=(0,1))).astype(int)+6)
    tile=skin[y0:y1,x0:x1]
    q,b,_=raster(np.c_[corners-[x0,y0],np.ones(len(pos))],geometry,x1-x0,y1-y0)
    inside=q>=0
    hit=q[inside]
    bar=b[inside]
    points=interp(pos,geometry,hit,bar)
    view=unit(interp(norm,geometry,hit,bar))
    x,y,d=((points-[0.,fit.eye_y,fit.eye_z])*100.).T
    uv=fit.pixels(points)
    live=ramp(.031,.005,sample(z,uv)-points[:,2])
    ix=np.clip(np.rint(uv[:,0]).astype(int),0,len(boundary)-1)
    uv[:,1]+=shift[ix]*ramp(24.,3.,(uv[:,1]-initial[ix])/scale)
    depth=sample(distance,uv)
    gate=live*support[ix]*ramp(.58,.78,y/top)*ramp(68.,49.,abs(x))
    gate*=ramp(.152,.414,view[:,2])*ramp(1.1,3.54,depth)*ramp(33.,18.,depth)
    gate*=ramp(.6,2.,sample(energy,uv))
    scale=n/3072.
    luma=cv2.cvtColor(tile,cv2.COLOR_RGB2GRAY)
    soft=blur(luma,2.7*scale)
    short=np.zeros_like(luma)
    short[inside]=gate*np.clip(gain*sample(hi,uv,cv2.INTER_CUBIC)+.59*sample(mid,uv)
                                 -(luma-soft)[inside],-46.,38.)
    change=short-.85*blur(short,4.24*scale)
    tile[inside]+=change[inside,None]

