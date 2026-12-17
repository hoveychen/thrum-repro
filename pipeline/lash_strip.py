"""Remove photographed shafts from the moving lid, retaining the fold.

The strip follows the REST surface of the fitted upper lid. Distance is
measured outwards from the root rail along the mesh, never up a photo.
"""
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d
from base import ramp
from palpebral import chart
from raster import raster,interp,sample

PITCH=16.
SIZE=(513,153)


def unwrap(mesh,center,ring,n):
    _,uv,_,_,_,_,vi=mesh.frame()
    arc=chart(mesh,ring,center,0)[:,:27]
    # The upper lid is a single island with no texture seams.
    single=np.zeros((len(mesh.v),2))
    single[vi]=uv
    xy=single[arc]*[n,-n]+[-.5,n-.5]
    surface=mesh.v[arc]*100.
    delta=np.linalg.norm(np.diff(surface,axis=0),axis=-1)
    dist=np.r_[np.zeros((1,arc.shape[1])),np.cumsum(delta,axis=0)]
    dist-=dist[6].copy()
    tangent=np.linalg.norm(np.diff(surface[10],axis=0),axis=-1)
    u=np.r_[0.,np.cumsum(tangent)]
    u*=float(SIZE[0]-1)/max(1e-8,u[-1])
    a=np.broadcast_to(u,arc.shape)
    st=np.stack([a,128.-PITCH*dist],axis=-1)
    # A pair of triangles per quad yields an invertible local chart.
    ids=np.arange(arc.size).reshape(arc.shape)
    p=ids[:-1,:-1].ravel()
    f=p[:,None]+[0,1,1+arc.shape[1],arc.shape[1]]
    tri=np.vstack([f[:,[0,1,2]],f[:,[2,3,0]]])
    st=st.reshape(-1,2)
    xy=xy.reshape(-1,2)
    def lookup(source,dest,size):
        hits,bars,_=raster(np.c_[source,np.ones(len(source))],tri,*size)
        ok=hits>=0
        return ok,interp(dest,tri,hits[ok],bars[ok])
    lo=np.floor(xy.min(0)).astype(int)
    hi=np.ceil(xy.max(0)).astype(int)
    origin=np.s_[lo[1]:hi[1],lo[0]:hi[0]]
    ok,coords=lookup(xy-lo,st,hi-lo)
    support,forward=lookup(st,xy-lo,SIZE)
    return origin,ok,coords,support,forward


def strip(data,layer):
    window,_,_,support,forward=layer
    image=np.zeros((*support.shape,3),'f')
    image[support]=sample(data[window],forward,cv2.INTER_CUBIC)
    return image


def trace_fold(value):
    """Trace the continuous supratarsal fold from nasal to temporal end."""
    field=cv2.GaussianBlur(value,(0,0),2.1)
    y,x=np.indices(field.shape,dtype='f')
    top=field[:100]
    distance=((128-y[:100])/PITCH)
    up=cv2.remap(field,x[:100],np.maximum(0.,y[:100]-11.),cv2.INTER_LINEAR)
    low=field[11:111]
    cost=-np.clip(.69*up+.31*low-top,-7.,62.)+.55*(distance-4.1)**2
    cost+=18.*ramp(6.6,8.,distance)+14.*ramp(3.2,1.8,distance)
    penalty=np.array([9.3,1.67,0.,1.67,9.3])[:,None]
    p=np.pad(cost[:,0],2,constant_values=np.inf)
    route=np.zeros(cost.shape,'i')
    for k in range(1,cost.shape[1]):
        plans=np.lib.stride_tricks.sliding_window_view(p,5).T+penalty
        p[2:-2]=cost[:,k]+plans.min(0)
        route[:,k]=plans.argmin(0)-2
    best=np.empty(cost.shape[1],'i')
    best[-1]=p.argmin()-2
    for i in range(len(best)-1,0,-1):best[i-1]=best[i]+route[best[i],i]
    return gaussian_filter1d(best.astype('f'),3.)


def clean(image):
    """Trace the discontinuous, near-normal strokes climbing from the margin."""
    # Parameter grid samples 16 times per mm. Morphology along the tangent
    # leaves a transverse wrinkle in place even on the curved eyelid.
    def blur(a,s):return cv2.GaussianBlur(a,(0,0),s)
    value=image@np.float32([.213,.715,.072])
    d=np.arange(len(image))[:,None]-trace_fold(value)[None,:]
    skin=ramp(3.2,9.,d)
    height=(128.-np.arange(len(image))[:,None])/PITCH
    field=blur(value,1.12)
    line=cv2.morphologyEx(field,cv2.MORPH_CLOSE,np.ones((1,23),'B'))
    gap=line-field
    signal=np.float32(skin*ramp(9.,42.,gap)*ramp(7.5,6.53,height)*ramp(.42,1.61,height))
    radius=13
    y,x=np.mgrid[-radius:radius+1,-radius:radius+1]
    bank=[]
    for slope in np.arange(-.55,.61,.16):
        k=np.float32(np.exp(-.5*((x-slope*y)/1.15)**2))
        bank.append(cv2.filter2D(signal,-1,k/k.sum()))
    ridge=np.maximum.reduce(bank)
    seeds=(ridge>.203)&(gap>11.)
    count,labels,stats,_=cv2.connectedComponentsWithStats(seeds.astype('B'))
    accepted=np.zeros(count,'f')
    for k in range(1,count):
        _,t,w,h,_=stats[k]
        if h>=12 and t+h>=82 and h>=w*.84:
            accepted[k]=ramp(.211,.49,ridge[labels==k].max())
    strength=accepted[labels]*ramp(2.,13.,gap)*skin
    # Sparse dark pores or a split in a crow's foot must not be enough.
    if np.count_nonzero(accepted>.16)<2:return image,np.zeros_like(value)
    consensus=ramp(110.,358.,strength.sum())
    if not consensus:return image,np.zeros_like(value)
    area=cv2.dilate(strength.astype('f'),np.ones((9,7),'B'))
    alpha=blur(area,1.63)*consensus*ramp(7.5,6.8,height)*ramp(.3,.77,height)*ramp(2.,6.,d)
    # Interpolate from clean skin on the same side of the traced crease.
    # Exclude contiguous dark clusters so a neighbouring fibre never serves as pigment.
    damaged=alpha*(ramp(2.4,9.,gap)+ramp(2.4,12.,field-value+gap*.44))
    donor=(1.-np.minimum(1.,damaged))**4*ramp(1.7,7.,d)
    def smooth(a):return cv2.GaussianBlur(a.astype('f'),(0,0),7.6,sigmaY=2.71)
    estimate=smooth(image*donor[:,:,None])/np.maximum(.016,smooth(donor))[:,:,None]
    target=image+np.maximum(0.,estimate-image)*np.minimum(1.,1.65*damaged)[:,:,None]
    # Catch a specular core visible between fibres. Check both brightening
    # and loss of chroma against unoccluded donors on this lid.
    def local(q):return cv2.GaussianBlur(q.astype('f'),(0,0),17.,sigmaY=5.1)
    def chrom(q):return (q[:,:,0]-q[:,:,2])/np.maximum(47.,q.mean(2))
    base=blur(target.astype('f'),2.45)
    weights=skin*ramp(.4,1.8,height)
    core=local(base*weights[:,:,None])/np.maximum(.05,local(weights))[:,:,None]
    neutral=ramp(.055,.185,chrom(core)-chrom(base))
    excess=ramp(5.,33.,(base-core).mean(2))
    weights*=1.-neutral*excess
    core=local(base*weights[:,:,None])/np.maximum(.05,local(weights))[:,:,None]
    delta=np.minimum(0.,core-base)
    seed=neutral*ramp(6.,29.,-delta.mean(2))
    glare=blur(cv2.dilate(seed,np.ones((13,13),'B')),3.)*ramp(.014,.059,chrom(core)-chrom(base))
    glare*=skin*consensus
    target+=delta*glare[:,:,None]
    return target,alpha


def clean_lids(fit,mesh,skin,normal=None):
    """Transfer corrections back only where a stroke survives detection."""
    if not getattr(fit,'eyeTraces',None):return []
    report=[]
    for center,radius,ring in fit.eyes:
        layer=unwrap(mesh,center,ring,len(skin))
        base=strip(skin,layer)
        corrected,w=clean(base)
        if not np.any(w):
            report.append(0)
            continue
        window,ok,coords,support,_=layer
        valid=cv2.erode(support.astype('B'),np.ones((5,5),'B'))
        delta=sample(np.float32((corrected-base)*valid[:,:,None]),coords,cv2.INTER_CUBIC)
        mask=sample(np.float32(w*valid),coords)
        bb=skin[window]
        # Replace the shaft at native resolution. A round trip through
        # two filters otherwise leaves a narrow dark thread in the atlas.
        original=bb[ok]
        repaired=sample(np.float32(corrected),coords,cv2.INTER_CUBIC)
        weight=ramp(.1,.7,mask)*ramp(1.6,13.,(repaired-original).mean(1))
        lift=weight[:,None]*(repaired-original-delta)
        bb[ok]=np.clip(original+delta+lift,0.,255.)
        if normal is not None:
            patch=normal[window]
            slopes=patch[ok]
            slopes[:,:2]*=1.-.84*mask[:,None]
            patch[ok]=slopes/np.maximum(np.linalg.norm(slopes,axis=-1,keepdims=True),.0001)
        report.append(int(np.count_nonzero(mask>.45)))
    return report
