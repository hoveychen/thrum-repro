"""Calibrate separate eye crops without moving the measured lid geometry.

The extra pixels are hypotheses for small-scale texture. Original pose
landmarks and the observed opening remain authoritative. Reject a local
match when motion is implausible, inconsistent or changes image structure.
"""
from functools import lru_cache
import cv2,json
import numpy as np
from PIL import Image
from raster import read,sample
from base import ramp
from orbital import X
from scipy.ndimage import gaussian_filter1d

def available(fit):
    folder=fit.d/'performance'
    return bool(fit.identity and all((folder/path).is_file()
                for path in ('eyes.json','eyes.png','eye-detail.png')))

def signal(im):
    lum=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype('f')
    soft=cv2.GaussianBlur(lum,(0,0),2.3)
    broad=cv2.GaussianBlur(lum,(0,0),11.)
    local=soft-broad
    return np.clip(.62*soft+1.6*local+48,0,255).astype('B')

def flow(a,b):
    v=cv2.calcOpticalFlowFarneback(a,b,None,.5,5,45,5,7,1.62,0)
    return cv2.GaussianBlur(v,(0,0),3.7)

def align(guide,macro):
    h,w=guide.shape[:2]
    base=cv2.resize(macro,(w,h),interpolation=cv2.INTER_AREA)
    u=signal(guide)
    v=signal(base)
    a=flow(u,v)
    b=flow(v,u)
    y,x=np.mgrid[:h,:w].astype('f')
    xy=np.dstack((x,y))+a
    back=a+sample(b,xy)
    dist=np.linalg.norm(a,axis=2)
    error=np.linalg.norm(back,axis=2)
    before=np.abs(u.astype('f')-v)
    after=np.abs(u.astype('f')-sample(v,xy))
    diff=cv2.GaussianBlur(after,(0,0),4.)
    confidence=ramp(5.35,1.7,error)*ramp(54.,24.,dist)*ramp(43.,11.,diff)
    confidence*=ramp(0,12,np.minimum.reduce((xy[:,:,0],xy[:,:,1],w-xy[:,:,0],h-xy[:,:,1])))
    summary=dict(halfResolution=[w,h],medianTravelPx=np.round(np.median(dist),3),
                 reciprocalPx=np.round(np.median(error),3),
                 before=np.round(before.mean(),3),after=np.round(after.mean(),3),
                 support=np.round(np.mean(confidence>.45),4))
    return a,confidence,summary

@lru_cache(maxsize=6)
def tile(folder,key):
    info=json.loads((folder/'eyes.json').read_text())[key]
    cell=info['cell']
    with Image.open(folder/'eyes.png') as im:
        target=np.array(im.crop(cell).convert('RGB'))
        size=np.array(im.size)
    with Image.open(folder/'eye-detail.png') as im:
        ratio=im.width/size[0],im.height/size[1]
        rect=np.rint(np.array(cell)*np.tile(ratio,2)).astype(int)
        high=np.array(im.crop(tuple(rect)).convert('RGB'))
    dv,weight,report=align(target,high)
    return target,high,dv,weight,report,np.array(info['box'])

def aligned(fit,key,side,resolution=2):
    target,high,dv,weight,report,box=tile(fit.d/'performance',key+side)
    size=target.shape[1]*resolution,target.shape[0]*resolution
    y,x=np.mgrid[:size[1],:size[0]].astype('f')
    flow=cv2.resize(dv,size,interpolation=cv2.INTER_CUBIC)
    uv=(np.dstack((x,y))+.5)/resolution+flow
    uv*=np.array(high.shape[:2][::-1])/target.shape[:2][::-1]
    result=sample(high,uv-.5,cv2.INTER_CUBIC)
    return result,cv2.resize(weight,size,interpolation=cv2.INTER_LINEAR),report,box

def source_coords(fit,key,xy):
    M=np.asarray(fit.studies[key]['matrix'])
    return (xy-M[2])@np.linalg.inv(M[:2])

def lookup(image,box,pixels):
    ratio=np.array(image.shape[:2][::-1])/(box[2:]-box[:2])
    return sample(image,(pixels+.5-box[:2])*ratio-.5,cv2.INTER_CUBIC)


def lashes(fit,side,upper,image,valid,box):
    """Measure discontinuous dark filaments outside the wet rim.

    A bank of converging line samples, in model millimetres, estimates
    locally dominant lift, sweep and grouping. A root remains a vertex
    of the animated skin. Highlights on the globe never vote.
    """
    from scipy.signal import find_peaks
    sign=1 if side=='Left' else -1
    curve=fit.eyeTraces['neutral',side][0][int(not upper)]
    iris=fit.cfg.get('pupilSpanMm',62.5)*.5
    L=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY).astype('f')
    soft=cv2.GaussianBlur(L,(0,0),1.2)
    dark=cv2.morphologyEx(soft,cv2.MORPH_CLOSE,np.ones((1,21),'B'))-soft
    band=np.minimum(1.,np.maximum(0.,(dark-3.5)/28.))
    band*=ramp(197.,89.,soft)*valid
    x=np.arange(-10.,12.51,.074)
    offset=np.linspace(-.71,1.22,25)[None,:,None]
    direction=offset+(x[:,None,None]+4.3)*(.051 if upper else .039)
    height=np.arange(.38,4.91 if upper else 3.02,.089)
    h=height[None,None,:]
    u=x[:,None,None]+direction*h
    w=(1. if upper else -1.)
    v=np.interp(x,X,curve)[:,None,None]+h*w
    outside=(v-np.interp(u,X,curve))*w
    xy=np.stack(np.broadcast_arrays(sign*(u+iris),v),-1)
    strength=lookup(band,box,source_coords(fit,'neutral',xy))
    strength*=ramp(.38,.79,outside)
    energy=gaussian_filter1d(strength,1.4,axis=2)
    score=np.mean(energy[:,:,height<(3.27 if upper else 1.98)],axis=2)
    score+=.28*np.mean(energy,2)
    score*=1.-.33*offset[0,:,0]**2
    best=score.argmax(1)
    i=np.arange(len(x))
    signal=gaussian_filter1d(score[i,best],.66)
    cutoff=np.maximum(.064,np.percentile(signal,67)*.814)
    peaks=find_peaks(signal,distance=6 if upper else 8,height=cutoff,prominence=.023)[0]
    rays=energy[peaks,best[peaks]]
    centre=direction[peaks,best[peaks],0]
    length=np.max(np.where(rays>.21,height,.2),axis=1)
    return dict(centers=x[peaks],direction=centre,lift=length,
                signal=signal[peaks],contrast=float(np.quantile(signal,.9)))

def native_fan(fit,side):
    """Measure exposed shafts directly when the paired macro is missing.

    Interpolation here normalises the physical width of the line filters.
    No synthetic detail or new image enters the skin atlas.
    """
    neutral=fit.studies.get('neutral')
    if not neutral or ('neutral',side) not in fit.eyeTraces:return {}
    M=np.asarray(neutral['matrix'])
    pitch=1./max(1.e-6,np.linalg.norm(M[0]))
    if not 5.2<pitch<48.:return {}
    c=fit.cfg.get('pupilSpanMm',62.5)*(.5 if side=='Left' else -.5)
    xy=source_coords(fit,'neutral',np.array([[c-23.,14.],[c+23.,-14.]]))
    (x,y),(a,b)=np.rint(xy).astype(int)
    src=read(fit.d/neutral['source'])
    if min(x,y)<0 or a>src.shape[1] or b>src.shape[0] or a-x<160 or b-y<96:return {}
    size=tuple(np.rint(np.array([a-x,b-y])*15.5/pitch).astype(int))
    rgb=cv2.resize(src[y:b,x:a],size,interpolation=cv2.INTER_CUBIC)
    mask=np.ones(rgb.shape[:2],'f')
    rows={}
    for upper in (True,False):
        desc=lashes(fit,side,upper,rgb,mask,np.array([x,y,a,b]))
        if len(desc['centers'])<5 or np.ptp(desc['centers'])<6.7:continue
        if desc['contrast']<.18 or np.median(desc['lift'])<.46:continue
        desc['source']='neutral'
        rows[upper]=desc
    return rows


def shafts(fit,side):
    if not hasattr(fit,'eyeTraces'):return {}
    if not hasattr(fit,'lash_study'):fit.lash_study={}
    if side not in fit.lash_study:
        if not available(fit):
            fit.lash_study[side]=native_fan(fit,side)
            return fit.lash_study[side]
        rgb,weight,summary,box=aligned(fit,'neutral',side)
        fit.lash_study[side]={upper:lashes(fit,side,upper,rgb,weight,box) for upper in (True,False)}
    return fit.lash_study[side]


def group(descriptor,roots,center,upper,sign,size,lift,sweep,grouping,width):
    """Comb the tapered strips toward measured clusters, retaining root spread."""
    if not descriptor or len(descriptor['centers'])<3:return
    loc=(roots[:,0]-center[0])*100*sign
    distance=descriptor['centers'][None,:]-loc[:,None]
    index=abs(distance).argmin(1)
    dx=distance[np.arange(len(loc)),index]
    response=ramp(.15 if upper else .24,.61,descriptor['contrast'])
    quality=ramp(.16,.66,descriptor['signal'][index])
    weight=response*quality*ramp(1.34,.26,abs(dx))
    tight=ramp(.68,.162,abs(dx))*response
    h=descriptor['lift'][index]
    angle=descriptor['direction'][index]
    mm=np.maximum(2.4,size*100)
    # Fine short vellus fibres between the larger observed shafts. A
    # compact group leaves adjacent tips angled toward a shared direction.
    a=.132 if upper else .069
    maximum=.742 if upper else .855
    target=np.clip(a+h*(1.04 if upper else .67)/mm,.22,maximum)
    strength=.39+.33*tight
    lift+=weight*strength*(target-lift)
    lift*=.68+.17*weight+.137*tight+.139*(1.-response)
    goal=sign*(angle*h/mm)
    sweep+=(goal-sweep)*(.69*weight)
    grouping+=sign*.0077*dx*weight
    width*=((.618 if upper else .726)+.368*tight+.195*weight+.37*(1.-response))[:,None]


# The six moving patches share a fixed rest UV address on the master.
# The separate rows store relaxed, contracted and closed tissue.
SIZE=(1024,864)
SPAN=np.float32([.195,.214])
START=np.float32([.305,.359])
STATES=('neutral','full','blink')


def material_patch(fit,mesh,key,side,uv,tri,vi,skin,closed):
    from raster import raster,interp
    from articulation import pose_weights
    from base import normals,unit
    from closure import lash_edge
    sign=1 if side=='Left' else -1
    size=np.array(SIZE)
    start=START+np.float32([.195 if sign>0 else 0.,0.])
    # Subdivision vertices, evaluated in the real expression pose before
    # camera projection. Use the same triangle index for all three rows.
    w=pose_weights()[key]
    v=mesh.v+sum(d*w[k] for k,d in mesh.shapes.items() if w.get(k))
    p=(v[vi]-[0,fit.eye_y,fit.eye_z])*100.
    n=normals(v,mesh.f)[vi]
    uvp=(uv-start)/SPAN*size-.5
    t=tri[(uvp[tri].max(1)>0).all(1)&(uvp[tri].min(1)<size).all(1)]
    hit,b,_=raster(np.c_[uvp,np.ones(len(uvp))],t,*SIZE)
    y,x=np.where(hit>=0)
    idx=hit[y,x];bar=b[y,x]
    pts=interp(p,t,idx,bar)
    unit_n=unit(interp(n,t,idx,bar))
    photo,conf,report,box=aligned(fit,key,side)
    xy=source_coords(fit,key,pts[:,:2])
    proj=source_coords(fit,key,p[:,:2])
    crop_size=photo.shape[1],photo.shape[0]
    ratio=np.array(crop_size)/(box[2:]-box[:2])
    gaze=(proj+.5-box[:2])*ratio-.5
    _,_,z=raster(np.c_[gaze,p[:,2]],tri,*crop_size)
    ij=(xy+.5-box[:2])*ratio-.5
    valid=sample(conf,ij)
    valid*=ramp(.14,.66,unit_n[:,2])*ramp(1.05,.26,sample(z,ij)-pts[:,2])
    valid*=ramp(4.,38.,np.min(np.minimum(ij,np.asarray(crop_size)-ij),1))
    u,vv=pts[:,0]*sign-fit.cfg.get('pupilSpanMm',62.5)*.5,pts[:,1]
    temple=ramp(27.,17.,abs(u))
    if key=='blink':
        # The lashes are separate ribbons. Keep their source pixels off
        # the moving skin, even if the portrait contains a full cast shadow.
        from oral_capture import reference
        span=np.linspace(-15.,16.,128)+fit.cfg.get('pupilSpanMm',62.5)*.5
        line,_=lash_edge(fit.studies[key],read(reference(fit.d,key)),span,sign)
        d=vv-np.interp(pts[:,0]*sign,span,line)
        safe=np.maximum(ramp(.47,1.52,d),ramp(-3.2,-4.58,d))
    else:
        arcs=fit.eyeTraces[key,side][0]
        top,bot=(np.interp(u,X,q) for q in arcs)
        # Keep a generous exclusion band around the wet edge. In the lid
        # bed a directional closing removes individual photographed shafts.
        d=vv-.5*(top+bot)
        safe=np.maximum(ramp(.66,1.68,vv-top),ramp(.61,1.53,bot-vv))
    safe=1.-ramp(16.,10.6,abs(u))*(1.-safe)
    valid*=temple*safe*ramp(-15.9,-11.6,vv)*ramp(23.1,18.3,vv)
    # A spot in the posed photograph already travels on the albedo.
    # Exclude it and its UV attachment from detail and slope extraction.
    from orbital_landmarks import pigment
    rest=(interp(mesh.v[vi],t,idx,bar)-[0,fit.eye_y,fit.eye_z])*100.
    valid*=1.-np.maximum(pigment(fit,'neutral',rest),pigment(fit,key,pts))
    val=cv2.cvtColor(photo,cv2.COLOR_RGB2GRAY).astype('f')
    soft=cv2.morphologyEx(val,cv2.MORPH_CLOSE,np.ones((1,15),'B'))
    smooth=val+.87*np.maximum(0.,soft-val-5.)
    rgb=sample(skin,(start+(np.c_[x,y]+.5)*SPAN/size)*skin.shape[:2][::-1]-.5)
    if key=='blink':
        shut=sample(closed,(start+(np.c_[x,y]+.5)*SPAN/size)*closed.shape[:2][::-1]-.5)
        rgb=rgb+np.clip(shut[:,3:]/153.,0.,1.)*(shut[:,:3].astype('f')-rgb)
    baseline=rgb@np.float32([.213,.715,.072])
    bed=ramp(15.,9.,abs(u))*ramp(7.5,4.7,abs(d)) if key!='blink' else np.zeros(len(u))
    raw=sample(val,ij,cv2.INTER_CUBIC)
    fresh=raw+bed*(sample(smooth,ij,cv2.INTER_CUBIC)-raw)
    # Reject highlight cores. Recover a band of microrelief in camera
    # space while estimating orientation only after UV resampling.
    pitch=np.mean(ratio)*fit.scale*.01
    from bake import blur
    def band(s):
        raw=sample(blur(val,s*pitch),ij)
        sm=sample(blur(smooth,s*pitch),ij)
        return raw+bed*(sm-raw)
    a=band(.158);b=band(.785)
    large=band(2.26)
    brow=ramp(6.7,11.8,vv)*ramp(22.,16.8,vv)
    high=np.clip(fresh-a,-38.,32.+35.*brow)
    mid=np.clip(a-b,-33.,23.+12.*brow)
    signed=np.clip(b-large,-31.,22.)
    # Subtract the detail already in the neutral (or closed) plate at
    # this scale. This preserves existing broad colour and avoids halos
    # where a crease turns or slides between expression extremes.
    def field(values):
        im=np.zeros(SIZE[::-1],'f')
        im[y,x]=values
        return im
    clean=field(baseline)
    real=field(np.ones(len(y)))
    def diff(s):
        low=blur(clean,s)/np.maximum(.05,blur(real,s))
        return baseline-low[y,x]
    a0=diff(12.4);b0=diff(31.)
    # Macro plates add samples, but can exaggerate fine contrast around
    # a smooth eye. Estimate local energy with the measured camera's
    # sub-mm band. Use the extra resolution for structure, not extra gain.
    reference=read(fit.d/fit.studies[key]['source'])
    native=(cv2.cvtColor(reference,cv2.COLOR_RGB2GRAY)).astype('f')
    px=1./np.linalg.norm(fit.studies[key]['matrix'][0])
    band0=blur(native,.074*px)-blur(native,.56*px)
    measured=sample(band0,xy)
    def energy(values):
        return blur(field(np.minimum(values**2,720.)*valid),34.)[y,x]
    detail=high+.77*mid
    target=energy(measured)
    ratio=np.sqrt((target+2.)/(energy(detail)+2.))
    amplitude=np.clip(ratio*1.07,.42,1.08)
    amplitude+=brow*(1.17-amplitude)*.8
    amount=1.15 if key=='neutral' else .98
    delta=(1.03*high+.96*mid)*amplitude-amount*a0+.21*(signed-(b0-a0))
    ratio=np.clip((baseline+10.)/np.maximum(b+10.,32.),.79,1.21)
    change=np.clip(delta*ratio,-44.,46.)
    h=field((high+.45*mid)*amplitude)
    out=np.full((*SIZE[::-1],3),128,'B')
    gate=valid*np.clip(.858+.18*brow-.16*bed,0.,1.)
    out[y,x,0]=np.clip(128.+2.45*change*gate,1,254)
    for k in (0,1):
        g=cv2.Sobel(h,cv2.CV_32F,1-k,k,ksize=3)[y,x]/8.
        out[y,x,k+1]=np.clip(128.-3.2*np.clip(g,-23.,23.)*gate,1,254)
    report.update(activeTexels=int((valid>.5).sum()),liftPx=float(abs(change*gate).mean()))
    return out,report


def atlas(fit,mesh,folder):
    if not available(fit) or not hasattr(fit,'eyeTraces'):return
    skin=read(folder/'skin.jpg')
    closed=np.asarray(Image.open(folder/'blink.png').convert('RGBA'))
    _,uv,_,_,_,tri,vi=mesh.frame()
    uv=uv*np.float32([1,-1])+[0.,1.]
    report={};rows=[]
    for key in STATES:
        row=[]
        for side in ('Right','Left'):
            patch,report[key+side]=material_patch(fit,mesh,key,side,uv,tri,vi,skin,closed)
            row.append(patch)
        rows.append(np.hstack(row))
    output=folder/'orbital.png'
    Image.fromarray(np.vstack(rows)).save(output,compress_level=2)
    for side in ('Right','Left'):
        report[side+'Lashes']={str(k):v for k,v in shafts(fit,side).items()}
    (fit.cache/'eye-study.json').write_text(json.dumps(report,indent=2,default=lambda a:a.tolist()))
    return dict(file=output.name,uvStart=START.tolist(),span=SPAN.tolist(),
                states=list(STATES),rows=3,columns=2)

