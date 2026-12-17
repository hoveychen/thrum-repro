"""Measure the six exposed anterior crowns in the subject's optional macro still.
All coordinates below are model millimetres. They describe the character, not
an anatomical measurement of a person. The side and rear crowns use a prior.
"""
from pathlib import Path
import numpy as np
from PIL import Image
import cv2,json
from scipy.ndimage import gaussian_filter1d
from base import ramp,unit

def component(mask):
    count,l,stats,_=cv2.connectedComponentsWithStats(mask.astype('uint8'))
    if count<=1:raise ValueError('No dental region detected')
    return (l==(np.argmax(stats[1:,4])+1)).astype('uint8')

def extend(rgb,mask):
    # Nearest enamel texel outside the mask for rim UVs, no gum colour bleeding.
    _,idx=cv2.distanceTransformWithLabels((1-mask).astype('uint8'),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    table=np.zeros((idx.max()+1,3),'f')
    table[idx[mask>0]]=rgb[mask>0]
    return table[idx]

def pull_outline(mask,n=128):
    # Radial silhouette of a single crown. Samples run counter-clockwise.
    y,x=np.where(mask)
    a,b,c,d=x.min(),y.min(),x.max(),y.max()
    w=c-a;h=d-b
    center=np.array([(a+c)*.5,(b+d)*.5])
    angles=np.arange(n)*np.pi*2/n
    axis=np.stack([np.cos(angles),np.sin(angles)],axis=1)
    uv=center+axis[None,:,:]*np.linspace(0,.82,297)[:,None,None]*[w,-h]
    vals=cv2.remap(mask,uv.astype('f'),None,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
    r=np.argmax(vals==0,axis=0)*(.82/296)
    if r.min()<.12:raise ValueError('Check crown silhouette in mouth-mask.png')
    silhouette=axis*gaussian_filter1d(r,1.22,mode='wrap')[:,None]
    silhouette-=.5*(silhouette.max(0)+silhouette.min(0))
    return silhouette/np.ptp(silhouette,0),[int(k) for k in (a,b,c,d)]

def measure(fit):
    d=fit.d
    path=d/'mouth-study.png'
    if not (path.exists() and (d/'mouth-mask.png').exists()):return {}
    image=np.array(Image.open(path).convert('RGB'))
    mask=np.array(Image.open(d/'mouth-mask.png').convert('RGB'))
    if image.shape!=mask.shape:raise ValueError('Dental study and labels must match pixel dimensions')
    labels=(mask>128)@np.array([1,2,4],'B')
    label={i:cv2.morphologyEx((labels==i).astype('uint8'),cv2.MORPH_OPEN,np.ones((9,9),'uint8')) for i in range(1,8)}
    y,x=np.where(label[1])
    if len(x)<1000:return alternate(fit,{})
    cx=(x.max()+x.min())//2
    # The gap between central incisors is narrower than either crown.
    radius=int(.058*np.ptp(x))
    cx=cx-radius+np.argmin(label[1][:,cx-radius:cx+radius+1].sum(0))
    m=np.arange(mask.shape[1])
    results={}
    for s in [-1,1]:
        for i,k in enumerate([1,2,4]):
            try:
                region=component(label[k]*((m-cx)*s>=0))
                if region.sum()<500:continue
                outline,box=pull_outline(region)
            except ValueError:
                continue
            a,b,c,e=box
            border=np.zeros((e-b+1,c-a+1),'B')
            cut=image[b:e+1,a:c+1].astype('f')
            use=cv2.erode(region,np.ones((11,11),'uint8'))[b:e+1,a:c+1]
            if np.count_nonzero(use)<160:continue
            color=extend(cut,use)
            tone=np.median(cut[use>0],0)
            results[s,i]=dict(profile=outline,box=box,rgb=tone,raw=color,source='mouth-study')
    tips=[v['box'][3] for (_,i),v in results.items() if i==0]
    if not tips:return alternate(fit,{})
    # Normalize scale against the pupil spacing in the underlying source crop.
    scale=image.shape[1]/(fit.cfg.get('pupilSpanMm',62.5)*1.48)
    for (s,i),tooth in results.items():
        a,b,c,e=tooth['box']
        tooth['width']=np.clip((c-a)/scale*[1.016,1.10,1.48][i],*[(7.9,9.55),(5.85,7.85),(6.35,8.35)][i])
        tooth['height']=float(np.clip((e-b)/scale,6.85,11.2))
        tooth['rise']=(float(np.mean(tips))-e)/scale
    return alternate(fit,results)

def alternate(fit,results):
    """Use a second, separately calibrated crop for an unobserved crown.

    A missed region must not be interpreted as a missing tooth. If neither
    photograph provides a reliable contour, keep the procedural crown and
    its same-type dimensions. Never project one view's box into another.
    """
    if len(results)==6:return results
    from occlusal import front_shapes
    fallback=front_shapes(fit)
    shared=[v['width'] for (s,i),v in results.items() if i==0]
    centers=[v['box'] for (s,i,lower),v in fallback.items() if not lower and i==0]
    if not centers:return results
    scale=np.mean([x2-x1 for x1,y1,x2,y2 in centers])/(np.mean(shared) if shared else 8.54)
    tip=np.mean([p[3] for p in centers])
    for (s,i,lower),v in fallback.items():
        if lower or (s,i) in results:continue
        a,b,c,e=v['box']
        width=np.clip((c-a)/scale*[1.,1.10,1.48][i],*[(7.9,9.55),(5.85,7.85),(6.35,8.35)][i])
        results[s,i]=dict(v,width=float(width),height=float(np.clip((e-b)/scale,6.85,11.2)),
                          rise=float(np.clip((tip-e)/scale,-.77,3.8)))
    return results

def atlas(fit,measurements,path,lower_studies=None):
    # 8 columns and 4 rows in upper R, upper L, lower R, lower L order.
    size=256
    y,x=np.mgrid[0:1:256j,0:1:256j].astype('f')
    rng=np.random.default_rng(951)
    wear=fit.cfg['age']
    reference=[t['rgb'] for (s,k),t in measurements.items() if k==0]
    white=np.array([240,229,212]) if not reference else np.mean(reference,0)
    white=(white*.60+np.array([248,241,222])*.40)*[1.055,1.025-.044*wear,.99-.091*wear]
    if fit.identity:
        from character_fit import value
        sample=np.array(value(fit,'teeth.enamelTone',white))
        if reference:
            # The smile and the dental close-up provide two observations
            # of the central enamel. Preserve the subject's hue and value.
            body=.72*np.mean(reference,0)+.28*sample
            white=body*np.array([1.028,1.017,.986])*(1.+.102*ramp(169.,222.,body[1]))
    full=np.zeros((size*4,size*8,3),'uint8')
    for row in range(4):
        s=(-1,1)[row%2]
        lower=row>=2
        for i in range(8):
            sample=(lower_studies or {}).get((s,i,True)) if lower else measurements.get((s,i))
            if sample:
                # Suppress the macro lighting but retain the dentin mottling.
                raw=cv2.resize(sample['raw'],(size,size),interpolation=cv2.INTER_CUBIC)
                smooth=cv2.GaussianBlur(raw,(0,0),12)
                tex=np.clip(raw-smooth,-13,10)*.94
                tex+=np.clip(smooth-sample['rgb'],-41,21)*.78
                central=measurements.get((s,0)) or measurements.get((-s,0))
                rel=sample['rgb']/np.maximum(1.,central['rgb'] if central else white)
                tint=np.clip(.47+.53*rel,.82,1.076)
            else:
                tex=np.zeros((size,size,3),'f')
                tint=np.array([1,.991,.985]) if lower else np.array([.92,.895,.87])
            if i==2:tint=tint*[.997,.97,.91]
            vertical=np.interp(x,np.linspace(0,1,39),rng.normal(0,1.6,39))
            lines=np.sin(x*59+np.sin(4*y))*1.18
            tex+=(vertical+lines+rng.normal(0,.84,x.shape))[:,:,None]
            # Cervical warmth and subtle translucency at the incisal edge.
            tex-=(ramp(.64,.02,y)[:,:,None]*(.67+.55*wear))*[10,18,24]
            tex-=ramp(.84,1,y)[:,:,None]*[12,8,2]
            tex+=(np.exp(-((y-.954)*35)**2))[:,:,None]*[5,7,9]
            tex+=white*tint
            full[row*size:(row+1)*size,i*size:(i+1)*size]=np.clip(tex,0,254)
    Image.fromarray(full).save(path,quality=97,subsampling=0)
    # Keep a much smoother polished surface here than on the gingiva.
    # Only small variations on the captured enamel modulate the wet film.
    luma=cv2.cvtColor(full,cv2.COLOR_RGB2GRAY).astype('f')
    local=cv2.GaussianBlur(luma,(0,0),1.3)-cv2.GaussianBlur(luma,(0,0),7.4)
    texture_normal(local,.00275,path.with_name('enamel-n.jpg'))

def texture_normal(height,scale,file):
    slopes=[-cv2.Sobel(height,cv2.CV_32F,k,1-k)*scale for k in (1,0)]
    n=unit(np.dstack([*slopes,np.ones_like(height)]))
    Image.fromarray((127.5*n+127.5).astype('B')).save(file,quality=98,subsampling=0)

def gum_sample(fit,study,labels):
    """Pool central gingiva on an eroded macro and its parent photograph.

    The label is white. Reject pale enamel, highlights, deep shadow and
    strongly one-sided observations. Never paint the socket of an individual
    tooth from this uncalibrated photograph.
    """
    from observations import points
    from raster import read,sample
    file=fit.d/'stretch.png'
    if not file.is_file() or labels.shape!=study.shape[:2]:return
    p=points(file)
    if p is None:return
    span=np.linalg.norm(p[468]-p[473])
    if span<100.:return
    h,w=labels.shape
    if abs(w/h-16./9.)>.045:return
    # The macro is a 1.48 IPD crop, centred inside the gape.
    from stretch_enamel import crop
    a,b=crop(p)
    mask=cv2.distanceTransform(labels.astype('uint8'),cv2.DIST_L2,5)>w*.00296
    yy,xx=np.where(mask)
    x=(xx+.5)/w-.5
    good=(abs(x)<.082)&(yy<h*.55)
    if good.sum()<max(62,.00038*h*w):return
    xx,yy,x=xx[good],yy[good],x[good]
    q=(np.stack([xx,yy],1)+.5)*((b-a)/[w,h])+a-.5
    photo=read(file)
    if (q<0.).any() or (q>=[photo.shape[1]-1,photo.shape[0]-1]).any():return
    original=sample(photo,q).astype(float)
    macro=study[yy,xx].astype(float)
    good=(abs(original-macro).max(1)<36.)&(original[:,0]-original[:,1]>23.)
    good&=(original[:,0]>79.)&(original[:,0]<237.)&(original[:,1]>32.)
    sides=[]
    for sign in (-1,1):
        on=x*sign>0
        valid=on&good
        if valid.sum()<max(26,.42*on.sum()):return
        sides.append(np.median(original[valid],0))
    if max(abs(sides[0]-sides[1]))>44.:return
    return np.mean(sides,0)


def gingiva(fit,folder):
    """Unroll the visible patch above the crowns into the papillary band."""
    data=fit.cfg.get('dentition',{})
    tone=np.float32(data.get('gum',[.31,.084,.071]))
    rgb=(1.055*np.maximum(tone,.003)**(1/2.4)-.055)*255
    rng=np.random.default_rng(data.get('seed',20)+34)
    rows=384;w=1536
    y,x=np.mgrid[0:2:complex(rows),-.5:.5:complex(w)].astype('f')
    v=1-(y%1.)
    grain=np.zeros_like(x)
    if (fit.d/'mouth-mask.png').exists():
        src=np.asarray(Image.open(fit.d/'mouth-study.png').convert('RGB'))
        mask=np.asarray(Image.open(fit.d/'mouth-mask.png').convert('RGB'))
        field=(mask.min(2)>184).astype('B')
        # Estimate a single diffuse tone for both arches. The dental
        # material adds a small common bias below and softens blue in
        # shadow. Limit a single view to part of the measured difference.
        gum=gum_sample(fit,src,field)
        identity=getattr(fit,'identity',None) or {}
        override=identity.get('regions',{}).get('gums',{}).get('pigment',{}).get('override')
        if gum is not None and override is None:
            expected=(rgb+[7.,5.6,8.5])*[.94,.985,.93]
            rgb+=.83*np.clip(gum-expected,-41.,38.)
            print(fit.d.name,'dental macro gum',gum.round(1).tolist(),'diffuse',rgb.round(1).tolist())
        # Ignore the lip edge and small isolated mask errors.
        field=cv2.erode(field,np.ones((9,9),'B'))
        cols=np.flatnonzero(field.sum(0)>10)
        if len(cols)>55:
            a,b=np.quantile(cols,[.026,.974])
            upper=field[:,cols].argmax(0)
            lower=len(field)-1-field[::-1,cols].argmax(0)
            u=np.clip(x*141/51,-1,1)
            xx=np.interp((b-a)*(.5+u)+a,cols,cols)
            ix=np.searchsorted(cols,xx).clip(0,len(cols)-1)
            yy=lower[ix]+(.083+.829*ramp(.087,.566,v))*(upper[ix]-lower[ix])
            sample=cv2.remap(src,xx.astype('f'),yy.astype('f'),cv2.INTER_CUBIC)
            g=cv2.cvtColor(sample,cv2.COLOR_RGB2GRAY).astype('f')
            grain=(g-cv2.GaussianBlur(g,(0,0),4.6)).clip(-14.,19.)*ramp(.19,.132,abs(x))
    detail=rng.standard_normal(x.shape).astype('f')
    stipple=cv2.GaussianBlur(detail,(0,0),.9)*11.
    pores=cv2.GaussianBlur(detail,(0,0),3.7)*31.
    margin=np.exp(-((v-.208)/.072)**2)
    veins=.5+.5*np.cos(105*x+2.56*v+np.sin(156*x-4*v))
    h=grain*.53+stipple*.82+pores*.46+margin*4
    variation=(h*1.29+veins*6.8+margin*8.)[:,:,None]
    color=rgb[None,None,:]+variation+[7.,5.6,8.5]
    Image.fromarray(color.clip(0,255).astype('B')).save(folder/'gum.jpg',quality=97,subsampling=0)
    texture_normal(h.astype('f'),.0062,folder/'gum-n.jpg')
