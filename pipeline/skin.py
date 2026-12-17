"""Surface fusion on a fixed UV chart. All component bakes share the same rest mesh.

Use the frontal capture for animation-critical features, angular samples for the
auricle and chart boundaries and the full UV pass for high-frequency skin detail.
"""
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
from bake import pad,blur
from base import unit,ramp,ROOT
from raster import read
from skin_relief import use_luminance
import argparse

def write(path,a,valid,quality=97):
    data=pad(a.clip(0,255).astype('B'),valid)
    Image.fromarray(data).save(path,quality=quality,subsampling=0)
    return data

def mix(x,y,a):
    return x+(y-x)*a[:,:,None]

def resized(a,n):
    if a.shape[0]==n:return a
    return cv2.resize(a,(n,n),interpolation=cv2.INTER_AREA if n<a.shape[0] else cv2.INTER_CUBIC)

def mono(path):
    return cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)

def grey(a):
    return cv2.cvtColor(a,cv2.COLOR_RGB2GRAY).astype('f')

def values(src):
    # Fit the color transforms on the same broad patches on each atlas.
    def tones(a):
        return np.median(np.concatenate([a[y-12:y+13,x-13:x+14].reshape(-1,3)
            for x,y in [(309,295),(205,293),(219,214),(277,205),(173,285),(337,285),(255,185),(301,182)]]),0)
    def get(path):return tones(resized(read(src/path),512))
    front=get('frontal/base.jpg')
    uv=get('directUV.png')
    multiview=get('projection.jpg')
    print(src.parent.name, 'tone',front,uv,multiview,flush=True)
    return front,front/uv,front/multiview

def angular(src,name,confidence,mid,ratio,growth=None):
    p=read(src/('projection'+name+'.jpg')).astype('f')
    p*=ratio
    # In inaccessible areas (e.g. low under the chin) use the local
    # material estimate. Suppress near-white capture background and cotton.
    usable=confidence[:,:,1]
    strength=ramp(.1,.45,usable)
    guide=ramp(6,24,p[:,:,0]-p[:,:,2])*ramp(19,81,p[:,:,0])
    if growth is not None:growth.allow(guide,strength)
    coverage=blur(guide*(.6+.4*strength),3)
    guide=np.minimum(guide,coverage)
    lum=grey(p)
    low=blur(lum,57)
    shade=(.864+.136*confidence[:,:,2])
    if name:
        shade=.93+.07*confidence[:,:,2]
    base=shade[:,:,None]*mid
    p*=np.clip((grey(base)/np.maximum(low,12))**.35,.90,1.14)[:,:,None]
    p=mix(base,p,guide*(.52+.48*strength))
    return p

def structure(rgb,n,detail,amount):
    # Cut directional shade from the pore signal, then convert small slopes
    # from stored UV space (V points down) into the same TBN as the GLB.
    lum=grey(rgb)
    fine=lum-blur(lum,2.1)
    for i in [0,1]:
        g=cv2.Sobel(fine,cv2.CV_32F,1-i,i,ksize=3)/8
        n[:,:,i]-=np.clip(g,-11,11)*detail*amount
    return unit(n),fine

def remove_glare(skin,face,tone,source=None):
    """Reconstruct diffuse chroma where a broad highlight survived delighting.

    Compare material colour with nearby non-highlighted skin in the neutral
    chart, preserving high spatial frequencies and rejecting lips and brows.
    This is an estimate, since there is no cross-polarised plate.
    """
    size=len(skin)
    window=slice(round(.21*size),round(.79*size))
    s=skin[window,window]
    aa=np.arange(size,dtype='f')[window]/size
    x=abs(aa[None,:]-.5)
    y=aa[:,None]
    def region(cx,cy,rx,ry):
        return ramp(1.23,.67,np.sqrt(((x-cx)/rx)**2+((y-cy)/ry)**2))
    cheeks=region(.105,.572,.119,.074)
    nose=region(0,.556,.046,.061)
    forehead=region(0,.36,.175,.064)
    chin=region(0,.74,.075,.035)
    allowed=np.maximum.reduce([cheeks,nose,forehead,chin])
    allowed*=1.-region(.088,.491,.076,.044)
    allowed*=1.-region(.039,.607,.022,.021)
    allowed*=ramp(.44,.94,face[window,window])
    light=blur(grey(s),13.)
    chroma=(s[:,:,0]-s[:,:,2])/np.maximum(47,grey(s))
    reference=np.clip((tone[0]-tone[2])/np.dot(tone,[.299,.587,.114]),.27,.64)
    # A sustained relative loss of chroma identifies the reflected source
    # on the malar plane even when the broad lighting fit flattened luminance.
    hot=ramp(1.02,.68,blur(chroma,8.)/reference)
    hot=np.maximum(hot,ramp(159.,190.,light))
    hot*=ramp(91.,126.,light)*allowed
    keep=ramp(77.,137.,light)*ramp(.64,.99,blur(chroma,13.)/reference)
    keep*=ramp(.71,.95,face[window,window])
    keep*=ramp(177,151,light)
    ref=(blur(s*keep[:,:,None],101)+tone*.054)/(blur(keep,101)+.054)[:,:,None]
    # Preserve the high band and local pigment changes such as Ivar's scar.
    delta=np.clip(ref-blur(s,21.),-30.,16.)
    s+=delta*(.90*hot[:,:,None])
    # The small, almost neutral reflection at the tip of the nose has a
    # narrower footprint than the broad facial fill. Recover colour from a
    # local ring on the same nasal plane while preserving pores.
    small=blur(s,4.)
    grain=s-small
    tip=region(0,.578,.024,.021)*ramp(106.,145.,grey(small))
    saturation=(small[:,:,0]-small[:,:,2])/np.maximum(50.,grey(small))
    hot_tip=tip*ramp(.918,.53,saturation/reference)
    hot_tip=blur(cv2.dilate(hot_tip,np.ones((25,25),'B')),6)
    surrounded=tip*(1.-hot_tip)*ramp(.68,.963,saturation/reference)
    tip_rgb=(blur(s*surrounded[:,:,None],32)+tone*.05)/(blur(surrounded,32)+.05)[:,:,None]
    s+=(tip_rgb+grain-s)*hot_tip[:,:,None]
    fine=grey(s)-blur(grey(s),3.7)
    s+=np.clip(fine,-9.,6.)[:,:,None]*(.17*allowed[:,:,None])
    if source is not None:
        # Achromatic highlights desaturate a camera plate additively. A
        # scalar exposure correction alone can turn the lit cheek grey.
        # Estimate only the lost broad chroma, never mirror fine markings.
        soft=blur(s,38.*size/3072.)
        mate=soft[:,::-1]
        chroma=(soft+12.)/(soft[:,:,1:2]+12.)
        expected=(chroma[:,::-1]-chroma)*(soft[:,:,1:2]+12.)
        angular=read(source/'projection.jpg')[window,window].astype('f')
        other=blur(angular,41.*size/3072.)
        ratio=(other+12.)/(other[:,:,1:2]+12.)
        # If both the neutral and multi-angle plate agree on asymmetry
        # preserve it. This protects freckles, scars and red capillaries.
        bias=(ratio[:,::-1,0]-ratio[:,:,0])*(soft[:,:,1]+12.)
        missing=expected[:,:,0]
        verify=ramp(-1.35,6.65,missing-.67*np.maximum(0.,bias))
        seen=face[window,window]
        zone=np.maximum(cheeks,forehead)*ramp(.10,.65,seen)*ramp(.12,.57,seen[:,::-1])
        zone*=1.-region(.088,.491,.076,.044)
        zone*=1.-region(.039,.607,.026,.023)
        zone*=ramp(.023,.055,x)*ramp(69.,117.,grey(soft))
        zone*=ramp(.7,5.,missing)*ramp(12.,-7.,soft[:,:,0]-mate[:,:,0])
        force=zone*(.31+.69*verify)
        s[:,:,0]+=force*.97*np.clip(missing,0.,18.)
        s[:,:,2]+=force*.39*np.clip(expected[:,:,2],-9.,2.)
    return skin

def native_tone(src,front):
    if not (src.parent/'retexture.glb').is_file():return
    if not (src/'retexture-confidence.png').is_file():return
    t=resized(read(src/'retexture.jpg'),512)
    median=np.median(np.concatenate([t[y-12:y+13,x-13:x+14].reshape(-1,3)
              for x,y in [(309,295),(205,293),(219,214),(277,205),(173,285),(337,285),(255,185),(301,182)]]),0)
    return (front/np.maximum(median,2.)).astype('f')

def native_mix(src,base,ratio,key='',exclude=None,gate=None):
    """Fuse the detailed four-camera scan only where direct rays agree.

    Keep high frequencies at native contrast and remove broad offsets from
    the retexture. Never copy a projected silhouette across a jaw or lip.
    """
    if ratio is None:return base
    source=read(src/('retexture'+key+'.jpg')).astype('f')*ratio
    weight=mono(src/('native'+key+'.png')).astype('f')/255
    valid=mono(src/('retexture'+key+'-confidence.png')).astype('f')/255
    width=5.1 if key else 8.5
    support=weight*ramp(.04,.77,blur(valid,width))
    support*=ramp(.01,.29,valid)
    if exclude is not None:support*=1.-exclude
    if gate is not None:
        support*=gate
    elif key=='-neck':
        from throat_detail import native_gate
        support*=native_gate(base,source)
    # The same gain on both charts preserves continuity across their seam.
    local=grey(source)
    subtle=np.clip(local-blur(local,3.8),-17,17)
    source+=subtle[:,:,None]*.38
    return mix(base,source,support)

def beard_detail(src,skin,amount):
    """Keep the original grey bristles at the lower resolution of the game UV.

    The three captures agree on the large folds. Cross-dissolving them also
    erases the light filaments. Reconstruct only the band below a few texels
    from the registered frontal and angular photos and let the tangent map
    describe their relief. There is no random speckle or painted direction.
    """
    if not amount:return skin
    guide=read(src/'whiskers.png').astype('f')/255
    zone,frontal,upper=guide.transpose(2,0,1)
    if zone.max()<.1:return skin
    rr,cc=np.where(zone>0)
    roi=np.s_[max(int(rr.min())-40,0):int(rr.max())+40,max(int(cc.min())-40,0):int(cc.max())+40]
    zone=zone[roi]*np.clip(amount,0,1.3)
    front=frontal[roi]
    skin_roi=skin[roi]
    angular=read(src/'projection.jpg')[roi].astype('f')
    face=read(src/'frontal/base.jpg')[roi].astype('f')
    def band(im):
        mono=grey(im)
        return mono-blur(mono,2.38)
    # Equal power crossfade preserves contrast under the zygomatic arch.
    a,b=band(angular),band(face)
    detail=(a*(1-front)+b*front)/np.sqrt((1-front)**2+front**2)
    orig=band(skin_roi)
    grain=(1.03*detail+.37*orig).clip(-37,52)
    bright=(np.maximum(grain,0)*1.47).clip(0,73)
    dark=np.minimum(grain,0)
    colour=skin_roi-orig[:,:,None]
    # Retain the warm flush behind the cool fibres without transferring
    # the entire source lighting gradient to the jaws.
    coarse=blur(angular,12.)
    warm=(coarse-coarse[:,:,[0]]*[1.,.75,.65]).clip(-18,20)
    colour=colour*[.934,.93,.933]+warm*.21+[.7,1.,1.4]
    colour+=.9*dark[:,:,None]+bright[:,:,None]*[.944,1.09,1.19]
    skin_roi+=zone[:,:,None]*(colour-skin_roi)
    return skin

def composite(d,fit=None,mesh=None):
    src=d/'scan'
    maps=d/'maps';maps.mkdir(exist_ok=True)
    tone,uvshift,gain=values(src)
    tone=tone.astype('f')
    if fit is None:
        from skincam import prep,conform
        fit=conform(d.name)
        mesh=prep(fit)[0]
    conf=read(src/'confidence.png').astype('f')/255
    valid=mono(src/'valid.png')>127
    n=len(valid)
    from beard_material import measure
    growth=measure(fit,mesh,n) if fit.identity else None
    skin=angular(src,'',conf,tone,gain,growth)
    fresh=read(src/'frontal/base.jpg').astype('f')
    face,guided,head=(read(src/'zones.png').astype('f')/255).transpose(2,0,1)
    free,seen,high=conf.transpose(2,0,1)
    edge=cv2.distanceTransform(valid.astype('B'),cv2.DIST_L2,5)
    uv=resized(read(src/'directUV.png'),n).astype('f')
    # Never borrow painted-in cavities, marginal background or a displaced
    # ear from the direct pass. The confidence field is continuous in 3D.
    safe=cv2.distanceTransform(((uv[:,:,0]>55)&valid).astype('B'),cv2.DIST_L2,5)
    gate=ramp(8,83,safe)*ramp(1,92,edge)
    rows,cols=np.ogrid[:n,:n]
    x=np.abs((cols+.5)/n-.5)
    y=(rows+.5)/n
    ears=np.sqrt(((x-.289)/.077)**2+((y-.551)/.142)**2)
    protected=ramp(.92,1.25,ears).astype('f')
    portal=(ramp(.085,.18,x)+ramp(.391,.292,y)+ramp(.727,.825,y)).clip(0,1).astype('f')
    # Blend the direct atlas only toward the turning planes of the skull.
    support=np.maximum(guided*.89,.84*portal)*gate*protected*free
    support=np.maximum(support,.86*ramp(1.13,1.37,ears).astype('f')*portal*gate*free)
    vault=mono(src/'vault.png').astype('f')/255 if (src/'vault.png').is_file() else None
    if vault is not None:support*=1.-vault
    # Spatially varying low-frequency color matching with an unconstrained
    # high band. Keep the texture's stubble, freckles and blood vessels.
    uv*=uvshift
    broad=blur(uv,46)
    profile=blur(skin,44)
    corrected=uv+np.clip(profile-broad,-31,31)*.49
    mid=grey(corrected)
    corrected+=np.clip(mid-blur(mid,3),-10,10)[:,:,None]*.32
    skin=mix(skin,corrected,support)
    del corrected,uv,broad,profile
    face=face*free
    skin=mix(skin,fresh,face)
    del fresh
    # Sample the same physical surface on either side of the UV seam.
    band=np.asarray(Image.open(src/'boundary.png'))
    lock=1-band[:,:,3].astype('f')/255
    skin=mix(band[:,:,:3].astype('f'),skin,lock)
    ratio=native_tone(src,tone)
    neck=read(src/'boundary-neck.png').astype('f')
    neck_gate=head_gate=None
    if fit.identity and ratio is not None:
        from skincam import prep
        from throat_detail import native_gate,continue_gate
        native=read(src/'retexture-neck.jpg').astype('f')*ratio
        neck_gate=native_gate(neck,native)
        # UV samples on the cut also see the adjacent padding.
        head_gate=continue_gate(*prep(fit),pad(neck_gate,np.any(neck>0,axis=2)),n)
        del native
    skin=native_mix(src,skin,ratio,exclude=vault,gate=head_gate)
    del head_gate
    skin=remove_glare(skin,face,tone,src)
    from follicles import support as fibre_support
    from labial import capture,apply
    skin=beard_detail(src,skin,fibre_support(fit))
    micro=None
    if fit.identity:
        from complexion import restore
        micro=restore(fit,mesh,skin,valid)
    layer=capture(fit,mesh,n)
    apply(layer,skin,'albedo')
    import alar
    ala=alar.capture(fit,mesh,n,ratio,tone)
    alar.apply(ala,skin,'albedo')
    import periocular
    eye=periocular.capture(fit,mesh,n)
    periocular.apply(eye,skin,'albedo')
    if fit.identity:
        import chromatic
        chromatic.restore(fit.d,skin)
        from filament_detail import preserve
        preserve(fit,skin,valid)
    # The frontal bake has a landmark-constrained tangent frame. The
    # peripheral cameras contribute the remaining microscopic relief.
    normal=read(src/'normal.jpg').astype('f')/127.5-1
    front_n=read(src/'frontal/normal.jpg').astype('f')/127.5-1
    normal[:,:,:2]*=(.21+.75*ramp(.002,.58,seen))[:,:,None]
    normal=mix(normal,front_n,face)
    normal[:,:,:2]*=lock[:,:,None]
    alar.apply(ala,normal,'normal')
    relief=1.-.79*face
    if micro is not None:
        relief+=.162*face*micro
    if use_luminance(fit.cfg):
        normal,detail=structure(skin,normal,.014,relief)
    else:
        # Hold roughness fixed when removing only the diffuse-to-normal path.
        normal=unit(normal)
        lum=grey(skin)
        detail=lum-blur(lum,2.1)
    apply(layer,normal,'normal')
    periocular.apply(eye,normal,'normal')
    del front_n
    orm=resized(read(src/'frontal/orm.png'),n)
    orm[:,:,0]=((1-face)*255+orm[:,:,0]*face).clip(1,255)
    side=154.-np.clip(detail*1.65,-18,18)
    orm[:,:,1]=(side*(1-face)+orm[:,:,1]*face).clip(102,192)
    orm[:,:,2]=0
    apply(layer,orm,'orm')
    alar.apply(ala,orm,'orm')
    periocular.apply(eye,orm,'orm')
    if fit.identity:
        import reflectance
        # A legacy, textured Tripo guide can have directionally stretched
        # detail at the pole. New captures use an untextured guide.
        if (src/'target-crown.jpg').is_file() and not (src/'clay-crown.jpg').is_file():
            from scalp import restore as restore_vault
            restore_vault(src,skin,normal)
        normal=unit(normal)
        reflectance.apply(fit,mesh,skin,normal,orm)
        from socket_material import balance
        directions=angular(src,'',conf,tone,gain,growth)
        balance(fit,mesh,skin,normal,orm,directions,conf)
        periocular.inner_lid(eye,skin,normal,orm)
        from lash_strip import clean_lids
        clean_lids(fit,mesh,skin,normal)
        alar.vestibule(ala,skin,normal)
        from perioral_light import apply as balance_lips
        balance_lips(fit,mesh,skin)
        # A stretched edge can appear in both the front and direct UV
        # guide. Verify broad colour against the registered angular bake.
        from temple_patch import stabilise
        p,uv,ns,_,_,tri,_=mesh.frame()
        points=(p-[0.,fit.eye_y,fit.eye_z])*100.
        bands=src/'angular-bands.png'
        stabilise(skin,directions,conf,points,ns,uv,tri,
                  read(bands) if bands.is_file() else None,normal,orm)
        del directions
        from scalp import roots
        roots(fit,mesh,skin)
        from pinna_material import apply as pinna_material
        pinna_material(fit,mesh,skin,normal,orm)
        if growth is not None:
            fit.growth_material=growth.transfer(skin,orm,src)
            orm=growth.pack(orm)
    else:
        normal=unit(normal)
    write(maps/'normal.jpg',normal*127.5+127.5,valid)
    del normal
    out=write(maps/'skin.jpg',skin,valid)
    density=mono(src/'roots-weight.png').astype('f')/255
    under=read(src/'roots.png')
    base=skin*(1-density[:,:,None])+under
    write(maps/'base.jpg',base,valid)
    del base,density,under
    Image.fromarray(resized(pad(orm,valid),1536)).save(maps/'orm.png',compress_level=3)
    del orm,detail,out,skin,conf
    valid=mono(src/'valid-neck.png')>127
    neck=native_mix(src,neck,ratio,'-neck',gate=neck_gate)
    if fit.identity:
        from skincam import prep
        from throat_detail import detail as throat
        neck,normal=throat(fit,mesh,prep(fit)[1],neck)
    else:
        normal=np.zeros_like(neck,dtype='f')
        normal[:,:,2]=1
    neck=write(maps/'neck.jpg',neck,valid)
    normal,detail=structure(neck,normal,.015 if fit.identity else .012,1.)
    write(maps/'neck-n.jpg',normal*127.5+127.5,valid,96)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('names',nargs='+')
    o=a.parse_args()
    for c in o.names:composite(ROOT/'sources'/c)
