"""Restore registered spatial bands that a colour blend would otherwise cancel.

All distances in this file are measured on the unposed surface. The source
image is never sampled by the viewer. Keep broad light and occlusion out of
the residuals, and reject rays at the rim of the eyes, lips and nostrils.
"""
import cv2
import numpy as np
from base import unit,ramp
from raster import read,sample,raster,interp
from bake import blur


def luminance(rgb):
    return cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)


def frontal(fit,mesh,n):
    # The frontal capture has a different sensor scale from scan/face.
    # Rasterise directly to its native pixels, including the occlusion test.
    from jaw_visibility import neutral
    jaw=neutral(fit)
    from portrait_pigment import colour
    rgb=colour(fit).astype('f')
    mask=read(fit.d/'mask.png')
    eye=(mask[:,:,2]>136)&(mask[:,:,0]<130)
    lips=(mask[:,:,1]>140)&(mask[:,:,0]<131)
    allowed=(mask.max(2)>90)&~eye&~lips
    border=cv2.distanceTransform(allowed.astype('B'),cv2.DIST_L2,5)
    brow=(mask[:,:,0]>167)&(mask[:,:,1]>167)&(mask[:,:,2]<102)
    brow=cv2.GaussianBlur(brow.astype('f'),(0,0),fit.scale*.0085)
    L=luminance(rgb)
    px=fit.scale/100
    fine=blur(L,.21*px)
    middle=blur(L,.73*px)
    low=blur(rgb,2.95*px)
    base=luminance(low)
    # Separate the high, low and intermediate bands before any resampling.
    # The response of the two lower bands is kept near unity for large
    # structures, with more gain at the sub-millimetre frequencies.
    layers=np.stack([L-fine,fine-middle,middle-base,base],-1)
    chroma=rgb-low-(L-base)[:,:,None]
    maps=np.zeros((n,n,4),'f')
    tint=np.zeros((n,n,3),'f')
    guide=np.zeros((n,n,6),'f')
    pos,uv,norm,_,_,tri,_=mesh.frame()
    pos,norm=pos.astype('f'),norm.astype('f')
    _,_,z=raster(np.c_[fit.pixels(pos),pos[:,2]],tri,rgb.shape[1],rgb.shape[0])
    faces,b,_=raster(np.c_[uv*[n,-n]+[-.5,n-.5],np.ones(len(uv))],tri,n)
    for start in range(0,n,72):
        r=slice(start,start+72)
        ok=faces[r]>=0
        if not ok.any():continue
        ids,bar=faces[r][ok],b[r][ok]
        p=interp(pos,tri,ids,bar)
        normal=unit(interp(norm,tri,ids,bar))
        pxy=fit.pixels(p).astype('f')
        x=np.abs(p[:,0])
        y=p[:,1]-fit.eye_y
        dz=sample(z,pxy)-p[:,2]
        confidence=ramp(.22,.74,normal[:,2])*ramp(.021,.002,dz)
        confidence*=ramp(.19*px,.99*px,sample(border,pxy))
        jaw_view=jaw.support((p-[0.,fit.eye_y,fit.eye_z])*100.,2.95)
        confidence*=jaw_view
        confidence*=ramp(.67,.474,x)*ramp(-1.27,-1.088,y)*ramp(1.02,.68,y)
        confidence*=ramp(fit.eye_z-.586,fit.eye_z-.18,p[:,2])
        # Do not displace a cavity edge to another material. The lip
        # and alar patches have their own calibrated projections.
        wing=fit.v[7086]
        nose=ramp(.32,.68,x/max(.07,abs(wing[0])))*ramp(.304,.21,x)
        nose*=ramp(.154,.044,abs(p[:,1]-wing[1]))
        oral=ramp(.36,.253,x)*ramp(.182,.094,abs(p[:,1]-fit.v[474,1]))
        confidence*=1.-np.maximum(oral,nose)
        eyezone=ramp(.264,.164,abs(x-.313))*ramp(.201,.08,abs(y))
        eyebrow=ramp(.29,.148,abs(x-.32))*ramp(.114,.042,abs(y-.172))
        arch=sample(brow,pxy)*eyebrow
        vault=ramp(.245,.41,y)*ramp(.82,.584,y)
        # High-frequency contrast near the lateral jaw is most easily
        # lost to minification or blending independent camera samples.
        corner=ramp(.278,.429,x)*ramp(.619,.511,x)
        corner*=ramp(.358,.567,-y)*ramp(.992,.832,-y)
        guide[r][ok]=np.c_[confidence,eyezone,arch,vault,corner,jaw_view]
        maps[r][ok]=sample(layers,pxy,cv2.INTER_CUBIC)
        tint[r][ok]=sample(chroma,pxy,cv2.INTER_CUBIC)
    return maps,tint,guide


def restore(fit,mesh,skin,valid):
    n=len(valid)
    maps,tint,guide=frontal(fit,mesh,n)
    L=luminance(skin)
    scale=n/3072.
    mid=blur(L,7.3*scale)
    base=blur(L,29.*scale)
    a,b,c,y=maps.transpose(2,0,1)
    coverage,orbital,brow,vault,corner,jaw_view=guide.transpose(2,0,1)
    density=read(fit.d/'scan/whiskers.png')[:,:,0].astype('f')/255.
    from follicles import support
    silver=support(fit)
    whisker=ramp(.128,.32,density)*silver
    gain=np.clip((base+5.)/(y+5.),.87,1.14)
    # Suppress the low-band highlight of a studio source. Preserve light
    # hair filaments on a darker ground with an asymmetric soft shoulder.
    # The frontal sensor exaggerates pore contrast on the obliquely lit
    # cheek. Reduce luminance there and preserve pigmented strands.
    pigment=np.maximum(whisker,np.maximum(orbital,brow))
    relief=1.-np.minimum(pigment,1.)
    small=((1.86-.43*relief)*a+(1.21-.15*relief)*b)*gain
    small*=1.-.062*orbital-.09*brow
    small+=np.maximum(small,0.)*(.13*brow+.62*whisker)
    # Recover bright strokes only where a patch contains a measured
    # filament response. Smooth skin keeps its own frequency distribution.
    edge=corner*silver
    strands=ramp(.53,2.4,blur(np.maximum(0.,a-5.),7.1*scale))*edge
    small+=strands*(1.71*a+.61*b+.96*np.maximum(a,0.))
    small=np.clip(small,-62.,58.+29.*np.maximum(whisker,brow)+39.*strands)
    medium=np.clip(c*gain*1.08,-31.,24.)-(mid-base)
    change=small-(L-mid)+.62*medium
    change=np.clip(change,-46.-21.*strands,51.+51.*strands)
    # Use the chromatic component of the local variation without the
    # low-frequency cast of the key. Eye shadows retain a cooler tint.
    delta=change[:,:,None]+.59*np.clip(tint,-14.,14.)
    delta+=orbital[:,:,None]*np.float32([-7.8,-4.8,-2.4])
    # Pigmented eyebrow shafts are markedly darker than the surrounding
    # skin. Avoid grading skin into sparse areas at the tails of the brow.
    shaft=brow*ramp(158.,72.,y)
    delta-=shaft[:,:,None]*np.float32([19.,15.,12.])
    # The frontal fit removes low-order vault shading. Restore variation
    # supported by both sides of the forehead relative to the cheeks.
    atlas=fit.d/'scan'
    va=(vault>.84)&(coverage>.76)
    cheek=(coverage>.88)&(vault<.05)&(orbital<.1)&(whisker<.2)
    if va.any() and cheek.any():
        lift=np.clip((np.median(y[va])-np.median(y[cheek]))*.54,-5.,15.)
        delta+=vault[:,:,None]*(lift*np.float32([1.13,1.,.91]))
    # Preserve the short directional strokes at the jaw. Distant views
    # provide colour where the front camera stretches across a cheek.
    angular=atlas/'angular-bands.png'
    if angular.exists():
        a0,b0,c0=((read(angular).astype('f')-128.)*.5).transpose(2,0,1)
        free,seen,head=(read(atlas/'confidence.png').astype('f')/255).transpose(2,0,1)
        zones=read(atlas/'zones.png')[:,:,0].astype('f')/255
        keep=ramp(.036,.4,seen)*ramp(.41,.938,free)*(1.-.97*zones)
        # Where the primary view rolls out of sight, require real angular
        # support for the high band as well. Nearest padding can contain
        # the very same contour that the normal bake rejected.
        keep*=np.maximum(jaw_view,ramp(.4,.8,seen))
        keep*=ramp(.0,.51,head)*ramp(41.,89.,base)*valid
        # The posterior ear and neck use a different registered surface.
        # Letting angular detail through its occlusion mask adds a second
        # silhouette from the side camera on otherwise correct colour.
        boundary=cv2.imread(str(atlas/'boundary.png'),cv2.IMREAD_UNCHANGED)
        if boundary is not None:keep*=ramp(.70,.06,boundary[:,:,3].astype('f')/255.)
        # Angular samples carry independent markings. Use them only
        # outside the aperture and inside a verified camera footprint.
        micro=1.87*a0+1.39*b0
        micro+=np.maximum(micro,0.)*whisker*.54
        density=ramp(.55,2.1,blur(np.maximum(0.,a0-4.),7.1*scale))*edge
        micro+=density*(1.74*a0+.72*b0+1.29*np.maximum(a0,0.))
        change=np.clip(micro-(L-mid)+.35*(c0-(mid-base)),-28.-27.*density,43.+63.*density)
        side=change[:,:,None]+np.float32([2.4,-1.4,-3.6])
        side+=np.maximum(change,0.)[:,:,None]*whisker[:,:,None]*np.float32([-.14,.052,.134])
        skin+=side*(keep*(1.-coverage))[:,:,None]
    skin+=delta*coverage[:,:,None]
    return coverage

