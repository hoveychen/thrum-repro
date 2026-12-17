"""Front-view evidence on the visible ear bowl in model millimetres.

The macro cameras see the lateral roll well. The frontal portrait resolves
the ridge on its inside. Use actual occlusion to prevent a copy on the scalp
or on the far side of the helix. No camera lookup survives the bake.
"""
import numpy as np
import cv2
from base import unit,ramp
from raster import read,raster,sample
from field_basis import calibrated
from skincam import silhouette
from light_response import illuminate,display,capture,LUMA


def visibility_falloff(depth,px,uv):
    """Fade only the receding side of an occlusion in the source camera.

    A lip of skin can hide the bowl or the lobe from the front while
    both are in clear view in profile. The raw depth test changes in a
    pixel there. Transfer its support in millimetres, leaving colour and
    pore normals unfiltered. A slope of four is already a grazing ray.
    """
    closer=cv2.dilate(depth,np.ones((3,3),'B'))
    hidden=(closer-depth)*px>4.
    if not hidden.any():return np.ones(len(uv))
    distance,index=cv2.distanceTransformWithLabels(
        (~hidden).astype('B'),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    # A distance transform alone would also mute the visible rim in
    # front. Classify each sample against its nearest depth break.
    bounds=np.zeros((np.max(index)+1,2),'f')
    bounds[index[hidden]]=np.c_[depth[hidden],closer[hidden]]
    x,y=np.rint(uv).astype(int).T
    back,front=bounds[index[y.clip(0,len(depth)-1),x.clip(0,depth.shape[1]-1)]].T
    foreground=ramp(0.,1.,(sample(depth,uv)-back)/np.maximum(.001,front-back))
    fade=ramp(0.,2.8,sample(distance,uv)/px)
    return foreground+(1.-foreground)*fade


def observe(fit,p,n,xyz,tri,*,material=False):
    px=fit.scale/100.
    if not all((fit.d/name).is_file() for name in ('front.png','normal.png','mask.png')):return
    photo=read(fit.d/'front.png')
    field=read(fit.d/'normal.png')
    labels=read(fit.d/'mask.png')
    h,w=photo.shape[:2]
    if field.shape!=photo.shape or labels.shape!=photo.shape:return
    img=field.astype('f')/127.5-1.
    img=unit(img*[-1.,1.,1.])
    img=calibrated(fit,'front',img)
    mask=silhouette(photo,labels)
    inside=cv2.distanceTransform(mask.astype('B'),cv2.DIST_L2,5)/px
    uv=p[:,:2]*[px,-px]+fit.center
    screen=xyz[:,:2]*[px,-px]+fit.center
    _,_,z=raster(np.c_[screen,xyz[:,2]],tri,w,h)
    gap=sample(z,uv)-p[:,2]
    confidence=ramp(.96,.14,abs(gap))*ramp(.045,.51,n[:,2])
    confidence*=ramp(.04,.92,sample(inside,uv))
    seen=unit(sample(img.astype('f'),uv))
    dot=(seen*n).sum(1)
    confidence*=ramp(-.26,.51,dot)*ramp(-.05,.32,seen[:,2])
    if material:confidence*=visibility_falloff(z,px,uv)
    return uv,seen,confidence,photo


def refine(fit,p,n,t,b,xyz,tri,d,albedo,normal,orm,guard):
    clip=observe(fit,p,n,xyz,tri,material=True)
    if clip is None:return
    uv,seen,confidence,photo=clip
    weight=confidence*ramp(7.5,2.1,d)*(1.-guard)
    core=weight>.55
    if np.sum(core)<340:return
    angle=(seen*n).sum(1)
    if np.median(angle[core])<.52:return
    # Keep a bounded slope in the exported tangent basis. The generated
    # profile study still owns surfaces seen only at grazing incidence.
    plane=np.c_[(seen*t).sum(1),(seen*b).sum(1)]
    proj=unit(np.c_[plane,np.maximum(.56,angle)])
    use=weight*(.31+.46*ramp(.28,.78,angle))
    nt=unit(normal+use[:,None]*(proj-normal))
    actual=unit(n*nt[:,2:]+.84*(t*nt[:,:1]+b*nt[:,1:2]))
    base=sample(photo.astype('f'),uv,cv2.INTER_CUBIC)
    diffuser,spec=illuminate(n,actual,albedo,orm[:,1]/255.,side=capture(fit)['side'])
    expected=display(diffuser+spec)
    # Discount common illumination bias on each side. Never turn a
    # specular glint into a white pigment or fully bake out a shadow.
    delta=base-expected
    bias=np.median(delta[core],axis=0)
    residual=delta-.68*bias
    light=residual@LUMA
    hue=residual-light[:,None]
    change=.63*np.clip(light,-39.,36.)[:,None]+.59*np.clip(hue,-20.,19.)
    tint=albedo+weight[:,None]*change
    ao=orm[:,0].astype('f')
    shadow=ramp(13.,52.,-light)*ramp(1.,.79,ao/255.)
    ao*=1.-weight*.49*shadow
    return tint.clip(0,255),nt,ao

