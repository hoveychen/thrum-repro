"""Socket material anchored to the fitted upper and lower lid loops.

The portrait contains lashes, eyelashes reflected in the cornea and scleral
white. A closest-pixel fill across that boundary duplicates them. Recover a
pigment profile from skin immediately outside each measured opening, leaving
age detail in the diffuse plate and light-dependent shine to the BRDF.
"""
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d
from base import ramp,unit
from lacrimal import coordinates,shade_chart
from raster import read,raster,interp,sample
from palpebral import chart
from orbital import X


def pigment(fit,side,source,mask):
    report=fit.eyeTraces['neutral',side][0]
    sign=1 if side=='Left' else -1
    matrix=np.asarray(fit.studies['neutral']['matrix'])
    q=[]
    for j,d in enumerate((1.,-1.)):
        Y=report[j,:,None]+d*np.linspace(.045,1.44,17)
        x=np.broadcast_to((X+fit.cfg.get('pupilSpanMm',62.5)*.5)[:,None]*sign,Y.shape)
        xy=(np.stack([x,Y],-1)-matrix[2])@np.linalg.inv(matrix[:2])
        pixels=sample(source,xy).astype('f')
        exclude=sample(mask,xy)>145
        lum=pixels@np.float32([.213,.715,.072])
        # Bright reflected lights and dark pupil pixels are not pigment.
        valid=(lum>18)&(pixels[:,:,0]-pixels[:,:,2]>6)&(lum<201)&~exclude
        colors=np.percentile(pixels,32. if not j else 53.,axis=1)
        for k in np.flatnonzero(valid.sum(1)>=4):
            colors[k]=np.percentile(pixels[k,valid[k]],18. if not j else 42.,axis=0)
        q.append(gaussian_filter1d(colors,2.1,axis=0))
    return q


def capture(fit,mesh,n):
    if not getattr(fit,'eyeTraces',None):return
    ref=read(fit.d/'front.png')
    mask=read(fit.d/'mask.png')
    eye=np.maximum(0.,mask[:,:,2].astype('f')-mask[:,:,0])
    # The source contains real eyelash shafts. A short directional closing
    # across the local tangent estimates the colour below them without
    # erasing the continuous fold that runs along the lid.
    matrix=np.asarray(fit.studies['neutral']['matrix'])
    width=2*min(8,max(1,round(.516/np.linalg.norm(matrix[0]))))+1
    cleaned=cv2.morphologyEx(ref,cv2.MORPH_CLOSE,np.ones((1,width),'B'))
    detail=ref.astype('f')-cv2.GaussianBlur(ref,(0,0),1.85)
    clean=ref+.91*np.clip(cleaned.astype('f')-ref-5.,0.,87.)
    clean=cv2.GaussianBlur(clean,(0,0),.82)+np.clip(detail,-9.,12.)*.51
    records=np.zeros((len(mesh.v),13),'f')
    for center,_,ring in fit.eyes:
        sign=np.sign(center[0])
        side='Left' if sign>0 else 'Right'
        ids=chart(mesh,ring,center,0)
        span,l=ids.shape
        y=np.arange(span)[:,None]
        u=np.arange(l)*28/l
        upper=(u>0)&(u<13)
        x=(mesh.v[ids,0]-center[0])*sign*100.
        root,lower=pigment(fit,side,ref,eye)
        color=np.stack([np.where(upper,np.interp(x,X,a),np.interp(x,X,b))
                        for a,b in zip(root.T,lower.T)],axis=2)
        # Keep the naturally continuous contact shadow at the lash roots.
        # The medial canthus is moist and contains no upper lash pigment.
        arch=ramp(-10.8,-5.7,x)*ramp(16.,12.5,x)
        outer=ramp(8.15,12.25,x)
        tear=ramp(-6.3,-11.85,x)
        top=upper*ramp(12.5,6.1,y)*arch
        edge=(~upper)*ramp(8.6,3.8,y)
        corner=ramp(13.,6.4,y)*np.maximum(tear,outer*.84)
        pigmentW=np.maximum(top*.721,edge*.39)
        contrast=top*.227+corner*.209+edge*.049
        matte=top*.91+edge*.34+corner*.56
        # Tighten high-frequency transfer at the socket. Occluded eyelash
        # roots get the pigment band above. Away from the cut edge the skin
        # retains the photographed fold but no duplicate row of shafts.
        yrel=(mesh.v[ids,1]-center[1])*100.
        curves=fit.eyeTraces['neutral',side][0]
        border=np.where(upper,np.interp(x,X,curves[0]),np.interp(x,X,curves[1]))
        away=(yrel-border)*np.where(upper,1.,-1.)
        support=ramp(5.1,1.43,away)*ramp(-.31,.88,away)*ramp(19.8,15.4,y)
        topbed=support*upper*arch
        lowerbed=support*(~upper)*ramp(14.1,9.3,abs(x))
        fade=ramp(10.71,4.4,away)*ramp(22.,16.8,y)
        tone=fade*np.where(upper,1.,-1.)*ramp(18.9,8.5,abs(x))
        matte=np.maximum(matte,fade*np.where(upper,.86,.54))
        # The first six rings turn under the visible lash roots. Only
        # the wet surface of the lid can be seen here on a camera turn.
        coords=coordinates(mesh.v[ids.ravel()],center).reshape((*ids.shape,2))
        inner=ramp(6.6,2.,y)
        medial=ramp(12.1,4.52,y)*ramp(-6.,-10.87,x)
        lining=.796*inner+(1.-inner)*.613*medial
        records[ids]=np.dstack((color,pigmentW,contrast,matte,topbed,lowerbed,tone,
                               coords,lining,np.broadcast_to(upper,x.shape)))
    pos,uv,norm,_,_,tri,vi=mesh.frame()
    table=records[vi]
    near=np.any(table[tri,5]>0.,axis=1)
    tris=tri[near]
    uvp=uv*[n,-n]+[-.5,n-.5]
    x,y=np.floor(uvp[tris].min((0,1))).astype(int).clip(0,n)
    a,b=np.ceil(uvp[tris].max((0,1))).astype(int).clip(0,n)
    hit,bar,_=raster(np.c_[uvp-[x,y],np.ones(len(uvp))],tris,a-x,b-y)
    ok=hit>=0
    data=interp(table,tris,hit[ok],bar[ok])
    p=interp(pos,tris,hit[ok],bar[ok])
    projected=((p[:,:2]-[0.,fit.eye_y])*100.-matrix[2])@np.linalg.inv(matrix[:2])
    fresh=sample(clean,projected)
    calibrated=(sample(eye,projected)<107)&((fresh[:,0]-fresh[:,2])>8.)
    data[:,6:8]*=calibrated[:,None]
    chart_rgb=shade_chart(fit)
    wet=sample(chart_rgb,(data[:,9:11]*[1.,-1.]+[0.,1.])*chart_rgb.shape[:2][::-1]-.5)
    junction=wet*(1.-data[:,12:13]*[.068,.144,.118])
    return np.s_[y:b,x:a],ok,np.c_[data[:,:9],fresh,data[:,11],junction]


def apply(layer,field,kind):
    if layer is None:return
    window,ok,q=layer
    d=field[window][ok].astype('f')
    color=q[:,:3]
    blend,contrast,matte,top,lower,tone=q[:,3:9].T
    if kind=='albedo':
        # Do not let a pale scleral trace become a highlight in the lash line.
        fresh=q[:,9:12]
        restore=.73*top+.684*lower
        d+=np.clip(fresh-d,-34.,76.)*restore[:,None]
        d+=(np.minimum(color,d+7.)-d)*blend[:,None]
        d*=1.-contrast[:,None]
        d*=1.-np.maximum(tone[:,None],0.)*[.138,.102,.069]
        d+=np.maximum(-tone[:,None],0.)*[1.9,6.6,6.]
        d=np.clip(d,0.,255.)
    elif kind=='normal':
        d[:,:2]*=1.-.68*matte[:,None]
    elif kind=='orm':
        d[:,0]*=1.-.17*matte
        d[:,1]+=matte*(179.-d[:,1])
    field[window][ok]=d



def inner_lid(layer,skin,normal,orm):
    """Continue the measured tear-line tint under the upper and lower lid."""
    if layer is None:return
    window,ok,q=layer
    weight=q[:,12:13]
    albedo=skin[window]
    albedo[ok]+=weight*(q[:,13:]-albedo[ok])
    patch=normal[window]
    slope=patch[ok]
    slope[:,:2]*=1.-.91*weight
    patch[ok]=unit(slope)
    material=orm[window]
    old=material[ok].astype('f')
    material[ok]=old+weight*([241.,124.,0.]-old)
