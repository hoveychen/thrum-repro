"""Calibrate persistent skin variation without re-projecting a beauty shot.

Estimate the lit response of the neutral, multi-camera material. Work on
the registered surface in calibrated frontal millimetres. Reject occluded
or back-facing pixels. A change to the low-frequency albedo needs support
on the opposite side of the face too. Local freckle and crease frequencies
are kept separate by complexion.py. No frame or image projector at runtime.
"""
import numpy as np
import cv2
from base import unit,ramp
from raster import read,sample,interp,raster
from bake import blur
from light_response import illuminate,display,LUMA

PX=4.
SIZE=1024


def pigment_support(labels,photo,y,ns):
    """Include the short coloured roots of a shaved scalp, if observable.

    The face mask names even a faint growth pattern 'hair'. Require a
    continuous transition from neighbouring skin on the bald reference.
    Long locks, deep silhouettes and large exposure jumps are unreliable.
    """
    red,green,blue=labels.T
    skin=ramp(98.,208.,red)*ramp(156.,64.,np.maximum(green,blue))
    scalp=ramp(95.,197.,np.minimum(red,blue))*ramp(115.,28.,green)
    if not np.any(scalp>.01):return skin
    lum=photo@LUMA
    ref=(skin>.77)&(y>24.)&(y<67.)&(ns[:,2]>.41)
    if ref.sum()<100:return skin
    # Normalise with a local skin sample instead of thresholding an
    # absolute colour or requiring a particular hair or complexion hue.
    baseline=max(10.,np.median(lum[ref]))
    ratio=lum/baseline
    short=ramp(.31,.59,ratio)*ramp(1.47,1.08,ratio)
    short*=ramp(7.,23.,y)*ramp(.035,.31,ns[:,2])
    return np.maximum(skin,scalp*short)


def position(fit,p):
    return (p[:,:2]-[0.,fit.eye_y])*[PX*100.,-PX*100.]+[(SIZE-1.)*.5,(SIZE-1.)*.5-12.*PX]


def geometry(fit,mesh,albedo,normal,orm):
    p,uv,ns,t,signs,tri,_=mesh.frame()
    xy=position(fit,p)
    hit,b,z=raster(np.c_[xy,p[:,2]],tri,SIZE)
    ok=hit>=0
    def prop(values):
        return interp(values.astype('f'),tri,hit[ok],b[ok])
    physical=prop(p)
    coords=prop(uv)
    coords[:,1]=1.-coords[:,1]
    normal0=unit(prop(ns))
    tangent=unit(prop(t))
    bitangent=unit(prop(-np.cross(ns,t)*signs[:,None]))
    calibrated=fit.pixels(physical)
    from portrait_pigment import colour as pigment_source
    photo=sample(pigment_source(fit),calibrated).astype('f')
    labels=sample(read(fit.d/'mask.png'),calibrated).astype('f')
    def tex(a):return sample(a,coords*len(a)-.5).astype('f')
    base=tex(albedo)
    nt=tex(normal)
    rough=tex(orm)[:,1]/255.
    normal1=unit(normal0*nt[:,2:]+.84*(tangent*nt[:,:1]+bitangent*nt[:,1:2]))
    pos=(physical-[0.,fit.eye_y,fit.eye_z])*100.
    return (ok,z),(pos,photo,labels,normal0,normal1,base,rough)


def spread(data,weight,width):
    mass=blur(weight,PX*width)
    field=blur(data*weight[:,:,None],PX*width)
    return field/np.maximum(.003,mass[:,:,None]),mass


def bilateral(data,weight):
    """Remove uncorroborated key-light asymmetry from a broad correction.

    Both sides must be visible. A dark patch paired with an equally bright
    one is probably an illumination error, so their mean is the estimate.
    This never mirrors raw texture samples or moves a facial marking.
    """
    from_left,mass=spread(data,weight,3.8)
    from_right=from_left[:,::-1]
    both=np.minimum(mass,mass[:,::-1])
    mean=(from_left+from_right)*.5
    together=mean*ramp(.039,.44,both)[:,:,None]
    return together,mass


def contrast_gain(observed,expected,weight):
    """Estimate attenuation over neighbouring skin, separately by scale.

    Only the gain is reprojected. Moving a signed image difference through
    two samplers would duplicate pores and leave lines when the brow lifts.
    """
    a,b,c=(blur(observed,s*PX) for s in (.27,.95,3.8))
    d,e,f=(blur(expected,s*PX) for s in (.27,.95,3.8))
    coefficients=[]
    # Contrast at authored pitch and at a minified portrait differs.
    # Include the partial loss at the texture pyramid's first transition
    # while avoiding a sharpening halo when viewing a pore up close.
    for raw,lit,floor,upper,attenuation in ((observed-a,expected-d,2.,.61,.777),
                                 (a-b,d-e,1.1,.48,.918),(b-c,e-f,1.4,.32,.94)):
        energy=np.stack([raw*raw,lit*lit],axis=2)
        variance,mass=spread(np.minimum(energy,420.),weight,4.2)
        ratio=np.sqrt((variance[:,:,0]+floor)/(variance[:,:,1]+floor))
        coefficients.append(np.clip(ratio/attenuation-1.,-.14,upper)*ramp(.071,.43,mass))
    return np.stack(coefficients,axis=2)


def lip_tone(fit,pos,photo,labels,expected,ns):
    """Estimate two diffuse offsets, independently of moving wet-line shadow.

    The full-capture labial atlas does its own per-expression measurement.
    In its absence, fit both lip rolls to the diffuse response at rest.
    Require agreement between both halves and both the colour label and
    anatomical landmarks. Keep the texture, ridges and specular map intact.
    """
    x,y,z=pos.T
    m=fit.studies['neutral']['mouth']
    grid=np.linspace(m['left'],m['right'],41)
    a,b,c,e=[np.interp(x,grid,r) for r in m['lips']]
    u=(x-.5*(grid[0]+grid[-1]))/m['width']
    lip=(labels[:,1]>150)&(labels[:,0]<110)&(labels[:,2]<110)
    safe=(abs(u)<.32)&lip&(ns[:,2]>.45)&(z>-22.)&((photo@LUMA)>35.)
    offsets=[]
    for hi,lo in ((a,b),(c,e)):
        band=safe&(y<hi-.79)&(y>lo+.79)
        sides=[]
        for s in (-1,1):
            use=band&(u*s>0)
            if np.sum(use)<3.*PX**2:return
            sides.append(np.median(photo[use],0)-np.median(expected[use],0))
        mean=np.mean(sides,0)
        agree=ramp(54.,27.,np.max(abs(sides[1]-sides[0])))
        offsets.append(np.clip(mean,-22.,17.)*agree)
    centre=.5*(b+c)
    upper=ramp(-1.3,1.3,y-centre)
    # Create a smooth edge from the segmented area. The transfer can
    # never reach the cavity, skin below the lower roll or the moustache.
    valid=ramp(.485,.32,abs(u))*ramp(-24.,-13.,z)*ramp(.19,.62,ns[:,2])
    valid*=ramp(-.4,.85,a-y)*ramp(-.4,.85,y-e)*ramp(.02,1.24,abs(y-centre))
    correction=offsets[1]+(offsets[0]-offsets[1])*upper[:,None]
    return correction,valid*lip


def brow_response(pos,labels,photo,seen,derivative,ns,ok):
    """Meter shaft contrast against nearby skin in the same illumination.

    Thin strands are easily diluted by atlas resampling, especially on
    the lit brow. Keep actual dark strands and a soft mask boundary. A
    dark patch without two visible brows has no effect on the bake.
    """
    x,y,z=pos.T
    red,green,blue=labels.T
    arch=(red>142)&(green>142)&(blue<108)
    window=(abs(x)>11.)&(abs(x)<58.)&(y>6.)&(y<33.)&(z>-28.)&(ns[:,2]>.37)
    skin=(red>176)&(green<105)&(blue<90)
    bright=photo@LUMA
    predicted=seen@LUMA
    fade=np.zeros_like(bright)
    strength=np.zeros_like(bright)
    for sign in (-1,1):
        on=window&(sign*x>0)
        edge=arch&on
        dermis=skin&on&(y>20.)&(abs(abs(x)-32.)<15.)
        if min(edge.sum(),dermis.sum())<16.*PX**2:return
        median=np.median(bright[dermis])
        ratio=np.median(predicted[dermis])/max(1.,median)
        if not .65<ratio<1.38:return
        core=edge&(bright<median*.77)
        if core.sum()<7.*PX**2:return
        # Meter as a population. Never turn subpixel registration errors
        # into bright and dark fringes around a shaft.
        contrast=np.median(predicted[core])-np.median(bright[core])*np.clip(ratio,.90,1.10)
        amount=np.clip((contrast-1.)/np.clip(np.median(derivative[core]),.59,1.22),0.,33.)
        strength[on]=amount
        fade[edge]=ramp(.91,.40,bright[edge]/median)
    field=np.zeros_like(ok,'f')
    field[ok]=fade
    return strength,blur(field,.36*PX)[ok]


def measure(fit,mesh,albedo,normal,orm):
    (ok,z),(pos,photo,labels,ns,nd,colour,rough)=geometry(fit,mesh,albedo,normal,orm)
    x,y,d=pos.astype('f').T
    ax=abs(x)
    from light_response import capture
    diffuse,spec=illuminate(ns,nd,colour,rough,side=capture(fit)['side'])
    expected=display(diffuse+spec)
    # Derivative in sRGB material units, evaluated at this exact roughness
    # and incidence. Regularise near the shoulder and in deep shade.
    brighter=display(diffuse*1.14+spec)
    derivative=(brighter-expected)@LUMA/np.maximum(1.,.061*(colour@LUMA))
    error=photo-expected
    luma=error@LUMA
    gain=luma/np.clip(derivative,.65,1.34)
    dye=error-luma[:,None]
    shift=np.clip(gain,-31.,26.)[:,None]+np.clip(dye,-22.,18.)
    skin=pigment_support(labels,photo,y,ns)
    # Do not let a distant neck, helix, nostril or brow vote on the local
    # colour. Skin adjacent to the eye has its own moving pigment layer.
    bright=photo@LUMA
    weight=skin*ramp(.058,.30,ns[:,2])*ramp(-106.,-67.,d)
    weight*=ramp(25.,71.,bright)*ramp(251.,222.,bright)
    weight*=ramp(71.,57.,ax)*ramp(123.,98.,y)
    high=ramp(15.,29.,y)*ramp(123.,98.,y)
    cheek=ramp(-6.,-18.,y)*ramp(-60.,-36.,y)*ramp(18.,30.,ax)
    temple=ramp(34.,50.,ax)*ramp(-21.,7.,y)
    valid=np.maximum.reduce([high,cheek,temple])
    weights=np.zeros(ok.shape,'f');weights[ok]=weight*valid
    image=np.zeros((*ok.shape,3),'f');image[ok]=shift
    broad,mass=bilateral(image,weights)
    # On a wider band, retain colour only if it is in range on both
    # sides. A desaturated highlight can otherwise enter the diffuse map.
    delta=broad[ok]
    l=delta@LUMA
    tone=delta-l[:,None]
    scale=np.maximum.reduce((high*.96,temple*.82,cheek*.57))
    # Reflection is mobile. Its bright core must never become a spot in
    # the albedo. Restrict any increase there to the paired broad trend.
    spec_share=(spec@LUMA)/np.maximum(.003,(spec+diffuse)@LUMA)
    amount=scale
    lift=np.clip(l,-26.,16.)
    gain=1.-ramp(.03,.46,spec_share)*ramp(0.,13.,l)*.73
    out=np.zeros_like(image)
    response=.84+.26*ramp(32.,69.,y)
    out[ok]=amount[:,None]*(lift[:,None]*gain[:,None]+tone*response[:,None])
    reliability=np.zeros_like(mass)
    reliability[ok]=ramp(.15,.55,mass[ok])*ramp(.12,.45,ns[:,2])*ramp(-96.,-65.,d)
    levels=np.zeros_like(mass)
    estimated=np.zeros_like(mass)
    levels[ok]=bright
    estimated[ok]=expected@LUMA
    gain=contrast_gain(levels,estimated,weights)
    gain[ok]*=(scale*ramp(.28,.65,ns[:,2]))[:,None]
    brows=brow_response(pos,labels,photo,expected,derivative,ns,ok)
    if brows is not None:
        shade,veil=brows
        out[ok]-=(shade*veil)[:,None]*np.float32([1.04,1.,.945])
        reliability[ok]=np.maximum(reliability[ok],ramp(.0,.32,veil)*(shade>0))
    # The tip turns sharply away from the key. A broad positive residual
    # on both faces can indicate that the alar shadow is counted twice.
    # Keep the nasal sill, apertures and reflected highlights independent.
    tip=ramp(19.,9.,ax)*ramp(9.,17.,d)*ramp(-47.,-38.,y)*ramp(-17.,-30.,y)
    front=tip*weight*ramp(.19,.62,ns[:,2])*ramp(.35,.03,spec_share)
    wings=[(x*side>0)&(front>.33) for side in (-1,1)]
    if min(np.sum(w) for w in wings)>5.*PX**2:
        med=np.array([np.median(luma[w]) for w in wings])
        correction=max(0.,min(med.mean(),med.min()+4.,14.))
        if correction>1.:
            cover=np.zeros_like(mass)
            cover[ok]=front
            tip_gain=blur(cover,1.25*PX)[ok]*ramp(55.,108.,bright)
            out[ok]+=(correction*tip_gain)[:,None]
            reliability[ok]=np.maximum(reliability[ok],ramp(.04,.40,tip_gain))
    if fit.identity.get('captureMode')=='compact':
        lips=lip_tone(fit,pos,photo,labels,expected,ns)
        if lips is not None:
            correction,valid=lips
            veil=np.zeros_like(mass)
            veil[ok]=valid
            strength=blur(veil,.48*PX)[ok]*.93
            out[ok]+=correction*strength[:,None]
            reliability[ok]=np.maximum(reliability[ok],ramp(.01,.36,strength))
    return out,z,reliability,gain


def continue_pigment(fit,mesh,signal,z,confidence):
    """Solve the low band across the turning surface, never in UV space.

    A projection fade at the last reliable row leaves a bright arc just
    before the silhouette. Continue the *change* over the connected skull
    to the next reliable camera. Occluded and open mesh boundaries use
    the existing angular material as their reference.
    """
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    from conform import neighbor
    n=len(mesh.v)
    pts=mesh.v
    xy=position(fit,pts)
    _,y,d=((pts-[0.,fit.eye_y,fit.eye_z])*100.).T
    visible=ramp(.049,.013,sample(z,xy)-pts[:,2])
    support=sample(confidence,xy)*visible
    value=sample(signal,xy)
    # The anchor pulls towards zero gently as the surface curves out
    # of the camera. It protects the separate ear, neck and eye bakes.
    cap=ramp(-16.,29.,y)*ramp(-163.,-97.,d)
    damping=.012+(1.-cap)*.87
    hold=support*6.4
    matrix=sparse.diags(1.+hold+damping)-neighbor(n,mesh.f)
    delta=spsolve(matrix,hold[:,None]*value)
    return delta*cap[:,None]


def apply(fit,mesh,albedo,normal,orm):
    """Bake a smooth correction in UV space using a matched depth test."""
    signal,z,reliability,gain=measure(fit,mesh,albedo,normal,orm)
    correction=continue_pigment(fit,mesh,signal,z,reliability)
    n=len(albedo)
    # Apply each gain at native texture pitch. The central frontal UV
    # has approximately ten texels/mm at the standard 3072 resolution.
    l=albedo@LUMA
    a,b,c=(blur(l,s*n/3072.) for s in (2.43,8.55,34.2))
    detail=np.dstack((l-a,a-b,b-c))
    p,uv,ns,_,_,tri,vi=mesh.frame()
    correction=correction[vi]
    h,b,_=raster(np.c_[uv*[n,-n]+[-.5,n-.5],np.ones(len(uv))],tri,n)
    for start in range(0,n,96):
        r=slice(start,start+96)
        ok=h[r]>=0
        if not ok.any():continue
        ids=h[r][ok]
        bar=b[r][ok]
        pos=interp(p,tri,ids,bar)
        normal0=unit(interp(ns,tri,ids,bar))
        xy=position(fit,pos)
        depth=sample(z,xy)-pos[:,2]
        alpha=ramp(.031,.004,depth)*ramp(.11,.33,normal0[:,2])*sample(reliability,xy)
        fill=interp(correction,tri,ids,bar)
        albedo[r][ok]+=fill+(sample(signal,xy)-fill)*alpha[:,None]
        ink=np.sum(detail[r][ok]*sample(gain,xy),axis=1)
        albedo[r][ok]+=(np.clip(ink,-20.,17.)*alpha)[:,None]
