"""Retain the fine, oriented skin detail surrounding the mouth.

The calibration poses give useful broad pigmentation but their individual
follicles don't correspond. Sample the neutral study *once* on the fitted
skin. Reuse its signed contrast and tangent slopes in every labial state.
"""
import cv2,json
import numpy as np
from PIL import Image
from raster import read,sample
from base import unit,ramp
from bake import blur


def evidence(fit,xy):
    """High frequency residual of the registered exposure, in physical bands."""
    from eye_detail import align
    d=fit.d/'performance'
    if not (d/'lip-detail.png').exists():return
    entry=json.loads((d/'lips-0.json').read_text()).get('neutral')
    if not entry:return
    box=np.asarray(entry['box'])
    with Image.open(d/'lips-0.png') as im:
        original=np.asarray(im.crop(entry['cell']).convert('RGB'))
        size=np.asarray(im.size)
    with Image.open(d/'lip-detail.png') as im:
        scale=np.asarray(im.size)/size
        sub=tuple(np.rint(np.asarray(entry['cell'])*np.tile(scale,2)).astype(int))
        photo=np.asarray(im.crop(sub).convert('RGB'))
    dv,weight,report=align(original,photo)
    ratio=np.asarray(original.shape[:2][::-1])/(box[2:]-box[:2])
    px=fit.scale*.01*np.mean(ratio*scale)
    uv=(xy+.5-box[:2])*ratio-.5
    strength=sample(weight,uv)
    strength*=ramp(3.,22.,np.min(np.minimum(uv,original.shape[:2][::-1]-uv),axis=1))
    loc=(uv+sample(dv,uv)+.5)*scale-.5
    value=cv2.cvtColor(photo,cv2.COLOR_RGB2GRAY).astype('f')
    a=blur(value,.041*px)
    b=blur(value,.19*px)
    c=blur(value,.61*px)
    dx,dy=(cv2.Sobel(a,cv2.CV_32F,k,1-k)/8 for k in (1,0))
    aa,bb,ab=map(lambda v:blur(v,.133*px),[dx*dx,dy*dy,dx*dy])
    coherence=np.hypot(aa-bb,2*ab)/(aa+bb+1.6)
    # A filament has sustained contrast across its axis. Don't promote
    # isotropic pores to bright highlights even on weathered skin.
    energy=blur(np.maximum(0.,a-b-6.)*coherence,.968*px)
    confidence=ramp(.29,.83,coherence)*ramp(.19,1.81,energy)
    read_at=lambda v:sample(v,loc,cv2.INTER_CUBIC)
    bands=[read_at(x) for x in (a-b,b-c,confidence,energy)]
    return strength,*bands


def estimate(fit):
    """Measure fine directional highlights outside the neutral vermilion.

    Probe both cheeks and the chin independently. One high contrast edge
    (a smile or a nostril) cannot activate the whole lower face. Scores
    are observations of appearance, independent of styling and metadata.
    """
    default=dict(strength=0.,confidence=0.,samples=0,patches=[])
    folder=fit.d/'performance'
    if not all((folder/k).is_file() for k in ('lip-detail.png','lips-0.png','lips-0.json')):return default
    pts=np.asarray(json.loads((fit.d/'front.points.json').read_text())['points'])[:,:2]
    pitch=np.linalg.norm(pts[473]-pts[468])/fit.cfg.get('pupilSpanMm',62.5)
    origin=.5*(pts[13]+pts[14])
    x,y=np.meshgrid(np.linspace(-42.,42.,277),np.linspace(-18.,29.,142))
    x,y=x.ravel(),y.ravel()
    xy=origin+pitch*np.c_[x,y]
    data=evidence(fit,xy)
    if data is None:return default
    weight,fine,mid,line,density=data
    corner=abs(pts[[61,291],0]-origin[0]).mean()/pitch
    low=(pts[17,1]-origin[1])/pitch
    top=(pts[0,1]-origin[1])/pitch
    patches=[(abs(x)<corner*.61)&(y>low+2.)&(y<low+13.),
             (abs(x)>.18*corner)&(abs(x)<.79*corner)&(y<top-1.6)&(y>top-6.)]
    for s in (-1,1):
        patches.append((s*x>corner+2.)&(s*x<corner+13.)&(abs(y)<14.))
    samples=[]
    for p in patches:
        valid=p&(weight>.63)
        if valid.sum()<120:continue
        fraction=float(line[valid].mean())
        energy=float(np.percentile(density[valid],65))
        amp=float(np.std(fine[valid]))
        score=ramp(.031,.158,fraction)*ramp(.155,.573,energy)*ramp(3.9,7.2,amp)
        samples.append(dict(support=round(float(score),5),energy=round(energy,4),
                            oriented=round(fraction,4),coverage=round(float(valid.sum()/p.sum()),4)))
    if len(samples)<2:return default
    support=np.median([s['support'] for s in samples])
    confidence=np.mean([s['coverage'] for s in samples])*len(samples)/4.
    return dict(strength=float(ramp(.06,.89,support)),confidence=float(confidence),
                samples=int((np.any(patches,axis=0)&(weight>.63)).sum()),patches=samples)


def support(fit):
    if not fit.identity:return 0.
    if not hasattr(fit,'fibre_support'):
        from character_fit import value
        entry=value(fit,'softTissue.fibres')
        if entry is None:entry=estimate(fit)
        fit.fibre_support=entry['strength']
    return fit.fibre_support


class Surface:
    def __init__(self,fit,ok,loc,xyz,xy,outer,bottom,visibility):
        self.ok=ok
        self.gate=None
        amount=support(fit)
        if amount<.001:return
        source=evidence(fit,xy)
        if source is None:return
        weight,fine,mid,line,density=source
        x,y,z=loc.T
        above=xyz[:,1]-outer
        below=bottom-xyz[:,1]
        lower=ramp(.66,2.,below)
        upper=ramp(.38,1.55,above)*ramp(17.,8.,above)
        lateral=ramp(22.,30.,abs(x))*ramp(23.,12.,abs(y))
        gate=np.maximum(upper,np.maximum(lower,lateral))
        # Keep the nasal sill, lip pigment and the true wet opening clear.
        gate*=ramp(18.,12.,y)*ramp(1.7,.45,np.maximum(0.,z-5.))
        gate*=ramp(-29.,-23.,y)*ramp(45.,31.,abs(x))*ramp(.19,.85,visibility)
        gate*=weight*amount*ramp(.032,.475,density)
        self.gate=np.clip(gate,0.,1.).astype('f')
        # Separate bright, low-chroma shafts from their darker roots.
        signed=np.clip(fine,-44.,81.)
        gain=np.where(signed>0.,2.08+1.23*line,1.36+.65*line)
        pigment=gain*signed+1.12*np.clip(mid,-26.,24.)
        self.pigment=np.minimum(pigment,145.)
        # Detect relief in the tangent chart after projection. This lets
        # the highlight travel with a moving key instead of the photograph.
        h=np.zeros(ok.shape,'f')
        h[ok]=(np.abs(signed)*(.61+line)+.16*mid)*self.gate
        h=blur(h,.8)
        self.slopes=np.stack([cv2.Sobel(h,cv2.CV_32F,k,1-k)[ok] for k in (1,0)],1)
        self.slopes=np.clip(-.00169*self.slopes,-.26,.26)

    def transfer(self,tone,normal,lip):
        if self.gate is None:return
        gate=self.gate*(1.-ramp(.0,.82,lip))
        luma=tone@np.float32([.213,.715,.072])
        plate=np.zeros(self.ok.shape,'f')
        plate[self.ok]=luma
        local=luma-blur(plate,5.6)[self.ok]
        # Replace the already projected band, preserving the low-frequency
        # colour and roll of each individual expression.
        change=(self.pigment-local)
        grey=np.maximum(self.pigment,0.)
        tone+=gate[:,None]*(change[:,None]+grey[:,None]*[-.144,.071,.202]-[11.,8.,6.])
        normal[:,:2]+=self.slopes*(1.-lip[:,None])
        normal[:]=unit(normal)

