"""Remove small, angle-dependent reflections from the skin around the eyes.

A hotspot can persist through every pose made from one portrait. Agreement
between poses alone would classify it as pigment. Require two other cues,
a drop in local chroma and disagreement with the registered angular bake.
The wet edge, iris, lash roots and tear lake are separate moving surfaces.
"""
import cv2
import numpy as np
from base import ramp
from bake import blur


def recover(photo,angular,valid,scale):
    """Estimate a directional reflection on a skin patch in the UV atlas."""
    light=np.float32([.213,.715,.072])
    def smooth(a,s):
        return blur(np.asarray(a,'f'),max(.45,s*scale))
    def chroma(a):
        return (a[:,:,0]-a[:,:,2])/np.maximum(38.,a@light)
    a=smooth(photo,2.1)
    b=smooth(angular,2.1)
    luma=a@light
    # Infer a local albedo, rejecting deep socket shadows, occluded samples
    # and unusually reflective neighbours before the second estimate.
    def local(q,m):
        mass=smooth(m,21.)
        return smooth(q*m[:,:,None],21.)/np.maximum(.0005,mass[:,:,None]),mass
    support=valid*ramp(43.,89.,luma)*ramp(41.,98.,b@light)
    base,mass=local(a,support)
    candidate=ramp(5.,29.,luma-base@light)*ramp(.012,.14,chroma(base)-chroma(a))
    base,mass=local(a,support*(1.-candidate))
    alt,_=local(b,support*(1.-candidate))
    # Account for the exposure difference of the two cameras. A clear
    # hotspot must be substantially brighter and less saturated than skin.
    other=b+np.clip(base-alt,-24.,24.)
    expected=.68*base+.32*other
    surplus=luma-expected@light
    chromaLoss=chroma(expected)-chroma(a)
    disputed=ramp(6.,25.,luma-other@light)*ramp(.021,.116,chroma(other)-chroma(a))
    seed=ramp(.114,.258,chromaLoss)*ramp(21.,47.,surplus)
    seed*=disputed*valid*ramp(.043,.21,mass)
    radius=max(1,round(7.*scale))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
    weight=smooth(cv2.dilate(smooth(seed,1.14),kernel),3.7)
    weight*=ramp(-2.,14.,surplus)*valid*ramp(.023,.16,mass)
    weight*=ramp(1.6,12.,luma-other@light)
    # Keep pores and folds. Limit correction to the measured broad excess.
    excess=np.minimum(0.,np.maximum(-85.,expected-a))
    # A saturated camera ring also exaggerates the albedo contrast of
    # individual pores. Borrow only a zero-mean band from the other views.
    high=angular-smooth(angular,2.1)
    y=(high@light).clip(-10.,10.)
    fine=photo-a
    delta=.96*excess+.58*(y[:,:,None]-fine)
    return weight[:,:,None]*delta,weight
