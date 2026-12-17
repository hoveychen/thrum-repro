"""Calibrated angular skin colour. No view dependence in the delivered atlas."""
import cv2,numpy as np
from base import ramp
from raster import read
from bake import blur


def native(rgb,mask,px):
    """Measure camera chroma before per-channel exposure equalisation.

    Skin is red in the perception pass. Reject lips, eyes, brows, sharp
    cast shadows and near-white highlights. A missing sample has zero
    confidence. Work at the same physical blur scale for each camera.
    """
    r,g,b=mask.transpose(2,0,1).astype('f')
    weight=ramp(93.,210.,r)*ramp(162.,47.,np.maximum(g,b))
    lab=cv2.cvtColor(rgb.astype('f')/255.,cv2.COLOR_RGB2LAB)
    lum,a,b=lab.transpose(2,0,1)
    weight*=ramp(18.,36.,lum)*ramp(97.,86.,lum)
    weight*=ramp(-2.,6.,a)*ramp(-3.,6.,b)
    support=blur(weight,px*2.35)
    target=blur(lab[:,:,1:]*weight[:,:,None],px*2.35)/np.maximum(.01,support[:,:,None])
    return np.dstack([target,ramp(.05,.42,weight)*ramp(.18,.67,support)]).astype('f')



def restore(folder,skin):
    """Replace the broad a*/b* residual on the turning face, at fixed L*.

    Never inject a second light into the diffuse atlas. Limit corrections
    in the frontal projection, at creases and near the material boundary.
    A registered frontal patch remains the colour anchor around the eyes.
    """
    src=folder/'scan'
    path=src/'angular-lab.png'
    if not path.is_file():return
    raw=read(path).astype('f')
    mask=raw[:,:,2]/255.
    if mask.max()<.05:return
    scale=len(skin)/3072.
    free,seen,_=(read(src/'confidence.png').astype('f')/255).transpose(2,0,1)
    frontal,turn,skinzone=(read(src/'zones.png').astype('f')/255).transpose(2,0,1)
    ink=(raw[:,:,:2]-128.)*.4
    trust=mask*free*ramp(.002,.25,seen)*ramp(.14,.83,skinzone)
    boundary=cv2.imread(str(src/'boundary.png'),cv2.IMREAD_UNCHANGED)
    if boundary is not None:trust*=ramp(.70,.06,boundary[:,:,3].astype('f')/255.)
    support=blur(trust,17.2*scale)
    target=blur(ink*trust[:,:,None],17.2*scale)/np.maximum(.022,support[:,:,None])
    # Compute shifts at the scale of a skin patch. Subtract the current
    # low band from the corrected version in sRGB, retaining all pores.
    broad=blur(skin,18.*scale)
    lab=cv2.cvtColor((broad/255.).clip(0,1),cv2.COLOR_RGB2LAB)
    shift=target-lab[:,:,1:]
    # A saturated background cannot donate its colour along the silhouette.
    confidence=trust*ramp(.04,.31,support)
    confidence*=ramp(19.,41.,lab[:,:,0])*ramp(97.,85.,lab[:,:,0])
    x=abs((np.arange(len(skin),dtype='f')+.5)/len(skin)-.5)
    y=(np.arange(len(skin),dtype='f')[:,None]+.5)/len(skin)
    nasal=ramp(.054,.023,x)*ramp(.085,.032,abs(y-.56))
    where=np.maximum(turn,.35*nasal)
    gate=np.maximum(1.-.91*frontal,.23+.77*where)
    gate*=ramp(.17,.95,free)*ramp(.18,.93,skinzone)
    gate=blur(gate,28.*scale)*ramp(.07,.69,free)
    # Hue differences between independent studies include changes in
    # lighting. Avoid transferring abrupt patches or neutralising a scar.
    delta=np.float32(np.clip(shift,[-3.4,-3.5],[11.3,9.55]))
    # Extend the change in hue, never the colour itself, through gaps
    # between views. This keeps the stubble line independent of any hard
    # edge in the camera segmentation or the visibility test.
    def field(s,bias):
        spread=blur(confidence,s*scale)
        return blur(delta*confidence[:,:,None],s*scale)/(np.maximum(0.,spread)+bias)[:,:,None]
    local=field(17.,.016)
    wide=field(78.,.036)
    follow=ramp(.08,.69,blur(confidence,41.*scale))
    correction=wide+(.71*follow)[:,:,None]*(local-wide)
    lab[:,:,1:]+=correction*(1.07*gate)[:,:,None]
    corrected=cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)*255.
    skin+=np.clip(corrected-broad,-21.,21.)*ramp(.0,.13,gate)[:,:,None]

